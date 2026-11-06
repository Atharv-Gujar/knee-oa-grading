"""Training script for knee OA grading models.

Output layout (one folder per run):
  outputs/runs/<run_tag>/
      config.yaml   - copy of the config used
      metrics.json  - final validation metrics + training metadata
      best.pt       - checkpoint with the best val macro-F1
      last.pt       - checkpoint from the last epoch (for resuming)
      log.txt       - full stdout mirror

Run tag pattern: <model>_<variant>_s<seed>
  e.g.  resnet50_base_s42   resnet50_clahe_s42   densenet121_base_s1

Usage:
  Smoke test:  python -m src.train --config configs/baselines/resnet50_base_s42.yaml --smoke-test
  Full train:  python -m src.train --config configs/baselines/resnet50_base_s42.yaml
  Resume:      python -m src.train --config configs/baselines/resnet50_base_s42.yaml --resume
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.datasets import KneeOADataset, get_dataloaders, get_train_transforms, get_val_transforms
from src.evaluate import evaluate, print_results, save_results
from src.losses import create_loss
from src.models import count_parameters, create_model, freeze_backbone, unfreeze_all
from src.seed import set_seed


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train a knee OA grading model")
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to the YAML experiment config file",
    )
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="Run 2 batches for 1 epoch to verify the pipeline works",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from outputs/runs/<run_tag>/last.pt if it exists",
    )
    return parser.parse_args()


def load_config(path: str) -> dict:
    """Load and return the YAML config."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg


# ---------------------------------------------------------------------------
# Run tag & output directory
# ---------------------------------------------------------------------------

def get_run_tag(cfg: dict, smoke_test: bool = False) -> str:
    """Derive a canonical run tag from the config.

    Prefers an explicit ``run_tag`` field; falls back to
    ``<model>_<variant>_s<seed>``.  Appends ``_smoke`` for smoke tests.
    """
    tag = cfg.get("run_tag")
    if not tag:
        model = cfg["model"]["name"]
        variant = cfg.get("variant", "base")
        seed = cfg.get("training", {}).get("seed", 42)
        tag = f"{model}_{variant}_s{seed}"
    if smoke_test:
        tag += "_smoke"
    return tag


def setup_run_dir(run_tag: str, cfg: dict, config_path: str) -> Path:
    """Create outputs/runs/<run_tag>/ and copy the config into it."""
    run_dir = RUNS_DIR / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, run_dir / "config.yaml")
    return run_dir


# ---------------------------------------------------------------------------
# W&B
# ---------------------------------------------------------------------------

def setup_wandb(run_tag: str, cfg: dict, smoke_test: bool) -> bool:
    """Initialise Weights & Biases if WANDB_API_KEY is set.

    Respects WANDB_MODE env var (disabled / offline / dryrun → silent).
    Returns True if W&B is active.
    """
    wandb_mode = os.environ.get("WANDB_MODE", "").lower()
    if wandb_mode in ("disabled", "offline", "dryrun"):
        print(f"  [W&B] WANDB_MODE={wandb_mode} — logging disabled")
        return False

    api_key = os.environ.get("WANDB_API_KEY")
    if not api_key:
        os.environ.setdefault("WANDB_MODE", "disabled")
        print("  [W&B] WANDB_API_KEY not set — logging disabled")
        return False

    try:
        import wandb
        wandb.init(
            project="knee-oa-detection",
            name=run_tag,
            config=cfg,
            tags=["smoke-test"] if smoke_test else [],
        )
        print(f"  [W&B] Logging to run: {run_tag}")
        return True
    except Exception as e:
        print(f"  [W&B] Failed to init: {e}")
        return False


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    amp_enabled: bool,
    smoke_test: bool = False,
) -> dict:
    """Train for one epoch. Returns dict with 'loss' and 'num_batches'."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for i, batch in enumerate(dataloader):
        if smoke_test and i >= 2:
            break

        images = batch["image"].to(device)
        labels = torch.as_tensor(batch["label"], dtype=torch.long).to(device)

        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return {"loss": total_loss / max(num_batches, 1), "num_batches": num_batches}


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: object,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
    best_metric: float,
    cfg: dict,
) -> None:
    """Save a training checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_metric": best_metric,
        "config": cfg,
    }
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        state["scaler_state_dict"] = scaler.state_dict()
    torch.save(state, path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: object | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict:
    """Load a checkpoint. Returns the checkpoint dict."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return checkpoint


# ---------------------------------------------------------------------------
# Experiment log helper
# ---------------------------------------------------------------------------

def get_git_commit() -> str:
    """Return the short git commit hash, or 'no-git-repo' if not in a repo."""
    try:
        import subprocess
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True,
            cwd=str(PROJECT_ROOT),
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "no-git-repo"


def get_key_package_versions() -> dict[str, str]:
    """Return versions of key packages as a dict."""
    import importlib.metadata
    packages = ["torch", "torchvision", "timm", "albumentations",
                "numpy", "pandas", "scikit-learn", "PyYAML", "grad-cam"]
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            try:
                versions[pkg] = importlib.metadata.version(pkg.replace("-", "_").lower())
            except importlib.metadata.PackageNotFoundError:
                versions[pkg] = "not-found"
    # cv2 does not expose a standard dist-info name; use the module attribute directly
    try:
        import cv2
        versions["opencv-python"] = cv2.__version__
    except ImportError:
        versions["opencv-python"] = "not-found"
    return versions


def append_experiment_log(run_tag: str, config_path: str, status: str, git_commit: str = "n/a") -> None:
    """Append one line to docs/experiment_log.md."""
    log_path = PROJECT_ROOT / "docs" / "experiment_log.md"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    line = f"| {date_str} | {run_tag} | {Path(config_path).name} | {git_commit} | {status} |\n"

    if not log_path.exists():
        log_path.write_text(
            "# Experiment Log\n\n"
            "One row per completed run. Numbers come from saved metrics.json files only.\n\n"
            "| Date | Run Tag | Config | Git Commit | Status |\n"
            "|------|---------|--------|------------|--------|\n"
        )

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    train_cfg = cfg.get("training", {})
    smoke_test = args.smoke_test

    # --- Run tag and output directory ---
    run_tag = get_run_tag(cfg, smoke_test)
    run_dir = setup_run_dir(run_tag, cfg, args.config)

    # Tee stdout to log.txt inside the run directory
    log_path = run_dir / "log.txt"
    log_file = open(log_path, "a", encoding="utf-8")

    class _Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, data):
            for s in self.streams:
                s.write(data)
        def flush(self):
            for s in self.streams:
                s.flush()

    sys.stdout = _Tee(sys.__stdout__, log_file)

    try:
        _main(args, cfg, train_cfg, smoke_test, run_tag, run_dir)
    finally:
        sys.stdout = sys.__stdout__
        log_file.close()


def _main(args, cfg, train_cfg, smoke_test, run_tag, run_dir) -> None:
    """Inner main — stdout already tee'd to log.txt."""

    # --- Setup ---
    print("=" * 60)
    print(f"{'SMOKE TEST' if smoke_test else 'TRAINING'}: {cfg['model']['name']}  [run_tag={run_tag}]")
    print(f"Run dir: {run_dir}")
    print("=" * 60)

    set_seed(train_cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device:  {device}")
    print(f"  Python:  {platform.python_version()}")
    print(f"  PyTorch: {torch.__version__}")

    wandb_active = setup_wandb(run_tag, cfg, smoke_test)

    # --- Data ---
    print("\nLoading data...")
    loaders = get_dataloaders(cfg)
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    train_ds = train_loader.dataset

    sampler_name = cfg.get("sampler", {}).get("name", "none")
    loss_name = cfg.get("loss", {}).get("name", "cross_entropy")
    ordinal_mode = loss_name == "corn"
    print(f"  Train:   {len(train_ds)} images")
    print(f"  Val:     {len(val_loader.dataset)} images")
    print(f"  Sampler: {sampler_name}")
    print(f"  Loss:    {loss_name}{'  [ordinal/CORN mode]' if ordinal_mode else ''}")
    print(f"  Class counts (train): {train_ds.class_counts}")

    # --- Model ---
    print("\nCreating model...")
    model = create_model(cfg)
    model = model.to(device)
    params = count_parameters(model)
    print(f"  Model:      {cfg['model']['name']}")
    print(f"  Parameters: {params['total']:,} total, {params['trainable']:,} trainable")

    # --- Loss ---
    class_weights = None
    if loss_name in ("weighted_cross_entropy", "focal"):
        class_weights = train_ds.get_class_weights().to(device)
        print(f"  Class weights: {[round(w, 4) for w in class_weights.tolist()]}")
    criterion = create_loss(cfg, class_weights=class_weights)
    criterion = criterion.to(device)

    # --- Optimizer & Scheduler ---
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=train_cfg.get("lr", 1e-4),
        weight_decay=train_cfg.get("weight_decay", 0.01),
    )
    epochs = 1 if smoke_test else train_cfg.get("epochs", 30)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6,
    )

    # --- AMP ---
    amp_enabled = train_cfg.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None
    print(f"  AMP: {'enabled' if amp_enabled else 'disabled'}")

    # --- Resume ---
    start_epoch = 0
    best_metric = 0.0
    last_pt = run_dir / "last.pt"
    if args.resume and last_pt.exists():
        print(f"\nResuming from {last_pt}...")
        ckpt = load_checkpoint(last_pt, model, optimizer, scheduler, scaler)
        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt.get("best_metric", 0.0)
        print(f"  Resuming from epoch {start_epoch}, best macro-F1: {best_metric:.4f}")
    elif args.resume and not last_pt.exists():
        print(f"\n  --resume set but no last.pt found in {run_dir}; starting fresh.")

    # --- Two-stage training ---
    freeze_epochs = train_cfg.get("freeze_epochs", 3)
    if start_epoch < freeze_epochs:
        freeze_backbone(model)
        params = count_parameters(model)
        print(f"\n  Stage 1: Backbone frozen ({params['trainable']:,} trainable params)")
    else:
        unfreeze_all(model)
        print(f"\n  Stage 2: All parameters trainable")

    # --- Training loop ---
    patience = train_cfg.get("early_stopping_patience", 7)
    epochs_without_improvement = 0

    print(f"\nStarting training for {epochs} epoch(s)...\n")

    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()

        # Unfreeze backbone after freeze_epochs
        if epoch == freeze_epochs and epoch > start_epoch:
            unfreeze_all(model)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=train_cfg.get("lr", 1e-4),
                weight_decay=train_cfg.get("weight_decay", 0.01),
            )
            remaining = epochs - epoch
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=remaining, eta_min=1e-6,
            )
            params = count_parameters(model)
            print(f"  --- Unfreezing backbone ({params['trainable']:,} trainable params) ---")

        train_result = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler, amp_enabled, smoke_test=smoke_test,
        )
        val_result = evaluate(model, val_loader, device, amp_enabled=amp_enabled,
                              ordinal=ordinal_mode)
        scheduler.step()

        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"  Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_result['loss']:.4f} | "
            f"Val Acc: {val_result['accuracy']:.4f} | "
            f"Val F1: {val_result['macro_f1']:.4f} | "
            f"LR: {current_lr:.2e} | "
            f"Time: {epoch_time:.1f}s"
        )

        if wandb_active:
            import wandb
            log_dict = {
                "epoch": epoch + 1,
                "train/loss": train_result["loss"],
                "val/accuracy": val_result["accuracy"],
                "val/macro_f1": val_result["macro_f1"],
                "val/qwk": val_result["quadratic_weighted_kappa"],
                "val/mae": val_result["mae_grades"],
                "lr": current_lr,
            }
            for name, m in val_result["per_class"].items():
                log_dict[f"val/recall_{name}"] = m["recall"]
            wandb.log(log_dict)

        # Always save last.pt (for resuming)
        save_checkpoint(run_dir / "last.pt", model, optimizer, scheduler,
                        scaler, epoch, best_metric, cfg)

        # Save best.pt on improvement
        current_metric = val_result["macro_f1"]
        if current_metric > best_metric:
            best_metric = current_metric
            epochs_without_improvement = 0
            save_checkpoint(run_dir / "best.pt", model, optimizer, scheduler,
                            scaler, epoch, best_metric, cfg)
            print(f"    >> New best macro-F1: {best_metric:.4f} (saved best.pt)")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience and not smoke_test:
                print(f"    >> Early stopping after {patience} epochs without improvement")
                break

    # --- Final validation ---
    print("\n" + "=" * 60)
    print("Training complete. Final validation evaluation:")
    final_results = evaluate(model, val_loader, device, amp_enabled=amp_enabled,
                             ordinal=ordinal_mode)
    print_results(final_results, "Validation")

    # --- Save metrics.json ---
    git_commit = get_git_commit()
    pkg_versions = get_key_package_versions()

    metrics_path = run_dir / "metrics.json"
    final_results["run_tag"] = run_tag
    final_results["config"] = cfg
    final_results["seed"] = train_cfg.get("seed", 42)
    final_results["best_val_macro_f1"] = best_metric
    final_results["epochs_trained"] = epoch + 1
    final_results["device"] = str(device)
    final_results["timestamp"] = datetime.now().isoformat()
    final_results["git_commit"] = git_commit
    final_results["package_versions"] = pkg_versions
    save_results(final_results, metrics_path)

    if wandb_active:
        import wandb
        wandb.finish()

    # --- Experiment log ---
    append_experiment_log(run_tag, args.config, "completed", git_commit=git_commit)

    print(f"\nRun dir:  {run_dir}")
    print(f"Metrics:  {metrics_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
