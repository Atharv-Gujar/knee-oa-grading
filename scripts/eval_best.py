"""Re-evaluate best.pt for completed runs and save metrics_best.json.

Loads best.pt from each run dir, runs the model on the validation set,
and saves results to outputs/runs/<tag>/metrics_best.json.

metrics.json      = final-epoch validation (what train.py saves at the end)
metrics_best.json = best-epoch validation (loaded from best.pt)

Usage:
  python scripts/eval_best.py                                # all runs
  python scripts/eval_best.py resnet50_base_s42 resnet50_base_s43  # specific
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"

sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import get_dataloaders, get_val_transforms
from src.evaluate import evaluate, print_results, save_results
from src.models import create_model


def eval_run(run_tag: str) -> None:
    run_dir = RUNS_DIR / run_tag
    best_pt = run_dir / "best.pt"
    config_yaml = run_dir / "config.yaml"
    out_path = run_dir / "metrics_best.json"

    if not best_pt.exists():
        print(f"[skip] {run_tag}: no best.pt")
        return
    if not config_yaml.exists():
        print(f"[skip] {run_tag}: no config.yaml")
        return

    print(f"\n{'='*55}")
    print(f"Re-evaluating: {run_tag}")
    print(f"  best.pt  : {best_pt}")

    cfg = yaml.safe_load(config_yaml.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = cfg.get("training", {}).get("amp", True) and device.type == "cuda"
    ordinal_mode = cfg.get("loss", {}).get("name", "cross_entropy") == "corn"

    # Load checkpoint — get the best epoch number
    ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
    best_epoch = ckpt.get("epoch", "unknown")  # 0-indexed
    best_metric_ckpt = ckpt.get("best_metric", None)
    print(f"  best epoch (0-idx): {best_epoch}  "
          f"(epoch {best_epoch + 1 if isinstance(best_epoch, int) else '?'} of training)")

    # Build model and load weights
    model = create_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    # Val loader only — test set is never touched
    loaders = get_dataloaders(cfg)
    val_loader = loaders["val"]

    results = evaluate(model, val_loader, device, amp_enabled=amp_enabled,
                       ordinal=ordinal_mode)
    print_results(results, f"Best-epoch val ({run_tag})")

    # Annotate with provenance
    results["run_tag"] = run_tag
    results["source"] = "best.pt"
    results["best_epoch_0idx"] = best_epoch
    results["best_epoch_1idx"] = best_epoch + 1 if isinstance(best_epoch, int) else "unknown"
    results["best_macro_f1_at_checkpoint"] = best_metric_ckpt
    results["config"] = cfg
    results["timestamp"] = datetime.now().isoformat()

    save_results(results, out_path)
    print(f"  Saved -> {out_path}")


def main() -> None:
    if len(sys.argv) > 1:
        # Accept either a run tag ("densenet121_wce_s42") or a full/relative
        # path to the run dir ("outputs/runs/densenet121_wce_s42").
        tags = [Path(a).name for a in sys.argv[1:]]
    else:
        tags = sorted(d.name for d in RUNS_DIR.iterdir()
                      if d.is_dir() and (d / "best.pt").exists()
                      and not d.name.endswith("_smoke"))

    print(f"Runs to re-evaluate: {tags}")
    for tag in tags:
        eval_run(tag)
    print("\nDone.")


if __name__ == "__main__":
    main()

