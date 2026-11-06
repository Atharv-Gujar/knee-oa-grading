"""Ensemble evaluation on the validation set.

Averages softmax outputs of densenet121_base s42, s43, s44 on the
validation set. No training — loads best.pt checkpoints only.

Outputs:
  outputs/results/ensemble_val.json  — full metrics dict
  outputs/results/ensemble_val.md    — human-readable summary

Usage:
  python scripts/ensemble_val.py
  python scripts/ensemble_val.py --run-tags densenet121_base_s42 densenet121_base_s43
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"

import sys
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import get_dataloaders
from src.evaluate import GRADE_NAMES, print_results, save_results
from src.models import create_model

import sklearn.metrics as skm


def load_model_from_run(run_tag: str, device: torch.device) -> tuple[torch.nn.Module, dict]:
    """Load best.pt from a run dir. Returns (model, cfg)."""
    run_dir = RUNS_DIR / run_tag
    best_pt = run_dir / "best.pt"
    config_yaml = run_dir / "config.yaml"

    if not best_pt.exists():
        raise FileNotFoundError(f"No best.pt in {run_dir}")
    if not config_yaml.exists():
        raise FileNotFoundError(f"No config.yaml in {run_dir}")

    cfg = yaml.safe_load(config_yaml.read_text())
    ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
    best_epoch = ckpt.get("epoch", "?")

    model = create_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"  Loaded {run_tag}  (best epoch {best_epoch + 1 if isinstance(best_epoch, int) else '?'})")
    return model, cfg


@torch.no_grad()
def get_softmax_probs(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    amp_enabled: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return softmax probabilities and labels for all val samples.

    Returns:
        probs:  (N, num_classes) float32 numpy array
        labels: (N,) int numpy array
    """
    all_probs = []
    all_labels = []
    for batch in dataloader:
        images = batch["image"].to(device)
        labels = batch["label"]
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
        probs = torch.softmax(logits, dim=1).cpu()
        all_probs.append(probs)
        all_labels.append(labels)
    return (
        torch.cat(all_probs).numpy().astype(np.float32),
        torch.cat(all_labels).numpy(),
    )


def compute_metrics(labels: np.ndarray, preds: np.ndarray) -> dict:
    """Compute all standard metrics from labels and predictions."""
    accuracy = float(skm.accuracy_score(labels, preds))
    macro_f1 = float(skm.f1_score(labels, preds, average="macro", zero_division=0))
    qwk = float(skm.cohen_kappa_score(labels, preds, weights="quadratic"))
    mae = float(skm.mean_absolute_error(labels, preds))
    within_one = float(np.mean(np.abs(preds - labels) <= 1))
    cm = skm.confusion_matrix(labels, preds, labels=list(range(5))).tolist()

    precision, recall, f1, support = skm.precision_recall_fscore_support(
        labels, preds, labels=list(range(5)), zero_division=0
    )
    per_class = {}
    for i, name in enumerate(GRADE_NAMES):
        per_class[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "quadratic_weighted_kappa": qwk,
        "mae_grades": mae,
        "within_one_grade_accuracy": within_one,
        "per_class": per_class,
        "confusion_matrix": cm,
        "num_samples": int(len(labels)),
    }


def metrics_to_markdown(ensemble_results: dict, single_results: list[dict]) -> str:
    """Format ensemble vs single-model comparison table."""
    lines = [
        "# Ensemble Validation Results\n",
        "> Ensemble = average softmax of densenet121_base s42+s43+s44 (val set, best.pt each).  ",
        "> No training performed. Test set **not** evaluated.\n",
        "| Model | Macro-F1 | QWK | MAE | ±1 Acc | KL0 Rec | KL1 Rec | KL2 Rec | KL3 Rec | KL4 Rec |",
        "|-------|----------|-----|-----|--------|---------|---------|---------|---------|---------|",
    ]

    def row(label, r):
        pc = r["per_class"]
        return (
            f"| {label} "
            f"| {r['macro_f1']:.4f} "
            f"| {r['quadratic_weighted_kappa']:.4f} "
            f"| {r['mae_grades']:.4f} "
            f"| {r['within_one_grade_accuracy']:.4f} "
            f"| {pc['KL0']['recall']:.3f} "
            f"| {pc['KL1']['recall']:.3f} "
            f"| {pc['KL2']['recall']:.3f} "
            f"| {pc['KL3']['recall']:.3f} "
            f"| {pc['KL4']['recall']:.3f} |"
        )

    lines.append(row("**ensemble (s42+43+44)**", ensemble_results))
    for r in single_results:
        lines.append(row(r["run_tag"], r))

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-tags", nargs="+",
        default=["densenet121_base_s42", "densenet121_base_s43", "densenet121_base_s44"],
        help="Run tags to ensemble (order does not matter).",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[ensemble_val] Device: {device}")
    print(f"[ensemble_val] Ensembling: {args.run_tags}\n")

    # Load val loader using the config from the first run tag
    first_cfg_path = RUNS_DIR / args.run_tags[0] / "config.yaml"
    first_cfg = yaml.safe_load(first_cfg_path.read_text())
    amp_enabled = first_cfg.get("training", {}).get("amp", True) and device.type == "cuda"
    loaders = get_dataloaders(first_cfg)
    val_loader = loaders["val"]
    print(f"  Val samples: {len(val_loader.dataset)}\n")

    # Collect per-model softmax + per-model metrics
    all_probs = []
    all_labels_ref = None
    single_results = []

    for tag in args.run_tags:
        print(f"Loading {tag}...")
        model, cfg = load_model_from_run(tag, device)
        probs, labels = get_softmax_probs(model, val_loader, device, amp_enabled=amp_enabled)
        all_probs.append(probs)

        if all_labels_ref is None:
            all_labels_ref = labels
        else:
            assert np.array_equal(labels, all_labels_ref), \
                f"Label mismatch between runs — loader not deterministic?"

        single_preds = probs.argmax(axis=1)
        single_m = compute_metrics(labels, single_preds)
        single_m["run_tag"] = tag
        single_results.append(single_m)
        print(f"  {tag}: macro-F1={single_m['macro_f1']:.4f}  QWK={single_m['quadratic_weighted_kappa']:.4f}")

    # Ensemble: average softmax, then argmax
    avg_probs = np.mean(all_probs, axis=0)   # (N, 5)
    ensemble_preds = avg_probs.argmax(axis=1)
    ensemble_results = compute_metrics(all_labels_ref, ensemble_preds)
    ensemble_results["source"] = "ensemble_softmax_average"
    ensemble_results["run_tags"] = args.run_tags
    ensemble_results["timestamp"] = datetime.now().isoformat()

    # Print
    print("\n" + "=" * 55)
    print("ENSEMBLE RESULTS")
    print("=" * 55)
    print(f"  Accuracy:            {ensemble_results['accuracy']:.4f}")
    print(f"  Macro-F1:            {ensemble_results['macro_f1']:.4f}")
    print(f"  Quadratic W. Kappa:  {ensemble_results['quadratic_weighted_kappa']:.4f}")
    print(f"  MAE (grades):        {ensemble_results['mae_grades']:.4f}")
    print(f"  +-1 Grade Accuracy:  {ensemble_results['within_one_grade_accuracy']:.4f}")
    print(f"\n  Per-class recall:")
    for name in GRADE_NAMES:
        m = ensemble_results["per_class"][name]
        print(f"    {name}: recall={m['recall']:.3f}  prec={m['precision']:.3f}  f1={m['f1']:.3f}")

    # Save JSON
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "ensemble_val.json"
    with open(json_path, "w") as f:
        json.dump({"ensemble": ensemble_results, "single_models": single_results}, f, indent=2)
    print(f"\nSaved -> {json_path}")

    # Save markdown
    md = metrics_to_markdown(ensemble_results, single_results)
    md_path = RESULTS_DIR / "ensemble_val.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"Saved -> {md_path}\n")
    print(md)


if __name__ == "__main__":
    main()

