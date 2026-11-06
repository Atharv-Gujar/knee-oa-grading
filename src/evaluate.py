"""Evaluation utilities for knee OA grading.

Computes and returns:
  - Accuracy
  - Macro-F1
  - Per-class precision, recall, F1
  - Confusion matrix
  - Quadratic weighted kappa
  - Mean Absolute Error (in grades)

All metrics are computed on the VALIDATION set only during training.
The test set is reserved for Phase 5 (final evaluation).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_fscore_support,
)


GRADE_NAMES = ["KL0", "KL1", "KL2", "KL3", "KL4"]


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    amp_enabled: bool = False,
    ordinal: bool = False,
) -> dict:
    """Run the model on a dataloader and compute all metrics.

    Args:
        model: The trained model in eval mode.
        dataloader: Validation or test DataLoader.
        device: torch device (cpu or cuda).
        amp_enabled: Whether to use automatic mixed precision.
        ordinal: If True, use CORN threshold prediction (sigmoid > 0.5 sum)
                 instead of argmax. Set this for models trained with CORN loss.

    Returns:
        Dict containing all computed metrics.
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_logits = []

    for batch in dataloader:
        images = batch["image"].to(device)
        labels = batch["label"]

        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)

        if ordinal:
            from src.losses import corn_predict
            preds = corn_predict(logits.cpu())
        else:
            preds = logits.argmax(dim=1).cpu()

        all_preds.append(preds)
        all_labels.append(labels)
        all_logits.append(logits.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    all_logits = torch.cat(all_logits).numpy()

    # Core metrics
    accuracy = float(accuracy_score(all_labels, all_preds))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))

    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, labels=list(range(5)), zero_division=0
    )
    per_class = {}
    for i, name in enumerate(GRADE_NAMES):
        per_class[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(5)))

    # Quadratic weighted kappa
    qwk = float(cohen_kappa_score(all_labels, all_preds, weights="quadratic"))

    # Mean Absolute Error (in KL grades)
    mae = float(mean_absolute_error(all_labels, all_preds))

    # +-1 grade accuracy
    within_one = float(np.mean(np.abs(all_preds - all_labels) <= 1))

    results = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "quadratic_weighted_kappa": qwk,
        "mae_grades": mae,
        "within_one_grade_accuracy": within_one,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "num_samples": len(all_labels),
    }

    return results


def print_results(results: dict, split_name: str = "Validation") -> None:
    """Print evaluation results in a readable format.

    Args:
        results: Dict returned by evaluate().
        split_name: Name of the split (for display).
    """
    print(f"\n{'=' * 50}")
    print(f"{split_name} Results")
    print(f"{'=' * 50}")
    print(f"  Accuracy:            {results['accuracy']:.4f}")
    print(f"  Macro-F1:            {results['macro_f1']:.4f}")
    print(f"  Quadratic W. Kappa:  {results['quadratic_weighted_kappa']:.4f}")
    print(f"  MAE (grades):        {results['mae_grades']:.4f}")
    print(f"  +-1 Grade Accuracy:  {results['within_one_grade_accuracy']:.4f}")

    print(f"\n  Per-class metrics:")
    print(f"  {'Grade':<6} {'Prec':>6} {'Recall':>8} {'F1':>6} {'Support':>8}")
    print(f"  {'-' * 34}")
    for name in GRADE_NAMES:
        m = results["per_class"][name]
        print(f"  {name:<6} {m['precision']:>6.3f} {m['recall']:>8.3f} "
              f"{m['f1']:>6.3f} {m['support']:>8d}")

    print(f"\n  Confusion Matrix:")
    cm = results["confusion_matrix"]
    print(f"  {'':>6}", end="")
    for name in GRADE_NAMES:
        print(f" {name:>5}", end="")
    print()
    for i, row in enumerate(cm):
        print(f"  {GRADE_NAMES[i]:<6}", end="")
        for val in row:
            print(f" {val:>5}", end="")
        print()
    print()


def save_results(results: dict, path: Path) -> None:
    """Save evaluation results to a JSON file.

    Args:
        results: Dict returned by evaluate().
        path: Output file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to {path}")
