"""Quick script: compute ECE before and after temperature scaling for all candidates.

Runs one forward pass per model on the val set (no bootstrap). Updates temperature.json
with ece_before and ece_after fields. Prints a summary table.

Usage: python scripts/compute_ece.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"

sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import get_dataloaders
from src.models import create_model
from scipy.special import softmax as scipy_softmax


def _ece(labels: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        ece += mask.sum() * abs(correct[mask].mean() - confidences[mask].mean())
    return float(ece / len(labels))


@torch.no_grad()
def collect_val_logits(tag: str) -> tuple[np.ndarray, np.ndarray] | None:
    run_dir = RUNS_DIR / tag
    best_pt = run_dir / "best.pt"
    config_yaml = run_dir / "config.yaml"
    if not best_pt.exists() or not config_yaml.exists():
        print(f"  SKIP {tag}: missing best.pt or config.yaml")
        return None

    cfg = yaml.safe_load(config_yaml.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = cfg.get("training", {}).get("amp", True) and device.type == "cuda"

    ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
    model = create_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()

    loaders = get_dataloaders(cfg)
    all_logits, all_labels = [], []
    for batch in loaders["val"]:
        images = batch["image"].to(device)
        labels = batch["label"]
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(labels.numpy())

    return (
        np.concatenate(all_logits).astype(np.float32),
        np.concatenate(all_labels),
    )


SINGLE_TAGS = [
    "densenet121_base_s42", "densenet121_base_s43", "densenet121_base_s44",
    "resnet50_base_s42", "resnet50_base_s43", "resnet50_base_s44",
    "efficientnet_b0_base_s42", "efficientnet_b0_base_s43", "efficientnet_b0_base_s44",
]

ENSEMBLE_TAGS = ["densenet121_base_s42", "densenet121_base_s43", "densenet121_base_s44"]


def main() -> None:
    rows = []
    logits_cache: dict[str, np.ndarray] = {}
    labels_cache: dict[str, np.ndarray] = {}

    print(f"{'Tag':<32} {'T':>7} {'ECE-before':>12} {'ECE-after':>11} {'in-sample?':>12}")
    print("-" * 80)

    for tag in SINGLE_TAGS:
        result = collect_val_logits(tag)
        if result is None:
            continue
        logits, labels = result
        logits_cache[tag] = logits
        labels_cache[tag] = labels

        # Load T from temperature.json
        temp_path = RUNS_DIR / tag / "temperature.json"
        if not temp_path.exists():
            print(f"  SKIP {tag}: no temperature.json")
            continue
        with open(temp_path) as f:
            temp_data = json.load(f)
        T = temp_data["temperature"]

        # ECE before (T=1)
        probs_raw = scipy_softmax(logits, axis=1)
        ece_before = _ece(labels, probs_raw)

        # ECE after (T from val fit)
        probs_scaled = scipy_softmax(logits / T, axis=1)
        ece_after = _ece(labels, probs_scaled)

        # Update temperature.json
        temp_data["ece_before_temperature"] = ece_before
        temp_data["ece_after_temperature"] = ece_after
        temp_data["ece_in_sample_note"] = (
            "ECE after is in-sample for the val split (T was fit on val). "
            "ECE after on the test split is out-of-sample."
        )
        temp_path.write_text(json.dumps(temp_data, indent=2), encoding="utf-8")

        print(f"{tag:<32} {T:>7.4f} {ece_before:>12.4f} {ece_after:>11.4f} {'YES (val)':>12}")
        rows.append((tag, T, ece_before, ece_after))


    # Ensemble
    print("\nComputing ensemble ECE...")
    ens_logits_val = np.mean(
        [logits_cache[t] for t in ENSEMBLE_TAGS if t in logits_cache], axis=0
    )
    ens_labels = labels_cache.get("densenet121_base_s42")
    if ens_labels is not None:
        ens_temp_path = RESULTS_DIR / "ensemble_temperature.json"
        with open(ens_temp_path) as f:
            ens_temp = json.load(f)
        T_ens = ens_temp["temperature"]

        probs_raw_ens = scipy_softmax(ens_logits_val, axis=1)
        ece_before_ens = _ece(ens_labels, probs_raw_ens)
        probs_scaled_ens = scipy_softmax(ens_logits_val / T_ens, axis=1)
        ece_after_ens = _ece(ens_labels, probs_scaled_ens)

        ens_temp["ece_before_temperature"] = ece_before_ens
        ens_temp["ece_after_temperature"] = ece_after_ens
        ens_temp["ece_in_sample_note"] = (
            "ECE after is in-sample for the val split (T was fit on averaged val logits). "
            "ECE after on the test split is out-of-sample."
        )
        ens_temp_path.write_text(json.dumps(ens_temp, indent=2), encoding="utf-8")
        print(f"{'ensemble':<32} {T_ens:>7.4f} {ece_before_ens:>12.4f} {ece_after_ens:>11.4f} {'YES (val)':>12}")

    print("\nDone. temperature.json files updated with ece_before_temperature and ece_after_temperature.")


if __name__ == "__main__":
    main()

