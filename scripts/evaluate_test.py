"""Phase 5 test-set evaluator (and validation dry-run).

Safety contract
---------------
- Default mode runs on the VALIDATION set so you can review output first.
- Running on the test set requires --confirm-test explicitly.
- Results are saved with the git commit hash and checkpoint SHA-256 hash.
- The script refuses to overwrite an existing metrics_test.json unless
  the checkpoint or commit hash has changed (use --force to override).
- Temperature T is ALWAYS fit on the validation set, never the test set.
- Bootstrap resamples patients (filename[:7] = patient ID), not images.

Usage
-----
Dry run on validation (safe — no test set touched):
  python scripts/evaluate_test.py --tag densenet121_base_s42

Ensemble dry run:
  python scripts/evaluate_test.py --ensemble

Test-set evaluation (requires explicit flag):
  python scripts/evaluate_test.py --tag densenet121_base_s42 --confirm-test

All primary + secondary candidates:
  python scripts/evaluate_test.py --all-primary --confirm-test

See docs/phase5_protocol.md for the full protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"

sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import get_dataloaders
from src.evaluate import GRADE_NAMES
from src.models import create_model
from src.train import get_git_commit  # reuse helper

import sklearn.metrics as skm
from scipy.special import softmax as scipy_softmax


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# SHA-256 hashes recorded in docs/final_candidates.md (computed at freeze time).
# evaluate_test.py verifies these before any evaluation.
FROZEN_HASHES: dict[str, str] = {
    "densenet121_base_s42":   "c8e18a23ac13fe08cc3d1197bc382f6d7581f65cb90305cd6af49a754b458eb4",
    "densenet121_base_s43":   "e60db608bc47d10163ee52ba53aab26bd3c30b0d6d8623b7271413b53bf43b30",
    "densenet121_base_s44":   "982c64441f9663338469b175870477ecd55cd17663d58a9d114b3023919571a6",
    "resnet50_base_s42":      "4a0c22ba5e04825a49669d4c7c9abf6ef2452ec6acd6993760960deddaddd0ea",
    "resnet50_base_s43":      "185413d1bb5912f065a0e9d89c3b16fcd139e01254ce33a834d2217b32ba39d1",
    "resnet50_base_s44":      "d7961572921d6e5aa577f8f36d01f3ee9ffac5d8311eef241013dd87db59aa7e",
    "efficientnet_b0_base_s42": "50260feee5c1b83389a9b22570d4fe8e5a71f23c76423bcbea5df3d7ab949021",
    "efficientnet_b0_base_s43": "1b438ebb6259a2fd2e23f10bc530b309b5cef70476b538f7d61620edb71f72f6",
    "efficientnet_b0_base_s44": "53b386f1d8d55dd14726cff832467a6412eb7d5fc16cd7a3a3adc46c6ce1d4a3",
}


def assert_working_tree_clean() -> None:
    """Abort if the git working tree is dirty (modified, staged, or untracked non-output files)."""
    import subprocess
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        capture_output=True, text=True,
        cwd=str(PROJECT_ROOT),
    )
    dirty_lines = [
        line for line in result.stdout.splitlines()
        # Allow untracked files inside outputs/ (run artefacts) — they are gitignored anyway
        if line.strip() and not line[3:].startswith("outputs/")
    ]
    if dirty_lines:
        print("\n[ERROR] Git working tree is dirty. Commit or stash changes before evaluation.")
        for line in dirty_lines[:20]:
            print(f"  {line}")
        sys.exit(1)


def verify_checkpoint_hashes(tags: list[str]) -> None:
    """Verify SHA-256 of each best.pt against the frozen hashes table."""
    errors = []
    for tag in tags:
        if tag not in FROZEN_HASHES:
            errors.append(f"  {tag}: no frozen hash recorded — add it to FROZEN_HASHES")
            continue
        best_pt = RUNS_DIR / tag / "best.pt"
        if not best_pt.exists():
            errors.append(f"  {tag}: best.pt not found at {best_pt}")
            continue
        actual = sha256_file(best_pt)
        expected = FROZEN_HASHES[tag]
        if actual != expected:
            errors.append(
                f"  {tag}: hash mismatch!\n"
                f"    expected: {expected}\n"
                f"    actual  : {actual}\n"
                f"    Checkpoint may have been modified or replaced."
            )
    if errors:
        print("\n[ERROR] Checkpoint hash verification failed:")
        for e in errors:
            print(e)
        sys.exit(1)
    print(f"  [OK] All {len(tags)} checkpoint SHA-256 hashes verified.")


def infer_patient_id(filename: str) -> str:
    """Extract patient ID from filename like '9003658L.png' → '9003658'."""
    stem = Path(filename).stem          # e.g. '9003658L'
    return stem[:-1] if stem[-1] in "LR" else stem


@torch.no_grad()
def collect_logits(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return (logits, labels, filenames) for all samples in the loader."""
    all_logits, all_labels, all_names = [], [], []
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"]
        # 'path' is returned by KneeOADataset.__getitem__ as the full path string
        filenames = [Path(p).name for p in batch.get("path", [""] * len(labels))]
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(labels.numpy())
        all_names.extend(filenames)
    return (
        np.concatenate(all_logits).astype(np.float32),
        np.concatenate(all_labels),
        all_names,
    )


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Find T that minimises NLL of softmax(logits / T) on the given split.

    Uses scipy scalar minimisation. T is fit on VALIDATION only.
    """
    from scipy.optimize import minimize_scalar
    from scipy.special import log_softmax

    def nll(log_t):
        t = np.exp(log_t)  # keep T > 0
        lsm = log_softmax(logits / t, axis=1)
        return -lsm[np.arange(len(labels)), labels].mean()

    result = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    T = float(np.exp(result.x))
    return T


def apply_temperature(logits: np.ndarray, T: float) -> np.ndarray:
    return scipy_softmax(logits / T, axis=1)


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_all_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    filenames: list[str],
    n_bootstrap: int = 10_000,
    rng_seed: int = 42,
) -> dict:
    """Compute the full Phase 5 metric suite with patient-level bootstrap CIs.

    Args:
        labels:    (N,) true KL grades.
        preds:     (N,) predicted KL grades.
        probs:     (N, 5) calibrated softmax probabilities.
        filenames: (N,) image filenames for patient ID extraction.
        n_bootstrap: number of bootstrap resamples.
        rng_seed:  RNG seed for reproducibility.

    Returns:
        Dict with all metrics and 95% CI tuples.
    """
    N = len(labels)

    # --- Core metrics ---
    core = _core_metrics(labels, preds, probs)

    # --- Bootstrap (patient-level) ---
    # Group indices by patient ID
    patient_ids = [infer_patient_id(f) if f else str(i) for i, f in enumerate(filenames)]
    unique_patients = list(dict.fromkeys(patient_ids))  # preserve order, deduplicate
    patient_to_idx: dict[str, list[int]] = {}
    for i, pid in enumerate(patient_ids):
        patient_to_idx.setdefault(pid, []).append(i)

    rng = np.random.default_rng(rng_seed)
    boot_metrics: dict[str, list[float]] = {k: [] for k in [
        "accuracy", "macro_f1", "qwk", "mae", "within_one"
    ]}

    for _ in range(n_bootstrap):
        sampled_patients = rng.choice(unique_patients, size=len(unique_patients), replace=True)
        idx = [i for p in sampled_patients for i in patient_to_idx[p]]
        bl = labels[idx]
        bp = preds[idx]
        boot = _core_metrics(bl, bp, probs[idx])
        for k in boot_metrics:
            boot_metrics[k].append(boot[k])

    ci = {
        k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
        for k, v in boot_metrics.items()
    }

    # --- Early-OA metrics ---
    early_oa = _early_oa_metrics(labels, probs)

    return {
        **core,
        "bootstrap_95ci": ci,
        "early_oa": early_oa,
        "n_patients": len(unique_patients),
        "patient_level_bootstrap": True,
        "bootstrap_seed": rng_seed,
        "n_bootstrap": n_bootstrap,
    }


def _core_metrics(labels: np.ndarray, preds: np.ndarray, probs: np.ndarray) -> dict:
    accuracy = float(skm.accuracy_score(labels, preds))
    macro_f1 = float(skm.f1_score(labels, preds, average="macro", zero_division=0))
    qwk = float(skm.cohen_kappa_score(labels, preds, weights="quadratic"))
    mae = float(skm.mean_absolute_error(labels, preds))
    within_one = float(np.mean(np.abs(preds - labels) <= 1))
    cm = skm.confusion_matrix(labels, preds, labels=list(range(5))).tolist()

    prec, rec, f1, sup = skm.precision_recall_fscore_support(
        labels, preds, labels=list(range(5)), zero_division=0
    )
    per_class = {
        name: {"precision": float(prec[i]), "recall": float(rec[i]),
               "f1": float(f1[i]), "support": int(sup[i])}
        for i, name in enumerate(GRADE_NAMES)
    }

    # One-vs-rest AUC
    ovr_auc = {}
    for i, name in enumerate(GRADE_NAMES):
        try:
            ovr_auc[name] = float(skm.roc_auc_score(labels == i, probs[:, i]))
        except ValueError:
            ovr_auc[name] = float("nan")

    # ECE (15 bins)
    ece = _ece(labels, probs)

    return {
        "accuracy": accuracy, "macro_f1": macro_f1, "qwk": qwk, "mae": mae,
        "within_one": within_one, "per_class": per_class,
        "confusion_matrix": cm, "ovr_auc": ovr_auc, "ece": ece,
        "num_samples": int(len(labels)),
    }


def _early_oa_metrics(labels: np.ndarray, probs: np.ndarray) -> dict:
    """Compute early-OA sensitivity/specificity/AUC per phase5_protocol.md §3."""
    results = {}

    # --- KL0 vs KL1 (subset where true ∈ {0,1}) ---
    mask_01 = (labels == 0) | (labels == 1)
    if mask_01.sum() >= 2:
        lab_01 = labels[mask_01]
        pr_01 = probs[mask_01][:, :2]  # P(KL0), P(KL1)
        # Renormalise to 2-class
        pr_01 = pr_01 / pr_01.sum(axis=1, keepdims=True)
        score_01 = pr_01[:, 1]  # P(KL1) in renormalised distribution
        binary_01 = (lab_01 == 1).astype(int)
        preds_01 = (score_01 >= 0.5).astype(int)
        sensitivity_01 = float(skm.recall_score(binary_01, preds_01, pos_label=1, zero_division=0))
        specificity_01 = float(skm.recall_score(binary_01, preds_01, pos_label=0, zero_division=0))
        try:
            auc_01 = float(skm.roc_auc_score(binary_01, score_01))
        except ValueError:
            auc_01 = float("nan")
        results["kl0_vs_kl1"] = {
            "n_samples": int(mask_01.sum()),
            "sensitivity_kl1": sensitivity_01,
            "specificity_kl0": specificity_01,
            "auc": auc_01,
            "score_definition": "P(KL1) / (P(KL0)+P(KL1)) after renormalisation to 2-class",
        }

    # --- KL<=1 vs KL>=2 (all samples) ---
    binary_12 = (labels >= 2).astype(int)
    score_12 = probs[:, 2:].sum(axis=1)   # P(KL2)+P(KL3)+P(KL4)
    preds_12 = (score_12 >= 0.5).astype(int)
    sensitivity_12 = float(skm.recall_score(binary_12, preds_12, pos_label=1, zero_division=0))
    specificity_12 = float(skm.recall_score(binary_12, preds_12, pos_label=0, zero_division=0))
    try:
        auc_12 = float(skm.roc_auc_score(binary_12, score_12))
    except ValueError:
        auc_12 = float("nan")
    results["kl_le1_vs_kl_ge2"] = {
        "n_samples": int(len(labels)),
        "sensitivity_kl_ge2": sensitivity_12,
        "specificity_kl_le1": specificity_12,
        "auc": auc_12,
        "score_definition": "P(KL2)+P(KL3)+P(KL4) from calibrated softmax",
    }

    return results


def _ece(labels: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (15 bins, uniform width)."""
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        acc_b = correct[mask].mean()
        conf_b = confidences[mask].mean()
        ece += mask.sum() * abs(acc_b - conf_b)
    return float(ece / len(labels))


# ---------------------------------------------------------------------------
# Single-model evaluation
# ---------------------------------------------------------------------------

def evaluate_tag(
    tag: str,
    split: str,
    n_bootstrap: int,
    force: bool,
) -> dict:
    """Evaluate one run tag on the given split ('val' or 'test').

    Returns the full results dict. Also fits temperature on val and saves T.
    """
    run_dir = RUNS_DIR / tag
    best_pt = run_dir / "best.pt"
    config_yaml = run_dir / "config.yaml"
    out_key = "metrics_val" if split == "val" else "metrics_test"
    out_path = run_dir / f"{out_key}.json"

    if not best_pt.exists():
        raise FileNotFoundError(f"No best.pt in {run_dir}")

    # Checkpoint hash
    ckpt_hash = sha256_file(best_pt)
    git_commit = get_git_commit()

    # Hard guard: never overwrite an existing test-split result file.
    # --force only allows overwriting val results (dry runs).
    if out_path.exists():
        with open(out_path) as f:
            prev = json.load(f)
        if prev.get("split") == "test":
            print(
                f"\n[ERROR] {out_path} already contains test-set results (split=test).\n"
                f"  Test set was evaluated once; re-evaluation is not permitted.\n"
                f"  --force does NOT override this guard for test results."
            )
            sys.exit(1)
        # For val results: skip if same checkpoint+commit, honour --force
        if not force and prev.get("checkpoint_sha256") == ckpt_hash and prev.get("git_commit") == git_commit:
            print(f"  [skip] {out_path} already exists with same checkpoint+commit. Use --force to overwrite.")
            return prev

    cfg = yaml.safe_load(config_yaml.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = cfg.get("training", {}).get("amp", True) and device.type == "cuda"

    ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
    model = create_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()

    loaders = get_dataloaders(cfg)

    # Load temperature from committed file if it exists; only fit if absent.
    # This prevents refitting (and overwriting ECE fields) on subsequent runs.
    temp_path = run_dir / "temperature.json"
    if temp_path.exists():
        T = json.loads(temp_path.read_text())["temperature"]
        print(f"  Loaded existing temperature T={T:.4f} from {temp_path} (not refitting)")
    else:
        print(f"  Fitting temperature on val set...")
        val_logits, val_labels, val_names = collect_logits(model, loaders["val"], device, amp_enabled)
        T = fit_temperature(val_logits, val_labels)
        temp_path.write_text(json.dumps({
            "temperature": T,
            "fit_split": "val",
            "val_nll_before": float(-np.log(scipy_softmax(val_logits, axis=1)[
                np.arange(len(val_labels)), val_labels]).mean()),
            "val_nll_after": float(-np.log(apply_temperature(val_logits, T)[
                np.arange(len(val_labels)), val_labels]).mean()),
        }, indent=2))
        print(f"    Temperature T={T:.4f} saved to {temp_path}")

    # Evaluate on requested split
    loader = loaders[split]
    print(f"  Collecting logits on {split} ({len(loader.dataset)} samples)...")
    logits, labels, filenames = collect_logits(model, loader, device, amp_enabled)
    probs = apply_temperature(logits, T)
    preds = probs.argmax(axis=1)

    print(f"  Computing metrics with {n_bootstrap} bootstrap resamples (patient-level)...")
    results = compute_all_metrics(labels, preds, probs, filenames,
                                  n_bootstrap=n_bootstrap, rng_seed=42)

    results.update({
        "run_tag": tag,
        "split": split,
        "temperature": T,
        "checkpoint_sha256": ckpt_hash,
        "git_commit": git_commit,
        "timestamp": datetime.now().isoformat(),
        "best_epoch_1idx": ckpt.get("epoch", "?"),
    })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved -> {out_path}")
    return results


# ---------------------------------------------------------------------------
# Ensemble evaluation
# ---------------------------------------------------------------------------

def evaluate_ensemble(
    tags: list[str],
    split: str,
    n_bootstrap: int,
    force: bool,
) -> dict:
    """Average logits over multiple tags, apply ensemble temperature, evaluate."""
    out_path = RESULTS_DIR / (f"ensemble_val.json" if split == "val" else "ensemble_test.json")
    if out_path.exists():
        with open(out_path) as f:
            prev = json.load(f)
        # Hard guard: never overwrite existing test results
        if prev.get("split") == "test":
            print(
                f"\n[ERROR] {out_path} already contains test-set ensemble results (split=test).\n"
                f"  Test set was evaluated once; re-evaluation is not permitted.\n"
                f"  --force does NOT override this guard for test results."
            )
            sys.exit(1)
        if not force:
            print(f"  [skip] {out_path} already exists. Use --force to overwrite.")
            return prev

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_logits_val, all_logits_split = [], []
    labels_ref = None
    filenames_ref = None
    cfg_ref = None

    for tag in tags:
        run_dir = RUNS_DIR / tag
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        if cfg_ref is None:
            cfg_ref = cfg
        amp_enabled = cfg.get("training", {}).get("amp", True) and device.type == "cuda"
        ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        model = create_model(cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device).eval()

        loaders = get_dataloaders(cfg)
        val_logits, val_labels, val_names = collect_logits(model, loaders["val"], device, amp_enabled)
        all_logits_val.append(val_logits)
        if labels_ref is None:
            labels_ref = val_labels
            filenames_ref = val_names

        if split != "val":
            sp_logits, sp_labels, sp_names = collect_logits(model, loaders[split], device, amp_enabled)
            all_logits_split.append(sp_logits)
            if filenames_ref is None or split != "val":
                sp_labels_ref = sp_labels
                sp_filenames_ref = sp_names

        print(f"  Loaded {tag}")

    # Average logits (not softmax) — protocol §2
    avg_val_logits = np.mean(all_logits_val, axis=0)
    ens_temp_path = RESULTS_DIR / "ensemble_temperature.json"
    if ens_temp_path.exists():
        T = json.loads(ens_temp_path.read_text())["temperature"]
        print(f"  Loaded existing ensemble temperature T={T:.4f} from {ens_temp_path} (not refitting)")
    else:
        T = fit_temperature(avg_val_logits, labels_ref)
        ens_temp_path.write_text(json.dumps({
            "temperature": T,
            "fit_split": "val",
            "constituent_tags": tags,
        }, indent=2))
        print(f"  Ensemble T={T:.4f} saved to {ens_temp_path}")

    if split == "val":
        eval_logits = avg_val_logits
        eval_labels = labels_ref
        eval_filenames = filenames_ref
    else:
        eval_logits = np.mean(all_logits_split, axis=0)
        eval_labels = sp_labels_ref
        eval_filenames = sp_filenames_ref

    probs = apply_temperature(eval_logits, T)
    preds = probs.argmax(axis=1)

    print(f"  Computing ensemble metrics ({n_bootstrap} bootstrap resamples)...")
    results = compute_all_metrics(eval_labels, preds, probs, eval_filenames,
                                  n_bootstrap=n_bootstrap, rng_seed=42)
    results.update({
        "split": split, "source": "ensemble_logit_average",
        "constituent_tags": tags, "temperature": T,
        "git_commit": get_git_commit(),
        "timestamp": datetime.now().isoformat(),
    })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved -> {out_path}")
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

PRIMARY_TAGS = [
    "densenet121_base_s42",
    "densenet121_base_s43",
    "densenet121_base_s44",
]
SECONDARY_TAGS = [
    "resnet50_base_s42", "resnet50_base_s43", "resnet50_base_s44",
    "efficientnet_b0_base_s42", "efficientnet_b0_base_s43", "efficientnet_b0_base_s44",
]
ENSEMBLE_TAGS = PRIMARY_TAGS


def print_summary(results: dict) -> None:
    split = results.get("split", "?")
    tag = results.get("run_tag") or results.get("source", "ensemble")
    print(f"\n{'='*55}")
    print(f"{tag} — {split}")
    print(f"{'='*55}")
    print(f"  Accuracy:   {results['accuracy']:.4f}")
    print(f"  Macro-F1:   {results['macro_f1']:.4f}")
    print(f"  QWK:        {results['qwk']:.4f}")
    print(f"  MAE:        {results['mae']:.4f}")
    print(f"  +-1 Acc:    {results['within_one']:.4f}")
    print(f"  ECE:        {results['ece']:.4f}")
    if "bootstrap_95ci" in results:
        ci = results["bootstrap_95ci"]
        print(f"\n  95% CI (patient-level bootstrap, {results.get('n_bootstrap',10000)} resamples):")
        for k, (lo, hi) in ci.items():
            print(f"    {k:12s}: [{lo:.4f}, {hi:.4f}]")
    if "early_oa" in results:
        print("\n  Early-OA metrics:")
        for name, m in results["early_oa"].items():
            print(f"    {name}:")
            for k, v in m.items():
                if k != "score_definition":
                    print(f"      {k}: {v:.4f}" if isinstance(v, float) else f"      {k}: {v}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 evaluator")
    parser.add_argument("--tag", help="Single run tag to evaluate")
    parser.add_argument("--ensemble", action="store_true", help="Evaluate ensemble")
    parser.add_argument("--all-primary", action="store_true", help="Evaluate all primary + secondary + ensemble")
    parser.add_argument("--confirm-test", action="store_true",
                        help="REQUIRED to run on the test set. Without this flag, runs on val.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing results")
    parser.add_argument("--bootstrap", type=int, default=10_000, help="Bootstrap resamples (default 10000)")
    args = parser.parse_args()

    split = "test" if args.confirm_test else "val"
    if split == "val":
        print("\n" + "="*60)
        print("DRY RUN — evaluating on VALIDATION SET (no test data accessed)")
        print("Add --confirm-test to evaluate on the test set")
        print("="*60 + "\n")
    else:
        print("\n" + "="*60)
        print("TEST SET EVALUATION — results will be saved and cannot be undone")
        print("="*60 + "\n")
        # Safety guards: only needed for test set
        print("Running pre-flight checks...")
        assert_working_tree_clean()

    tags_to_run = []
    run_ensemble = False

    if args.tag:        tags_to_run = [args.tag]
    elif args.ensemble:
        run_ensemble = True
        tags_to_run = ENSEMBLE_TAGS
    elif args.all_primary:
        tags_to_run = PRIMARY_TAGS + SECONDARY_TAGS
        run_ensemble = True
    else:
        parser.print_help()
        sys.exit(0)

    # Verify checkpoint hashes for all tags (val dry-run too — catches silent corruption)
    all_tags_to_check = list(dict.fromkeys(tags_to_run + (ENSEMBLE_TAGS if run_ensemble else [])))
    if all_tags_to_check:
        print("Verifying checkpoint SHA-256 hashes...")
        verify_checkpoint_hashes(all_tags_to_check)

    all_results = []
    for tag in tags_to_run:
        print(f"\nEvaluating {tag} ({split})...")
        try:
            r = evaluate_tag(tag, split, n_bootstrap=args.bootstrap, force=args.force)
            print_summary(r)
            all_results.append(r)
        except Exception as e:
            print(f"  ERROR: {e}")

    if run_ensemble:
        print(f"\nEvaluating ensemble ({split})...")
        r = evaluate_ensemble(ENSEMBLE_TAGS, split, n_bootstrap=args.bootstrap, force=args.force)
        print_summary(r)
        all_results.append(r)

    print(f"\n[evaluate_test] Done. {len(all_results)} evaluation(s) completed on {split} set.")


if __name__ == "__main__":
    main()
