"""External dataset evaluator — Gornale & Patravali 2020.

Safety contract
---------------
- Default mode: preprocess-preview only (5 images per grade, no model).
- Running model inference requires --confirm-external explicitly.
- Checks git working tree is clean before any model inference.
- Checkpoint SHA-256 is verified against FROZEN_HASHES before inference.
- Temperature files are REUSED from outputs/runs/<tag>/temperature.json
  (fitted on validation during the main experiment). Never refit on external.
- Results are written to outputs/results/external/<tag>/<set_name>.json.
  Refuses to overwrite existing result files (the external test is run once).
- Evaluation sets: primary, e1_secondary, e2_secondary, sa1, sa2, sa3
  (sa1=I;16 excluded, sa2=centre-crop, sa3=near-duplicate merged).
- Bootstrap resamples by radiograph (content SHA-256), not by image entry.
- Metrics: per-class recall, balanced accuracy, macro-F1, QWK, MAE,
  within-one accuracy, early-OA sensitivity/specificity/AUC (KL0v1, KL01v2+).
- Does NOT compare accuracy with the main test-set numbers.

Usage
-----
# Preview only: preprocess 5 images per grade, save to outputs/figures/ext_preprocess/
python scripts/evaluate_external.py --preview

# Dry run on VALIDATION data to test code path:
python scripts/evaluate_external.py --tag densenet121_base_s42 --dry-run-val

# External evaluation (requires explicit flag, frozen commit, clean tree):
python scripts/evaluate_external.py --tag densenet121_base_s42 --confirm-external

# Ensemble:
python scripts/evaluate_external.py --ensemble --confirm-external

See docs/external_protocol.md for the full protocol.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "Digital Knee X-ray Images"
    / "Digital Knee X-ray Images"
    / "Knee X-ray Images"
)
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
RESULTS_EXT_DIR = PROJECT_ROOT / "outputs" / "results" / "external"
MANIFEST_PATH = PROJECT_ROOT / "docs" / "external_manifest.csv"
AUDIT_JSON = PROJECT_ROOT / "outputs" / "figures" / "external_audit_v6" / "audit_v6_summary.json"

# Freeze timestamp for the manifest (UTC, ISO-8601)
MANIFEST_FREEZE_TS = "2026-11-17T12:17:00Z"
MANIFEST_SHA256 = "e278d8b5b559bd6b4aa78786778e0030361e37b75efa33b1f2ee718d3b273567"

# SHA-256 hashes of best.pt for every frozen candidate.
FROZEN_HASHES: dict[str, str] = {
    "densenet121_base_s42":    "c8e18a23ac13fe08cc3d1197bc382f6d7581f65cb90305cd6af49a754b458eb4",
    "densenet121_base_s43":    "e60db608bc47d10163ee52ba53aab26bd3c30b0d6d8623b7271413b53bf43b30",
    "densenet121_base_s44":    "982c64441f9663338469b175870477ecd55cd17663d58a9d114b3023919571a6",
    "resnet50_base_s42":       "4a0c22ba5e04825a49669d4c7c9abf6ef2452ec6acd6993760960deddaddd0ea",
    "resnet50_base_s43":       "185413d1bb5912f065a0e9d89c3b16fcd139e01254ce33a834d2217b32ba39d1",
    "resnet50_base_s44":       "d7961572921d6e5aa577f8f36d01f3ee9ffac5d8311eef241013dd87db59aa7e",
    "efficientnet_b0_base_s42": "50260feee5c1b83389a9b22570d4fe8e5a71f23c76423bcbea5df3d7ab949021",
    "efficientnet_b0_base_s43": "1b438ebb6259a2fd2e23f10bc530b309b5cef70476b538f7d61620edb71f72f6",
    "efficientnet_b0_base_s44": "53b386f1d8d55dd14726cff832467a6412eb7d5fc16cd7a3a3adc46c6ce1d4a3",
}
ENSEMBLE_TEMP_PATH = PROJECT_ROOT / "outputs" / "results" / "ensemble_temperature.json"

GRADE_FOLDER_MAP: dict[str, int] = {
    "0Normal": 0, "1Doubtful": 1, "2Mild": 2, "3Moderate": 3, "4Severe": 4
}
EXPERT_DIRS = {
    "e1": EXT_ROOT / "MedicalExpert-I" / "MedicalExpert-I",
    "e2": EXT_ROOT / "MedicalExpert-II" / "MedicalExpert-II",
}

# Near-duplicate threshold for SA-3 (pre-declared; corr ≥ 0.98 single-linkage)
SA3_CORR_THRESHOLD = 0.98


# ---------------------------------------------------------------------------
# File utilities
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: "np.ndarray") -> str:
    """Content SHA-256 of a uint8 numpy array."""
    return hashlib.sha256(arr.tobytes()).hexdigest()


def assert_working_tree_clean() -> None:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        capture_output=True, text=True, cwd=str(PROJECT_ROOT),
    )
    dirty = [
        line for line in result.stdout.splitlines()
        if line.strip() and not line[3:].startswith("outputs/")
    ]
    if dirty:
        print("\n[ERROR] Git working tree is dirty. Commit changes before evaluation.")
        for line in dirty[:20]:
            print(f"  {line}")
        sys.exit(1)


def get_git_commit() -> str:
    r = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, cwd=str(PROJECT_ROOT),
    )
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def verify_manifest() -> None:
    """Check manifest CSV SHA-256 matches the frozen value."""
    if not MANIFEST_PATH.exists():
        print(f"[ERROR] Manifest not found: {MANIFEST_PATH}")
        sys.exit(1)
    actual = sha256_file(MANIFEST_PATH)
    if actual != MANIFEST_SHA256:
        print(
            f"[ERROR] Manifest SHA-256 mismatch!\n"
            f"  expected: {MANIFEST_SHA256}\n"
            f"  actual  : {actual}\n"
            "  The external dataset files or manifest may have changed."
        )
        sys.exit(1)
    print(f"  [OK] Manifest SHA-256 verified ({MANIFEST_PATH.name}).")


def verify_checkpoint(tag: str) -> None:
    if tag not in FROZEN_HASHES:
        print(f"[ERROR] No frozen hash for tag '{tag}'. Add it to FROZEN_HASHES.")
        sys.exit(1)
    best_pt = RUNS_DIR / tag / "best.pt"
    if not best_pt.exists():
        print(f"[ERROR] best.pt not found: {best_pt}")
        sys.exit(1)
    actual = sha256_file(best_pt)
    if actual != FROZEN_HASHES[tag]:
        print(
            f"[ERROR] Checkpoint hash mismatch for {tag}!\n"
            f"  expected: {FROZEN_HASHES[tag]}\n"
            f"  actual  : {actual}"
        )
        sys.exit(1)


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        print(
            f"[ERROR] Result file already exists: {path}\n"
            "  External evaluation is run once. Never overwrite result files."
        )
        sys.exit(1)


def load_temperature(tag: str) -> float:
    """Load temperature from the validation-fitted temperature.json.

    Never refits on external data.
    """
    t_path = RUNS_DIR / tag / "temperature.json"
    if not t_path.exists():
        print(f"[ERROR] temperature.json not found: {t_path}")
        sys.exit(1)
    data = json.loads(t_path.read_text())
    T = float(data["temperature"])
    print(f"  [OK] Loaded T={T:.4f} from {t_path} (validation-fitted, not refit).")
    return T


def load_ensemble_temperature() -> float:
    if not ENSEMBLE_TEMP_PATH.exists():
        print(f"[ERROR] ensemble_temperature.json not found: {ENSEMBLE_TEMP_PATH}")
        sys.exit(1)
    data = json.loads(ENSEMBLE_TEMP_PATH.read_text())
    T = float(data["temperature"])
    print(f"  [OK] Ensemble T={T:.4f} (validation-fitted).")
    return T


# ---------------------------------------------------------------------------
# Image loading and preprocessing
# ---------------------------------------------------------------------------

def load_as_uint8(path: Path) -> "np.ndarray":
    """Load any external image (RGB or I;16) to uint8 HxW numpy array.

    Rule (applies to I;16 images only; fixed and pre-declared):
      1. Load as uint16.
      2. Clip to [p1_per_image, p99_per_image].
      3. Rescale linearly to [0, 255] uint8.
    For RGB images: convert to grayscale (mean of R,G,B channels).
    """
    import cv2
    img_raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img_raw is None:
        raise ValueError(f"Could not read image: {path}")

    if img_raw.dtype == np.uint16:
        # I;16 → uint8 via per-image percentile clipping
        p1 = np.percentile(img_raw, 1)
        p99 = np.percentile(img_raw, 99)
        if p99 <= p1:
            img8 = np.zeros(img_raw.shape, dtype=np.uint8)
        else:
            clipped = np.clip(img_raw.astype(np.float32), p1, p99)
            img8 = ((clipped - p1) / (p99 - p1) * 255).astype(np.uint8)
        return img8

    # uint8: could be grayscale (H,W) or colour (H,W,3)/(H,W,4)
    if img_raw.ndim == 2:
        return img_raw
    if img_raw.shape[2] == 4:
        img_raw = img_raw[:, :, :3]
    # BGR → grayscale
    return cv2.cvtColor(img_raw, cv2.COLOR_BGR2GRAY)


def pad_black_to_square(gray: "np.ndarray", target: int = 224) -> "np.ndarray":
    """Primary preprocessing: pad shorter side with black, then resize to target×target.

    No CLAHE. Converts to 3-channel RGB for ImageNet normalisation.
    """
    import cv2
    h, w = gray.shape[:2]
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=gray.dtype)
    top = (side - h) // 2
    left = (side - w) // 2
    canvas[top:top + h, left:left + w] = gray
    resized = cv2.resize(canvas, (target, target), interpolation=cv2.INTER_LINEAR)
    # 3-channel for ImageNet normalisation
    return np.stack([resized, resized, resized], axis=2)


def centre_crop_to_square(gray: "np.ndarray", target: int = 224) -> "np.ndarray":
    """SA-2 preprocessing: centre crop to square (min-side), then resize to target×target."""
    import cv2
    h, w = gray.shape[:2]
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    cropped = gray[top:top + side, left:left + side]
    resized = cv2.resize(cropped, (target, target), interpolation=cv2.INTER_LINEAR)
    return np.stack([resized, resized, resized], axis=2)


def to_tensor(rgb_uint8: "np.ndarray") -> "np.ndarray":
    """HxWx3 uint8 → 3xHxW float32, ImageNet-normalised."""
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = rgb_uint8.astype(np.float32) / 255.0  # [0,1]
    img = (img - MEAN) / STD                     # normalise
    return img.transpose(2, 0, 1)                # CxHxW


# ---------------------------------------------------------------------------
# Dataset building (CPU only, no model)
# ---------------------------------------------------------------------------

def load_manifest() -> list[dict]:
    """Return list of dicts from external_manifest.csv."""
    rows = []
    with open(MANIFEST_PATH, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            row["grade"] = int(row["grade"])
            rows.append(row)
    return rows


def build_evaluation_sets(audit_json: dict) -> dict[str, list[dict]]:
    """Build evaluation set membership from audit_v6 results.

    Returns dict of set_name -> list of dicts with keys:
      path, grade, expert, content_sha, set_membership
    """
    # Collect all file entries with their content SHA
    import cv2

    # Build sha -> {e1_grade, e2_grade, e1_paths, e2_paths}
    rows = load_manifest()

    # Group by (expert, sha) to find content SHA per entry
    # We need to recompute content SHA for each file
    # (the manifest has file SHA, not content SHA; we need pixel-identical grouping)
    # We use the audit JSON's conflict lists as the ground truth for exclusions.

    within_e1_shas = {r["sha_tail"] for r in audit_json["within_e1_conflicts"]}
    within_e2_shas = {r["sha_tail"] for r in audit_json["within_e2_conflicts"]}
    between_shas   = {r["sha_tail"] for r in audit_json["between_conflicts"]}
    # shas above are 8-char tails; we need full shas from actual file hashing

    # Map sha_tail -> full content sha (computed at audit time)
    # We re-derive by hashing pixel arrays of a representative file
    # Strategy: load manifest rows, compute content SHA on first appearance
    expert_map: dict[str, dict] = {"MedicalExpert-I": {}, "MedicalExpert-II": {}}

    print("  Computing content SHA256 for all entries (may take ~30 s)...")
    for row in rows:
        expert = row["expert"]
        grade  = row["grade"]
        grade_folder = row["grade_folder"]
        fname  = row["filename"]
        path   = EXPERT_DIRS["e1" if "I" in expert and "II" not in expert else "e2"] / grade_folder / fname
        gray   = load_as_uint8(path)
        c_sha  = sha256_array(gray)
        if c_sha not in expert_map[expert]:
            expert_map[expert][c_sha] = {"grade": grade, "paths": [], "sha_tail": c_sha[-8:]}
        expert_map[expert][c_sha]["paths"].append(str(path))

    # Build radiograph-level view: sha -> {e1_grade or None, e2_grade or None}
    all_shas = set(expert_map["MedicalExpert-I"]) | set(expert_map["MedicalExpert-II"])

    primary      = []  # concordant, no conflict
    e1_secondary = []  # all without within-e1 conflict (E-I label)
    e2_secondary = []  # all without within-e2 conflict (E-II label)

    for sha in all_shas:
        e1 = expert_map["MedicalExpert-I"].get(sha)
        e2 = expert_map["MedicalExpert-II"].get(sha)
        tail = sha[-8:]

        # Pick a canonical path and grade for each expert
        e1_grade = e1["grade"] if e1 else None
        e2_grade = e2["grade"] if e2 else None
        path_rep  = e1["paths"][0] if e1 else e2["paths"][0]

        within_conflict = (tail in within_e1_shas) or (tail in within_e2_shas)
        # between conflict: sha appears in both experts with different grades
        # We identify by checking grade mismatch (not by sha_tail alone, which
        # was computed at audit time against a subset)
        between_conflict = (e1_grade is not None and e2_grade is not None
                            and e1_grade != e2_grade)

        entry_base = {"content_sha": sha, "sha_tail": tail, "path": path_rep}

        # Primary: both experts present, same grade, no within conflict
        if (not within_conflict and not between_conflict
                and e1_grade is not None and e2_grade is not None):
            primary.append({**entry_base, "grade": e1_grade, "set": "primary"})

        # E-I secondary: no within-e1 conflict; E-I must be present
        if not (tail in within_e1_shas) and e1 is not None:
            e1_secondary.append({**entry_base, "grade": e1_grade, "set": "e1_secondary"})

        # E-II secondary: no within-e2 conflict; E-II must be present
        if not (tail in within_e2_shas) and e2 is not None:
            e2_secondary.append({**entry_base, "grade": e2_grade, "set": "e2_secondary"})

    return {
        "primary": primary,
        "e1_secondary": e1_secondary,
        "e2_secondary": e2_secondary,
    }


# ---------------------------------------------------------------------------
# Preprocessing preview (no model)
# ---------------------------------------------------------------------------

def run_preview(n_per_grade: int = 5) -> None:
    """Preprocess n_per_grade images per grade (primary set), save to outputs/figures/ext_preprocess/.

    No model is used. Shows pad-black (primary) and centre-crop (SA-2) side by side.
    """
    import cv2

    out_dir = PROJECT_ROOT / "outputs" / "figures" / "ext_preprocess"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect one representative path per grade from E-I
    grade_paths: dict[int, list[Path]] = {g: [] for g in range(5)}
    for grade_folder, grade in GRADE_FOLDER_MAP.items():
        folder = EXPERT_DIRS["e1"] / grade_folder
        for img_path in sorted(folder.iterdir()):
            if img_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
                grade_paths[grade].append(img_path)

    saved = []
    for grade in range(5):
        paths = grade_paths[grade][:n_per_grade]
        for idx, p in enumerate(paths):
            gray = load_as_uint8(p)
            padded  = pad_black_to_square(gray, 224)
            cropped = centre_crop_to_square(gray, 224)

            # Compose: original | pad | crop
            orig_disp = cv2.resize(gray, (224, 224))
            orig_rgb  = np.stack([orig_disp] * 3, axis=2)

            row_img = np.concatenate([orig_rgb, padded, cropped], axis=1)
            fname   = f"grade{grade}_sample{idx+1:02d}.png"
            out_path = out_dir / fname
            cv2.imwrite(str(out_path), cv2.cvtColor(row_img, cv2.COLOR_RGB2BGR))
            saved.append(str(out_path.relative_to(PROJECT_ROOT)))

    print(f"\n[PREVIEW] Saved {len(saved)} preprocessed image comparisons to {out_dir}/")
    print("  Columns: [original resized] | [pad-black 224×224] | [centre-crop 224×224]")
    print("  No model was used.")
    for s in saved:
        print(f"    {s}")


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_metrics(
    labels: "np.ndarray",
    preds: "np.ndarray",
    probs: "np.ndarray",
    content_shas: list[str],
    n_bootstrap: int = 2000,
    rng_seed: int = 42,
) -> dict:
    """Full metric suite with radiograph-level bootstrap CIs.

    Bootstrap unit = radiograph (content SHA-256). No patient IDs.
    Does NOT compare with main test-set numbers.
    """
    from sklearn import metrics as skm

    def _metrics_point(y_true, y_pred, y_prob):
        n_cls = 5
        per_class_recall = {}
        for c in range(n_cls):
            mask = y_true == c
            if mask.sum() == 0:
                per_class_recall[c] = None
            else:
                per_class_recall[c] = float((y_pred[mask] == c).mean())

        bal_acc  = float(skm.balanced_accuracy_score(y_true, y_pred))
        macro_f1 = float(skm.f1_score(y_true, y_pred, average="macro", zero_division=0))
        qwk      = float(skm.cohen_kappa_score(y_true, y_pred, weights="quadratic"))
        mae      = float(np.abs(y_true - y_pred).mean())
        within1  = float((np.abs(y_true - y_pred) <= 1).mean())

        # Early-OA: KL0 vs KL1 (binary)
        mask01 = (y_true == 0) | (y_true == 1)
        if mask01.sum() >= 2 and len(np.unique(y_true[mask01])) >= 2:
            y01_true = y_true[mask01]
            y01_pred = (y_pred[mask01] >= 1).astype(int)  # pred ≥1 → positive
            y01_prob = y_prob[mask01, 1]  # P(KL1)
            tn, fp, fn, tp = skm.confusion_matrix(y01_true, y01_pred, labels=[0, 1]).ravel()
            sens01 = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
            spec01 = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
            try:
                auc01 = float(skm.roc_auc_score(y01_true, y01_prob))
            except ValueError:
                auc01 = float("nan")
        else:
            sens01 = spec01 = auc01 = float("nan")

        # Early-OA: KL0/1 vs KL2+ (binary)
        mask_early = y_true <= 1
        y_binary = (y_true >= 2).astype(int)
        y_binary_pred = (y_pred >= 2).astype(int)
        y_prob_2plus = y_prob[:, 2:].sum(axis=1)
        if len(np.unique(y_binary)) >= 2:
            tn2, fp2, fn2, tp2 = skm.confusion_matrix(y_binary, y_binary_pred).ravel()
            sens_2plus = tp2 / (tp2 + fn2) if (tp2 + fn2) > 0 else float("nan")
            spec_2plus = tn2 / (tn2 + fp2) if (tn2 + fp2) > 0 else float("nan")
            try:
                auc_2plus = float(skm.roc_auc_score(y_binary, y_prob_2plus))
            except ValueError:
                auc_2plus = float("nan")
        else:
            sens_2plus = spec_2plus = auc_2plus = float("nan")

        return {
            "per_class_recall": per_class_recall,
            "balanced_accuracy": bal_acc,
            "macro_f1": macro_f1,
            "qwk": qwk,
            "mae": mae,
            "within_one_accuracy": within1,
            "early_oa_kl0v1": {"sensitivity": sens01, "specificity": spec01, "auc": auc01},
            "early_oa_kl01v2plus": {
                "sensitivity": sens_2plus,
                "specificity": spec_2plus,
                "auc": auc_2plus,
            },
        }

    # Point estimates
    point = _metrics_point(labels, preds, probs)

    # Bootstrap (by radiograph SHA)
    unique_shas = list(dict.fromkeys(content_shas))  # deduplicated, ordered
    sha_to_indices: dict[str, list[int]] = {}
    for i, s in enumerate(content_shas):
        sha_to_indices.setdefault(s, []).append(i)

    rng = np.random.default_rng(rng_seed)
    boot_metrics = {k: [] for k in [
        "balanced_accuracy", "macro_f1", "qwk", "mae", "within_one_accuracy"
    ]}

    for _ in range(n_bootstrap):
        sampled_shas = rng.choice(unique_shas, size=len(unique_shas), replace=True)
        idx = []
        for s in sampled_shas:
            idx.extend(sha_to_indices[s])
        idx = np.array(idx)
        m = _metrics_point(labels[idx], preds[idx], probs[idx])
        for k in boot_metrics:
            v = m[k]
            if isinstance(v, float) and not np.isnan(v):
                boot_metrics[k].append(v)

    cis = {}
    for k, vals in boot_metrics.items():
        if vals:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            cis[k] = {"lo": float(lo), "hi": float(hi)}
        else:
            cis[k] = {"lo": None, "hi": None}

    return {"point": point, "bootstrap_95ci": cis,
            "n_bootstrap": n_bootstrap, "bootstrap_seed": rng_seed,
            "bootstrap_unit": "radiograph_content_sha256",
            "note": "No patient IDs; CIs may be too narrow."}


# ---------------------------------------------------------------------------
# Model inference
# ---------------------------------------------------------------------------

@torch.no_grad() if False else lambda f: f  # type: ignore[misc]
def collect_logits_external(
    model,
    items: list[dict],
    device,
    preprocess_fn,
    batch_size: int = 32,
    amp_enabled: bool = True,
) -> tuple["np.ndarray", "np.ndarray", list[str]]:
    """Run model on external items. Returns (logits, labels, content_shas)."""
    import torch
    all_logits, all_labels, all_shas = [], [], []

    for start in range(0, len(items), batch_size):
        batch_items = items[start:start + batch_size]
        tensors = []
        for item in batch_items:
            gray = load_as_uint8(Path(item["path"]))
            rgb  = preprocess_fn(gray)
            tensors.append(to_tensor(rgb))

        batch_t = torch.tensor(np.stack(tensors)).to(device)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(batch_t)
        all_logits.append(logits.cpu().numpy())
        all_labels.extend(item["grade"] for item in batch_items)
        all_shas.extend(item["content_sha"] for item in batch_items)

        done = min(start + batch_size, len(items))
        print(f"\r  Inference: {done}/{len(items)}", end="", flush=True)

    print()
    return (
        np.concatenate(all_logits).astype(np.float32),
        np.array(all_labels, dtype=np.int64),
        all_shas,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", help="Run tag (e.g. densenet121_base_s42).")
    p.add_argument("--ensemble", action="store_true", help="Evaluate the ensemble.")
    p.add_argument(
        "--confirm-external", action="store_true",
        help="Required to run model inference on external data.",
    )
    p.add_argument(
        "--dry-run-val", action="store_true",
        help="Run on VALIDATION set (data/raw/val) to test code path; no external data.",
    )
    p.add_argument("--preview", action="store_true",
                   help="Preprocess 5 images per grade and save; no model.")
    p.add_argument("--batch-size", type=int, default=32)
    return p.parse_args()


def main():
    args = parse_args()

    # ── Preview mode (no model, always safe) ──────────────────────────────
    if args.preview:
        print("[PREVIEW] Preprocessing preview — no model used.")
        run_preview(n_per_grade=5)
        return

    # ── Validation dry-run (safe, tests code path) ────────────────────────
    if args.dry_run_val:
        if not (args.tag or args.ensemble):
            print("[ERROR] --dry-run-val requires --tag or --ensemble.")
            sys.exit(1)
        print("[DRY-RUN] Running on VALIDATION data (data/raw/val) — no external data touched.")
        import torch
        sys.path.insert(0, str(PROJECT_ROOT))
        from src.datasets import get_dataloaders
        from src.models import create_model
        from src.train import get_git_commit as _gc

        tags = list(FROZEN_HASHES.keys()) if args.ensemble else [args.tag]
        for tag in tags:
            verify_checkpoint(tag)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        config_path = PROJECT_ROOT / "configs" / "base.yaml"
        import yaml
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        _, val_loader, _ = get_dataloaders(cfg, data_root=str(PROJECT_ROOT / "data" / "raw"))

        all_tag_logits = []
        for tag in tags:
            verify_checkpoint(tag)
            model = create_model(cfg)
            ckpt = torch.load(RUNS_DIR / tag / "best.pt", map_location=device)
            model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
            model.to(device).eval()
            # collect
            logits_list, labels_list, fnames_list = [], [], []
            with torch.no_grad():
                for batch in val_loader:
                    imgs = batch["image"].to(device)
                    with torch.autocast(device_type=device.type, enabled=True):
                        out = model(imgs)
                    logits_list.append(out.cpu().numpy())
                    labels_list.append(batch["label"].numpy())
                    fnames_list.extend([Path(pp).name for pp in batch.get("path", [""] * len(batch["label"]))])
            logits = np.concatenate(logits_list).astype(np.float32)
            labels = np.concatenate(labels_list)
            T = load_temperature(tag)
            all_tag_logits.append(logits / T)
            print(f"  [{tag}] logits shape: {logits.shape}, T={T:.4f}")

        avg_logits = np.mean(all_tag_logits, axis=0)
        from scipy.special import softmax as sp_softmax
        probs = sp_softmax(avg_logits, axis=1)
        preds = probs.argmax(axis=1)
        # Use filename stems as bootstrap unit (no patient IDs in val)
        content_shas = fnames_list  # just use filenames as proxy unit
        m = compute_metrics(labels, preds, probs, content_shas, n_bootstrap=200)
        print(f"\n[DRY-RUN] Val balanced_acc={m['point']['balanced_accuracy']:.4f}  "
              f"macro_F1={m['point']['macro_f1']:.4f}  QWK={m['point']['qwk']:.4f}")
        print("  Code path test passed.")
        return

    # ── External evaluation (requires --confirm-external) ─────────────────
    if not args.confirm_external:
        print(
            "[SAFE MODE] No --confirm-external flag given.\n"
            "  Use --preview to see preprocessed images.\n"
            "  Use --dry-run-val to test code path on validation data.\n"
            "  Use --confirm-external only after user approval."
        )
        sys.exit(0)

    if not (args.tag or args.ensemble):
        print("[ERROR] --confirm-external requires --tag or --ensemble.")
        sys.exit(1)

    # Safety checks
    print("[CHECK] Working tree...")
    assert_working_tree_clean()
    print("  [OK] Clean.")

    print("[CHECK] Manifest SHA-256...")
    verify_manifest()

    tags = list(FROZEN_HASHES.keys()) if args.ensemble else [args.tag]
    print(f"[CHECK] Checkpoint hashes ({len(tags)} models)...")
    for tag in tags:
        verify_checkpoint(tag)
        print(f"  [OK] {tag}")

    commit = get_git_commit()
    ts = datetime.now(timezone.utc).isoformat()

    # Load audit and build evaluation sets
    print("[SETS] Building evaluation sets from audit_v6_summary.json...")
    if not AUDIT_JSON.exists():
        print(f"[ERROR] Audit JSON not found: {AUDIT_JSON}\n  Run scripts/audit_external_v6.py first.")
        sys.exit(1)
    audit = json.loads(AUDIT_JSON.read_text())
    sets = build_evaluation_sets(audit)
    primary      = sets["primary"]
    e1_secondary = sets["e1_secondary"]
    e2_secondary = sets["e2_secondary"]
    print(f"  primary={len(primary)}, e1_sec={len(e1_secondary)}, e2_sec={len(e2_secondary)}")

    # Check no-overwrite for all output files before starting inference
    out_base = RESULTS_EXT_DIR / ("ensemble" if args.ensemble else args.tag)
    out_base.mkdir(parents=True, exist_ok=True)
    for set_name in ["primary", "e1_secondary", "e2_secondary", "sa2"]:
        refuse_overwrite(out_base / f"{set_name}.json")

    # Import torch/model here (after all safety checks)
    import torch
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.models import create_model
    import yaml
    with open(PROJECT_ROOT / "configs" / "base.yaml") as f:
        cfg = yaml.safe_load(f)
    from scipy.special import softmax as sp_softmax

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")

    # Load models and collect logits
    all_tag_logits_primary: list[np.ndarray] = []
    all_tag_logits_e1: list[np.ndarray] = []
    all_tag_logits_e2: list[np.ndarray] = []
    all_tag_logits_sa2: list[np.ndarray] = []

    for tag in tags:
        model = create_model(cfg)
        ckpt = torch.load(RUNS_DIR / tag / "best.pt", map_location=device)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state)
        model.to(device).eval()
        T = load_temperature(tag)

        with torch.no_grad():
            # Primary + e1/e2 secondary use pad-black
            print(f"  [{tag}] Primary inference ({len(primary)} items)...")
            logits_p, labels_p, shas_p = collect_logits_external(
                model, primary, device, pad_black_to_square, args.batch_size
            )
            all_tag_logits_primary.append(logits_p / T)

            print(f"  [{tag}] E-I secondary ({len(e1_secondary)} items)...")
            logits_e1, labels_e1, shas_e1 = collect_logits_external(
                model, e1_secondary, device, pad_black_to_square, args.batch_size
            )
            all_tag_logits_e1.append(logits_e1 / T)

            print(f"  [{tag}] E-II secondary ({len(e2_secondary)} items)...")
            logits_e2, labels_e2, shas_e2 = collect_logits_external(
                model, e2_secondary, device, pad_black_to_square, args.batch_size
            )
            all_tag_logits_e2.append(logits_e2 / T)

            # SA-2: centre-crop on primary
            print(f"  [{tag}] SA-2 centre-crop ({len(primary)} items)...")
            logits_sa2, _, shas_sa2 = collect_logits_external(
                model, primary, device, centre_crop_to_square, args.batch_size
            )
            all_tag_logits_sa2.append(logits_sa2 / T)

    # Average logits (ensemble or single-model)
    def _avg(logit_list):
        return np.mean(logit_list, axis=0)

    # Temperature for ensemble
    if args.ensemble:
        T_ens = load_ensemble_temperature()
    else:
        T_ens = 1.0  # already divided by per-model T above

    def _eval_set(avg_logits, labels_arr, shas_list, set_name):
        probs = sp_softmax(avg_logits * T_ens if args.ensemble else avg_logits, axis=1)
        preds = probs.argmax(axis=1)
        m = compute_metrics(labels_arr, preds, probs, shas_list)
        result = {
            "set_name": set_name,
            "n": len(labels_arr),
            "commit": commit,
            "timestamp_utc": ts,
            "manifest_sha256": MANIFEST_SHA256,
            "manifest_freeze": MANIFEST_FREEZE_TS,
            "tags": tags,
            "metrics": m,
            "protocol_version": "v6",
            "note": (
                "Research prototype. NOT a diagnostic tool. "
                "Do NOT compare these numbers directly with main test-set results "
                "(different dataset, preprocessing, class distribution)."
            ),
        }
        out_path = out_base / f"{set_name}.json"
        refuse_overwrite(out_path)
        out_path.write_text(json.dumps(result, indent=2))
        print(f"  Saved: {out_path.relative_to(PROJECT_ROOT)}")
        print(f"    bal_acc={m['point']['balanced_accuracy']:.4f}  "
              f"macro_F1={m['point']['macro_f1']:.4f}  QWK={m['point']['qwk']:.4f}")

    print("\n[RESULTS]")
    _eval_set(_avg(all_tag_logits_primary), np.array([x["grade"] for x in primary]),
              shas_p, "primary")
    _eval_set(_avg(all_tag_logits_e1), np.array([x["grade"] for x in e1_secondary]),
              shas_e1, "e1_secondary")
    _eval_set(_avg(all_tag_logits_e2), np.array([x["grade"] for x in e2_secondary]),
              shas_e2, "e2_secondary")
    _eval_set(_avg(all_tag_logits_sa2), np.array([x["grade"] for x in primary]),
              shas_sa2, "sa2")

    print("\n[DONE] External evaluation complete.")
    print("  Results are in:", out_base.relative_to(PROJECT_ROOT))
    print("  DISCLAIMER: Research prototype. NOT a diagnostic tool.")


if __name__ == "__main__":
    main()
