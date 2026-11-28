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
- Evaluation sets:
    primary       — concordant radiographs, no conflict (n=1566)
    e1_secondary  — no within-E-I conflict, E-I label (includes ~10 disagreements)
    e2_secondary  — no within-E-II conflict, E-II label
    sa1           — primary minus the 80 I;16 images per expert
    sa2           — primary with centre-crop preprocessing
    sa3           — primary with single-linkage near-dup merging (corr≥0.98)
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

# All candidates (run by user):
python scripts/evaluate_external.py --all-candidates --confirm-external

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
AUDIT_JSON = (
    PROJECT_ROOT / "outputs" / "figures" / "external_audit_v6" / "audit_v6_summary.json"
)

MANIFEST_FREEZE_TS = "2026-11-17T12:17:00Z"
MANIFEST_SHA256 = "e278d8b5b559bd6b4aa78786778e0030361e37b75efa33b1f2ee718d3b273567"

FROZEN_HASHES: dict[str, str] = {
    "densenet121_base_s42":     "c8e18a23ac13fe08cc3d1197bc382f6d7581f65cb90305cd6af49a754b458eb4",
    "densenet121_base_s43":     "e60db608bc47d10163ee52ba53aab26bd3c30b0d6d8623b7271413b53bf43b30",
    "densenet121_base_s44":     "982c64441f9663338469b175870477ecd55cd17663d58a9d114b3023919571a6",
    "resnet50_base_s42":        "4a0c22ba5e04825a49669d4c7c9abf6ef2452ec6acd6993760960deddaddd0ea",
    "resnet50_base_s43":        "185413d1bb5912f065a0e9d89c3b16fcd139e01254ce33a834d2217b32ba39d1",
    "resnet50_base_s44":        "d7961572921d6e5aa577f8f36d01f3ee9ffac5d8311eef241013dd87db59aa7e",
    "efficientnet_b0_base_s42": "50260feee5c1b83389a9b22570d4fe8e5a71f23c76423bcbea5df3d7ab949021",
    "efficientnet_b0_base_s43": "1b438ebb6259a2fd2e23f10bc530b309b5cef70476b538f7d61620edb71f72f6",
    "efficientnet_b0_base_s44": "53b386f1d8d55dd14726cff832467a6412eb7d5fc16cd7a3a3adc46c6ce1d4a3",
}
ENSEMBLE_TEMP_PATH = PROJECT_ROOT / "outputs" / "results" / "ensemble_temperature.json"

ALL_CANDIDATE_TAGS = list(FROZEN_HASHES.keys())

GRADE_FOLDER_MAP: dict[str, int] = {
    "0Normal": 0, "1Doubtful": 1, "2Mild": 2, "3Moderate": 3, "4Severe": 4
}
EXPERT_DIRS = {
    "e1": EXT_ROOT / "MedicalExpert-I" / "MedicalExpert-I",
    "e2": EXT_ROOT / "MedicalExpert-II" / "MedicalExpert-II",
}

SA3_CORR_THRESHOLD = 0.98  # pre-declared; see docs/external_protocol.md §3

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# File / git utilities
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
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
    if not MANIFEST_PATH.exists():
        print(f"[ERROR] Manifest not found: {MANIFEST_PATH}")
        sys.exit(1)
    actual = sha256_file(MANIFEST_PATH)
    if actual != MANIFEST_SHA256:
        print(
            f"[ERROR] Manifest SHA-256 mismatch!\n"
            f"  expected: {MANIFEST_SHA256}\n"
            f"  actual  : {actual}"
        )
        sys.exit(1)
    print(f"  [OK] Manifest SHA-256 verified.")


def verify_checkpoint(tag: str) -> None:
    if tag not in FROZEN_HASHES:
        print(f"[ERROR] No frozen hash for tag '{tag}'.")
        sys.exit(1)
    best_pt = RUNS_DIR / tag / "best.pt"
    if not best_pt.exists():
        print(f"[ERROR] best.pt not found: {best_pt}")
        sys.exit(1)
    actual = sha256_file(best_pt)
    if actual != FROZEN_HASHES[tag]:
        print(f"[ERROR] Checkpoint hash mismatch for {tag}!")
        sys.exit(1)


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        print(
            f"[ERROR] Result file already exists: {path}\n"
            "  External evaluation is run once. Never overwrite result files."
        )
        sys.exit(1)


def load_temperature(tag: str) -> float:
    t_path = RUNS_DIR / tag / "temperature.json"
    if not t_path.exists():
        print(f"[ERROR] temperature.json not found: {t_path}")
        sys.exit(1)
    data = json.loads(t_path.read_text())
    T = float(data["temperature"])
    print(f"  [OK] T={T:.4f} from {t_path.name} (val-fitted, never refit).")
    return T


def load_ensemble_temperature() -> float:
    if not ENSEMBLE_TEMP_PATH.exists():
        print(f"[ERROR] ensemble_temperature.json not found: {ENSEMBLE_TEMP_PATH}")
        sys.exit(1)
    data = json.loads(ENSEMBLE_TEMP_PATH.read_text())
    T = float(data["temperature"])
    print(f"  [OK] Ensemble T={T:.4f} (val-fitted).")
    return T


# ---------------------------------------------------------------------------
# Image loading and preprocessing
# ---------------------------------------------------------------------------

def load_as_uint8(path: Path) -> np.ndarray:
    """Load any external image (RGB or I;16) to uint8 HxW numpy array (guaranteed 2-D).

    Rule for I;16 images (pre-declared, applies ONLY to those 80 images):
      1. Load as uint16.
      2. Clip to [p1_per_image, p99_per_image].
      3. Rescale linearly to [0, 255] uint8.
    For RGB/RGBA images: convert to grayscale (OpenCV BGR2GRAY).
    For mode-L (grayscale uint8): return as-is.

    The function always returns a 2-D (H × W) uint8 array regardless of the
    source image mode.  Callers (pad_black_to_square, centre_crop_to_square,
    _build_sa3) rely on this contract.
    """
    import cv2
    img_raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img_raw is None:
        raise ValueError(f"Could not read image: {path}")

    if img_raw.dtype == np.uint16:
        # I;16 conversion: p1-p99 clip + linear rescale (pre-declared rule)
        if img_raw.ndim == 3:
            img_raw = cv2.cvtColor(img_raw, cv2.COLOR_BGR2GRAY).astype(np.uint16)
        p1  = np.percentile(img_raw, 1)
        p99 = np.percentile(img_raw, 99)
        if p99 <= p1:
            return np.zeros(img_raw.shape[:2], dtype=np.uint8)
        clipped = np.clip(img_raw.astype(np.float32), p1, p99)
        return ((clipped - p1) / (p99 - p1) * 255).astype(np.uint8)

    if img_raw.ndim == 2:
        # Already grayscale uint8 — the common case for training-set images.
        return img_raw.astype(np.uint8)

    # 3- or 4-channel uint8
    if img_raw.shape[2] == 4:
        img_raw = img_raw[:, :, :3]
    gray = cv2.cvtColor(img_raw, cv2.COLOR_BGR2GRAY)
    return gray  # 2-D uint8


def pad_black_to_square(gray: np.ndarray, target: int = 224) -> np.ndarray:
    """Primary preprocessing: pad shorter side with black, resize to target×target.

    No CLAHE. Output is 3-channel uint8 HxWx3 (R=G=B).
    """
    import cv2
    h, w = gray.shape[:2]
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=gray.dtype)
    top  = (side - h) // 2
    left = (side - w) // 2
    canvas[top:top + h, left:left + w] = gray
    resized = cv2.resize(canvas, (target, target), interpolation=cv2.INTER_LINEAR)
    return np.stack([resized, resized, resized], axis=2)


def centre_crop_to_square(gray: np.ndarray, target: int = 224) -> np.ndarray:
    """SA-2 preprocessing: centre crop to square (min-side), resize to target×target."""
    import cv2
    h, w = gray.shape[:2]
    side = min(h, w)
    top  = (h - side) // 2
    left = (w - side) // 2
    cropped = gray[top:top + side, left:left + side]
    resized = cv2.resize(cropped, (target, target), interpolation=cv2.INTER_LINEAR)
    return np.stack([resized, resized, resized], axis=2)


def to_tensor(rgb_uint8: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 → 3xHxW float32, ImageNet-normalised."""
    img = rgb_uint8.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return img.transpose(2, 0, 1)


# ---------------------------------------------------------------------------
# Manifest and evaluation set building
# ---------------------------------------------------------------------------

def load_manifest() -> list[dict]:
    rows = []
    with open(MANIFEST_PATH, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            row["grade"] = int(row["grade"])
            rows.append(row)
    return rows


def build_evaluation_sets(audit_json: dict) -> dict[str, list[dict]]:
    """Build all evaluation sets from audit_v6 results.

    Returns dict of set_name -> list of items with:
      path, grade, expert, content_sha, is_i16, preprocess
    """
    within_e1_tails = {r["sha_tail"] for r in audit_json["within_e1_conflicts"]}
    within_e2_tails = {r["sha_tail"] for r in audit_json["within_e2_conflicts"]}
    between_tails   = {r["sha_tail"] for r in audit_json["between_conflicts"]}

    print("  Building content SHA index (scanning pixels)...")
    # Group entries by content SHA (pixel-identical identity)
    expert_content: dict[str, dict[str, dict]] = {
        "MedicalExpert-I": {},
        "MedicalExpert-II": {},
    }

    manifest_rows = load_manifest()
    for row in manifest_rows:
        expert      = row["expert"]
        grade       = row["grade"]
        grade_folder= row["grade_folder"]
        fname       = row["filename"]
        expert_key  = "e1" if ("I" in expert and "II" not in expert) else "e2"
        path        = EXPERT_DIRS[expert_key] / grade_folder / fname
        gray        = load_as_uint8(path)
        c_sha       = sha256_array(gray)
        sha_tail    = c_sha[-8:]
        is_i16      = (gray.dtype == np.uint8 and  # already converted; check mode via cv2
                       _is_i16_file(path))

        if c_sha not in expert_content[expert]:
            expert_content[expert][c_sha] = {
                "grade": grade, "paths": [], "sha_tail": sha_tail, "is_i16": is_i16
            }
        expert_content[expert][c_sha]["paths"].append(str(path))

    # Build radiograph-level view
    all_shas = (set(expert_content["MedicalExpert-I"])
                | set(expert_content["MedicalExpert-II"]))

    primary      = []
    e1_secondary = []
    e2_secondary = []

    for sha in all_shas:
        e1 = expert_content["MedicalExpert-I"].get(sha)
        e2 = expert_content["MedicalExpert-II"].get(sha)
        tail = sha[-8:]

        e1_grade = e1["grade"] if e1 else None
        e2_grade = e2["grade"] if e2 else None
        path_rep  = e1["paths"][0] if e1 else e2["paths"][0]
        is_i16    = (e1 or e2)["is_i16"]

        within_conflict  = (tail in within_e1_tails) or (tail in within_e2_tails)
        between_conflict = (e1_grade is not None and e2_grade is not None
                            and e1_grade != e2_grade)

        base = {"content_sha": sha, "sha_tail": tail,
                "path": path_rep, "is_i16": is_i16}

        # Primary: both present, same grade, no within conflict
        if (not within_conflict and not between_conflict
                and e1_grade is not None and e2_grade is not None):
            primary.append({**base, "grade": e1_grade, "set": "primary"})

        # E-I secondary: no within-E-I conflict, E-I must be present
        if not (tail in within_e1_tails) and e1 is not None:
            e1_secondary.append({**base, "grade": e1_grade, "set": "e1_secondary"})

        # E-II secondary: no within-E-II conflict, E-II must be present
        if not (tail in within_e2_tails) and e2 is not None:
            e2_secondary.append({**base, "grade": e2_grade, "set": "e2_secondary"})

    # SA-1: primary minus I;16 images
    sa1 = [item for item in primary if not item["is_i16"]]

    # SA-3: near-dup merged primary (single-linkage corr >= 0.98)
    sa3 = _build_sa3(primary)

    return {
        "primary":      primary,
        "e1_secondary": e1_secondary,
        "e2_secondary": e2_secondary,
        "sa1":          sa1,
        "sa3":          sa3,
    }


def _is_i16_file(path: Path) -> bool:
    """Check if the original file is 16-bit (I;16 mode)."""
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return img is not None and img.dtype == np.uint16


def _build_sa3(primary: list[dict]) -> list[dict]:
    """SA-3: apply single-linkage near-dup merging at corr >= 0.98 on primary set.

    Within each single-linkage group at the threshold:
    - If all grades agree: keep one representative (lexicographically first path).
    - If grades conflict: exclude the whole group.

    Returns the deduplicated list of items.
    """
    import cv2
    n = len(primary)
    if n == 0:
        return []

    print(f"  SA-3: computing pairwise correlations for {n} primary images...")
    # Load all images at a reduced size for speed
    SIZE = 128  # thumbnail for correlation — coarser than audit but sufficient for SA-3 grouping
    thumbs = []
    for item in primary:
        gray = load_as_uint8(Path(item["path"]))
        import cv2 as cv2_
        t = cv2_.resize(gray, (SIZE, SIZE), interpolation=cv2_.INTER_AREA)
        # Ensure 2D grayscale before ravel: RGB images (3-channel) or any
        # unexpected ndim would produce vectors of different lengths and cause
        # np.stack to fail.  load_as_uint8 always returns uint8; convert here.
        if t.ndim == 3:
            t = cv2_.cvtColor(t, cv2_.COLOR_BGR2GRAY)
        thumbs.append(t.ravel().astype(np.float32))
        sys.stdout.write(f"\r    Loading {len(thumbs)}/{n}")
        sys.stdout.flush()
    print()

    thumbs_arr = np.stack(thumbs)  # n x (SIZE*SIZE)
    # Normalise each row
    mu  = thumbs_arr.mean(axis=1, keepdims=True)
    std = thumbs_arr.std(axis=1, keepdims=True)
    std[std < 1e-6] = 1e-6
    thumbs_norm = (thumbs_arr - mu) / std

    # Single-linkage clustering: union-find
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    # Scan pairs in batches of 200 to avoid memory explosion
    BATCH = 200
    merged = 0
    for i in range(0, n, BATCH):
        batch = thumbs_norm[i:i + BATCH]            # batch x D
        # correlations with all j > i (or all j != i in group)
        corr = batch @ thumbs_norm.T / (SIZE * SIZE)  # batch x n
        for bi, ci in enumerate(range(i, min(i + BATCH, n))):
            for cj in range(ci + 1, n):
                if corr[bi, cj] >= SA3_CORR_THRESHOLD:
                    union(ci, cj)
                    merged += 1
        sys.stdout.write(f"\r    Pairs processed: {min(i+BATCH, n)}/{n}")
        sys.stdout.flush()
    print(f" ({merged} edges above threshold)")

    # Build groups
    from collections import defaultdict
    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        groups[find(idx)].append(idx)

    result = []
    n_conflict_groups = 0
    n_singleton = 0
    n_merged_groups = 0
    for root, members in groups.items():
        grades = {primary[m]["grade"] for m in members}
        if len(grades) > 1:
            n_conflict_groups += 1
            continue  # exclude conflicting groups
        # Pick representative: member with lexicographically smallest path
        rep = min(members, key=lambda m: primary[m]["path"])
        item = dict(primary[rep])
        item["sa3_group_size"] = len(members)
        result.append(item)
        if len(members) == 1:
            n_singleton += 1
        else:
            n_merged_groups += 1

    print(f"  SA-3: {len(groups)} groups → {len(result)} kept, "
          f"{n_conflict_groups} conflicting groups excluded "
          f"({n_merged_groups} merged groups, {n_singleton} singletons).")
    return result


# ---------------------------------------------------------------------------
# Preprocessing preview
# ---------------------------------------------------------------------------

def run_preview(n_per_grade: int = 5) -> None:
    import cv2
    out_dir = PROJECT_ROOT / "outputs" / "figures" / "ext_preprocess"
    out_dir.mkdir(parents=True, exist_ok=True)

    grade_paths: dict[int, list[Path]] = {g: [] for g in range(5)}
    for grade_folder, grade in GRADE_FOLDER_MAP.items():
        folder = EXPERT_DIRS["e1"] / grade_folder
        for img_path in sorted(folder.iterdir()):
            if img_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
                grade_paths[grade].append(img_path)

    saved = []
    for grade in range(5):
        for idx, p in enumerate(grade_paths[grade][:n_per_grade]):
            gray    = load_as_uint8(p)
            padded  = pad_black_to_square(gray, 224)
            cropped = centre_crop_to_square(gray, 224)
            orig_disp = cv2.resize(gray, (224, 224))
            orig_rgb  = np.stack([orig_disp] * 3, axis=2)
            row_img   = np.concatenate([orig_rgb, padded, cropped], axis=1)
            fname     = f"grade{grade}_sample{idx+1:02d}.png"
            cv2.imwrite(str(out_dir / fname), cv2.cvtColor(row_img, cv2.COLOR_RGB2BGR))
            saved.append(fname)

    print(f"\n[PREVIEW] {len(saved)} images → {out_dir}/")
    print("  Columns: [original] | [pad-black 224×224] | [centre-crop 224×224]")
    print("  No model used.")


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    content_shas: list[str],
    n_bootstrap: int = 2000,
    rng_seed: int = 42,
) -> dict:
    """Full metric suite with radiograph-level bootstrap CIs (by content SHA)."""
    from sklearn import metrics as skm

    def _point(y_true, y_pred, y_prob):
        per_class_recall = {}
        for c in range(5):
            mask = y_true == c
            per_class_recall[c] = float((y_pred[mask] == c).mean()) if mask.sum() > 0 else None

        bal_acc  = float(skm.balanced_accuracy_score(y_true, y_pred))
        macro_f1 = float(skm.f1_score(y_true, y_pred, average="macro", zero_division=0))
        qwk      = float(skm.cohen_kappa_score(y_true, y_pred, weights="quadratic"))
        mae      = float(np.abs(y_true - y_pred).mean())
        within1  = float((np.abs(y_true - y_pred) <= 1).mean())

        # KL0 vs KL1
        mask01 = (y_true == 0) | (y_true == 1)
        if mask01.sum() >= 2 and len(np.unique(y_true[mask01])) >= 2:
            y01_t = y_true[mask01]
            y01_p = (y_pred[mask01] >= 1).astype(int)
            y01_pr = y_prob[mask01, 1]
            tn, fp, fn, tp = skm.confusion_matrix(y01_t, y01_p, labels=[0, 1]).ravel()
            sens01 = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
            spec01 = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
            try:
                auc01 = float(skm.roc_auc_score(y01_t, y01_pr))
            except ValueError:
                auc01 = float("nan")
        else:
            sens01 = spec01 = auc01 = float("nan")

        # KL0/1 vs KL2+
        y_bin     = (y_true >= 2).astype(int)
        y_bin_p   = (y_pred >= 2).astype(int)
        y_prob_2p = y_prob[:, 2:].sum(axis=1)
        if len(np.unique(y_bin)) >= 2:
            tn2, fp2, fn2, tp2 = skm.confusion_matrix(y_bin, y_bin_p).ravel()
            sens2p = tp2 / (tp2 + fn2) if (tp2 + fn2) > 0 else float("nan")
            spec2p = tn2 / (tn2 + fp2) if (tn2 + fp2) > 0 else float("nan")
            try:
                auc2p = float(skm.roc_auc_score(y_bin, y_prob_2p))
            except ValueError:
                auc2p = float("nan")
        else:
            sens2p = spec2p = auc2p = float("nan")

        return {
            "per_class_recall": per_class_recall,
            "balanced_accuracy": bal_acc,
            "macro_f1": macro_f1,
            "qwk": qwk,
            "mae": mae,
            "within_one_accuracy": within1,
            "early_oa_kl0v1":    {"sensitivity": sens01, "specificity": spec01, "auc": auc01},
            "early_oa_kl01v2p":  {"sensitivity": sens2p, "specificity": spec2p, "auc": auc2p},
        }

    point = _point(labels, preds, probs)

    # Bootstrap by radiograph SHA
    unique_shas  = list(dict.fromkeys(content_shas))
    sha_to_idx: dict[str, list[int]] = {}
    for i, s in enumerate(content_shas):
        sha_to_idx.setdefault(s, []).append(i)

    rng = np.random.default_rng(rng_seed)
    boot: dict[str, list] = {k: [] for k in [
        "balanced_accuracy", "macro_f1", "qwk", "mae", "within_one_accuracy"
    ]}
    for _ in range(n_bootstrap):
        samp = rng.choice(unique_shas, size=len(unique_shas), replace=True)
        idx  = np.array([j for s in samp for j in sha_to_idx[s]])
        m    = _point(labels[idx], preds[idx], probs[idx])
        for k in boot:
            v = m[k]
            if isinstance(v, float) and not np.isnan(v):
                boot[k].append(v)

    cis = {}
    for k, vals in boot.items():
        if vals:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            cis[k] = {"lo": float(lo), "hi": float(hi)}
        else:
            cis[k] = {"lo": None, "hi": None}

    return {
        "point": point,
        "bootstrap_95ci": cis,
        "n_bootstrap": n_bootstrap,
        "bootstrap_seed": rng_seed,
        "bootstrap_unit": "radiograph_content_sha256",
        "note": "No patient IDs; CIs may be too narrow.",
    }


# ---------------------------------------------------------------------------
# Model inference
# ---------------------------------------------------------------------------

def collect_logits_external(
    model,
    items: list[dict],
    device,
    preprocess_fn,
    batch_size: int = 32,
    amp_enabled: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Run model on external items. Returns (logits, labels, content_shas)."""
    import torch
    all_logits, all_labels, all_shas = [], [], []

    # Disable AMP on CPU: PyTorch 2.x autocast on CPU emits bfloat16
    # which cannot be converted to numpy directly.
    _amp = amp_enabled and device.type == "cuda"
    for start in range(0, len(items), batch_size):
        batch_items = items[start:start + batch_size]
        tensors = []
        for item in batch_items:
            gray = load_as_uint8(Path(item["path"]))
            rgb  = preprocess_fn(gray)
            tensors.append(to_tensor(rgb))

        batch_t = torch.tensor(np.stack(tensors)).to(device)
        with torch.no_grad():
            with torch.autocast(device_type=device.type, enabled=_amp):
                logits = model(batch_t)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.extend(item["grade"] for item in batch_items)
        all_shas.extend(item["content_sha"] for item in batch_items)

        done = min(start + batch_size, len(items))
        print(f"\r    {done}/{len(items)}", end="", flush=True)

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
    g = p.add_mutually_exclusive_group()
    g.add_argument("--tag", help="Single run tag (e.g. densenet121_base_s42).")
    g.add_argument("--ensemble", action="store_true", help="Evaluate the ensemble.")
    g.add_argument("--all-candidates", action="store_true",
                   help=(
                       "Evaluate each declared candidate separately: "
                       "10 candidates x 6 sets -> "
                       "outputs/results/external/protocol_candidates/<tag>/. "
                       "Single models use their own temperature; the DenseNet-121 "
                       "3-seed ensemble (s42+s43+s44) uses ensemble_temperature.json."
                   ))
    p.add_argument("--confirm-external", action="store_true",
                   help="Required to run model inference on external data.")
    p.add_argument("--dry-run-val", action="store_true",
                   help="Run on validation data to test code path; no external data.")
    p.add_argument("--preview", action="store_true",
                   help="Preprocess 5 images per grade and save; no model.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--build-sets-only", action="store_true",
                   help=(
                       "Build all evaluation sets and print n per grade. "
                       "No model, no result files. "
                       "Verifies counts match docs/external_protocol.md."
                   ))
    p.add_argument("--check-only", action="store_true",
                   help=(
                       "Run clean-tree, manifest, checkpoint-hash and set-building "
                       "checks for all 10 declared candidates; resolve temperature files; "
                       "print output folders; exit 0 without loading any model or scoring "
                       "any image."
                   ))
    return p.parse_args()


def _do_check_only() -> None:
    """--check-only: exercise all startup checks without scoring any image.

    Verifies: clean working tree, manifest, all 9 checkpoint hashes,
    temperature files for all 9 single-model tags, ensemble temperature,
    evaluation sets (hashes all 3,300 external images), and lists all
    10 declared candidates with their output folders. Exits 0 on success.
    Never loads a model; never scores an image.
    """
    print("[CHECK-ONLY] Starting pre-flight checks (no model, no scoring).")

    print("[CHECK] Working tree...")
    assert_working_tree_clean()
    print("  [OK] Clean.")

    print("[CHECK] Manifest...")
    verify_manifest()

    print(f"[CHECK] {len(FROZEN_HASHES)} checkpoint hash(es)...")
    for tag in FROZEN_HASHES:
        verify_checkpoint(tag)
        print(f"  [OK] {tag}")

    print("[CHECK] Temperature files (single models)...")
    for tag in FROZEN_HASHES:
        load_temperature(tag)

    print("[CHECK] Ensemble temperature file...")
    load_ensemble_temperature()

    print("[SETS] Building evaluation sets (hashes all external images)...")
    if not AUDIT_JSON.exists():
        print(f"[ERROR] Audit JSON not found: {AUDIT_JSON}")
        sys.exit(1)
    audit = json.loads(AUDIT_JSON.read_text())
    all_sets = build_evaluation_sets(audit)
    SET_NAMES_6 = ["primary", "e1_secondary", "e2_secondary", "sa1", "sa2", "sa3"]
    set_display = {
        "primary":      all_sets["primary"],
        "e1_secondary": all_sets["e1_secondary"],
        "e2_secondary": all_sets["e2_secondary"],
        "sa1":          all_sets["sa1"],
        "sa2":          all_sets["primary"],   # same radiographs, centre-crop geometry
        "sa3":          all_sets["sa3"],
    }
    for name in SET_NAMES_6:
        print(f"  {name}: {len(set_display[name])} images")

    _ENSEMBLE_TAGS_CHECK = [
        "densenet121_base_s42", "densenet121_base_s43", "densenet121_base_s44"
    ]
    _declared_candidates_check = [
        ("densenet121_base_s42",    ["densenet121_base_s42"],    False),
        ("densenet121_base_s43",    ["densenet121_base_s43"],    False),
        ("densenet121_base_s44",    ["densenet121_base_s44"],    False),
        ("densenet121_ensemble",    _ENSEMBLE_TAGS_CHECK,        True),
        ("resnet50_base_s42",       ["resnet50_base_s42"],       False),
        ("resnet50_base_s43",       ["resnet50_base_s43"],       False),
        ("resnet50_base_s44",       ["resnet50_base_s44"],       False),
        ("efficientnet_b0_base_s42", ["efficientnet_b0_base_s42"], False),
        ("efficientnet_b0_base_s43", ["efficientnet_b0_base_s43"], False),
        ("efficientnet_b0_base_s44", ["efficientnet_b0_base_s44"], False),
    ]
    protocol_dir = RESULTS_EXT_DIR / "protocol_candidates"
    print(f"[CANDIDATES] {len(_declared_candidates_check)} declared candidates:")
    for label, cand_tags, is_ens in _declared_candidates_check:
        out_base = protocol_dir / label
        done_sets = [n for n in SET_NAMES_6 if (out_base / f"{n}.json").exists()]
        status = f"{len(done_sets)}/6 sets done" if done_sets else "not started"
        ens_str = " [ensemble]" if is_ens else ""
        print(
            f"  {label}{ens_str}  ->  "
            f"{out_base.relative_to(PROJECT_ROOT)}  ({status})"
        )

    print(
        f"\n[CHECK-ONLY] All checks passed. "
        f"{len(_declared_candidates_check)} candidates, "
        f"{len(FROZEN_HASHES)} hashes, "
        f"{len(SET_NAMES_6)} sets. "
        "Exit 0."
    )
    sys.exit(0)


def _run_single_or_ensemble(
    tags: list[str],
    is_ensemble: bool,
    all_sets: dict[str, list[dict]],
    device,
    batch_size: int,
    out_base: Path,
    commit: str,
    ts: str,
) -> None:
    import torch
    import yaml
    from scipy.special import softmax as sp_softmax

    sys.path.insert(0, str(PROJECT_ROOT))
    from src.models import create_model

    # Load all models (each with its own run-dir config)
    models_T = []
    for tag in tags:
        verify_checkpoint(tag)
        tag_cfg = yaml.safe_load((RUNS_DIR / tag / "config.yaml").read_text())
        model = create_model(tag_cfg)
        ckpt  = torch.load(RUNS_DIR / tag / "best.pt", map_location=device)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state)
        model.to(device).eval()
        T = load_temperature(tag)
        models_T.append((model, T))

    T_ens = load_ensemble_temperature() if is_ensemble else 1.0

    def _infer_set(set_name: str, items: list[dict], preprocess_fn) -> None:
        if not items:
            print(f"  [{set_name}] empty — skipped.")
            return
        out_path = out_base / f"{set_name}.json"
        # Skip if the finished result already exists (safe rerun after partial crash).
        if out_path.exists():
            print(f"  [{set_name}] result already exists — skipping (safe rerun).")
            return
        refuse_overwrite(out_path)   # belt-and-suspenders: still errors on race
        print(f"  [{set_name}] n={len(items)}")

        all_scaled_logits = []
        for model, T in models_T:
            logits, labels, shas = collect_logits_external(
                model, items, device, preprocess_fn, batch_size
            )
            all_scaled_logits.append(logits / T)

        avg = np.mean(all_scaled_logits, axis=0)
        if is_ensemble:
            avg = avg / T_ens  # additional ensemble temperature
        probs = sp_softmax(avg, axis=1)
        preds = probs.argmax(axis=1)

        m = compute_metrics(labels, preds, probs, shas)
        result = {
            "set_name": set_name,
            "n": len(items),
            "commit": commit,
            "timestamp_utc": ts,
            "manifest_sha256": MANIFEST_SHA256,
            "manifest_freeze": MANIFEST_FREEZE_TS,
            "tags": tags,
            "is_ensemble": is_ensemble,
            "metrics": m,
            "protocol_version": "v6",
            "note": (
                "Research prototype. NOT a diagnostic tool. "
                "Do NOT compare these numbers directly with main test-set results "
                "(different dataset, preprocessing, class distribution)."
            ),
        }
        # Atomic write: write to .tmp first, rename on success.
        # A crash mid-write leaves a .tmp orphan (not the final .json),
        # so a rerun can re-evaluate this set rather than reading a corrupt file.
        tmp_path = out_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(result, indent=2))
        tmp_path.replace(out_path)  # atomic on POSIX; best-effort same-drive on Windows
        print(f"    bal_acc={m['point']['balanced_accuracy']:.4f}  "
              f"macro_F1={m['point']['macro_f1']:.4f}  QWK={m['point']['qwk']:.4f}  "
              f"→ {out_path.relative_to(PROJECT_ROOT)}")

    # Evaluate all sets
    _infer_set("primary",      all_sets["primary"],      pad_black_to_square)
    _infer_set("e1_secondary", all_sets["e1_secondary"], pad_black_to_square)
    _infer_set("e2_secondary", all_sets["e2_secondary"], pad_black_to_square)
    _infer_set("sa1",          all_sets["sa1"],          pad_black_to_square)
    _infer_set("sa2",          all_sets["primary"],      centre_crop_to_square)
    _infer_set("sa3",          all_sets["sa3"],          pad_black_to_square)



def _build_sets_only_mode() -> None:
    """--build-sets-only: build sets, print n per grade, verify protocol counts.

    Expected primary counts (from docs/external_protocol.md and
    outputs/figures/external_audit_v6 summary):
        total primary n = 1,566
        per-grade: KL0=469, KL1=469, KL2=219, KL3=203, KL4=206

    Exits non-zero if any count differs.
    """
    import json
    from collections import Counter

    # --- build sets ---------------------------------------------------------
    if not AUDIT_JSON.exists():
        print(f"[ERROR] Audit JSON not found: {AUDIT_JSON}")
        sys.exit(1)
    audit = json.loads(AUDIT_JSON.read_text())
    print("[BUILD-SETS-ONLY] Building evaluation sets (hashing images)...")
    all_sets = build_evaluation_sets(audit)

    # --- exercise every image's preprocessing (no model) --------------------
    import cv2
    print("  Exercising pad_black_to_square on all primary images...")
    n_ok = 0
    for item in all_sets["primary"]:
        gray = load_as_uint8(Path(item["path"]))
        _ = pad_black_to_square(gray, 224)
        n_ok += 1
    print(f"    {n_ok} primary images preprocessed OK (pad-black).")

    print("  Exercising centre_crop_to_square on all primary images (SA-2)...")
    n_ok2 = 0
    for item in all_sets["primary"]:
        gray = load_as_uint8(Path(item["path"]))
        _ = centre_crop_to_square(gray, 224)
        n_ok2 += 1
    print(f"    {n_ok2} primary images preprocessed OK (centre-crop).")

    print("  Exercising load_as_uint8 on e1_secondary and e2_secondary...")
    for item in all_sets["e1_secondary"] + all_sets["e2_secondary"]:
        _ = load_as_uint8(Path(item["path"]))
    print(f"    {len(all_sets['e1_secondary'])} E-I + {len(all_sets['e2_secondary'])} E-II images loaded OK.")

    # --- print counts -------------------------------------------------------
    def grade_counts(items):
        c = Counter(item["grade"] for item in items)
        return [c.get(g, 0) for g in range(5)]

    # sa2 uses the same radiographs as primary but with centre-crop geometry;
    # build_evaluation_sets() does not return a "sa2" key — handle explicitly.
    set_display = {
        "primary":      all_sets["primary"],
        "e1_secondary": all_sets["e1_secondary"],
        "e2_secondary": all_sets["e2_secondary"],
        "sa1":          all_sets["sa1"],
        "sa2":          all_sets["primary"],   # same radiographs, centre-crop geometry
        "sa3":          all_sets["sa3"],
    }

    SET_NAMES = ["primary", "e1_secondary", "e2_secondary", "sa1", "sa2", "sa3"]
    print("\n[BUILD-SETS-ONLY] Set sizes and per-grade counts:")
    print(f"  {'Set':<16} {'n':>6}  {'KL0':>5} {'KL1':>5} {'KL2':>5} {'KL3':>5} {'KL4':>5}  {'note'}")
    print(f"  {'-'*16} {'-'*6}  {'-'*5} {'-'*5} {'-'*5} {'-'*5} {'-'*5}  {'-'*25}")
    counts = {}
    for name in SET_NAMES:
        items = set_display[name]
        gc = grade_counts(items)
        counts[name] = gc
        note = "(centre-crop geometry; same radiographs as primary)" if name == "sa2" else ""
        print(f"  {name:<16} {len(items):>6}  " +
              "  ".join(f"{g:>5}" for g in gc) + f"  {note}")

    # SA-3 group info
    sa3_groups_gt1 = sum(1 for item in all_sets["sa3"] if item.get("sa3_group_size", 1) > 1)
    print(f"\n  SA-3 merged groups (size>1): {sa3_groups_gt1}")

    # --- verify against protocol --------------------------------------------
    EXPECTED_PRIMARY_N    = 1566
    EXPECTED_PRIMARY_GC   = [469, 469, 219, 203, 206]  # KL0..KL4

    errors = []
    actual_n  = len(all_sets["primary"])
    actual_gc = counts["primary"]

    if actual_n != EXPECTED_PRIMARY_N:
        errors.append(
            f"  PRIMARY n: expected {EXPECTED_PRIMARY_N}, got {actual_n}"
        )
    for g, (exp, got) in enumerate(zip(EXPECTED_PRIMARY_GC, actual_gc)):
        if got != exp:
            errors.append(
                f"  PRIMARY KL{g}: expected {exp}, got {got}"
            )

    if errors:
        print("\n[BUILD-SETS-ONLY] MISMATCH — counts differ from protocol:")
        for e in errors:
            print(e)
        print("Stop. Do not run --confirm-external until this is resolved.")
        sys.exit(1)
    else:
        print("\n[BUILD-SETS-ONLY] All counts match docs/external_protocol.md. OK.")
        print("  primary n=1566, KL0/1/2/3/4=469/469/219/203/206 ✓")

def main():
    args = parse_args()

    if args.build_sets_only:
        _build_sets_only_mode()
        return

    if args.preview:
        print("[PREVIEW] Preprocessing preview — no model used.")
        run_preview(n_per_grade=5)
        return

    if args.dry_run_val:
        _do_dry_run_val(args)
        return

    if args.check_only:
        _do_check_only()
        return  # _do_check_only calls sys.exit(0); this is a safety fallback

    if not args.confirm_external:
        print(
            "[SAFE MODE] No --confirm-external flag given.\n"
            "  --preview        : see preprocessed images (no model)\n"
            "  --dry-run-val    : test code path on validation data\n"
            "  --confirm-external: run on external data (user approval required)"
        )
        sys.exit(0)

    # ── External evaluation ───────────────────────────────────────────────
    if not (args.tag or args.ensemble or args.all_candidates):
        print("[ERROR] Specify --tag, --ensemble, or --all-candidates.")
        sys.exit(1)

    if args.all_candidates:
        tags_and_ensemble = None  # handled per-candidate below
    elif args.ensemble:
        tags = ALL_CANDIDATE_TAGS[:3]  # DenseNet-121 s42/s43/s44
        is_ensemble = True
    else:
        tags = [args.tag]
        is_ensemble = False

    print("[CHECK] Working tree...")
    assert_working_tree_clean()
    print("  [OK] Clean.")
    print("[CHECK] Manifest...")
    verify_manifest()

    # Checkpoint hash check: collect all unique tags that will actually be loaded.
    # For --all-candidates the per-candidate list is built below; for --ensemble
    # and --tag the tags variable is already set.
    if args.all_candidates:
        # Build DECLARED_CANDIDATES here just to enumerate tags for hash check.
        _ens_tags_check = ["densenet121_base_s42", "densenet121_base_s43", "densenet121_base_s44"]
        _all_tags_check = list(FROZEN_HASHES.keys())   # all 9
    else:
        _all_tags_check = tags
    print(f"[CHECK] {len(_all_tags_check)} checkpoint hash(es)...")
    for tag in _all_tags_check:
        verify_checkpoint(tag)
        print(f"  [OK] {tag}")

    commit = get_git_commit()
    ts = datetime.now(timezone.utc).isoformat()

    print("[SETS] Building evaluation sets (this hashes all 3 300 images)...")
    if not AUDIT_JSON.exists():
        print(f"[ERROR] Audit JSON not found: {AUDIT_JSON}")
        sys.exit(1)
    audit = json.loads(AUDIT_JSON.read_text())
    all_sets = build_evaluation_sets(audit)
    for name, items in all_sets.items():
        print(f"  {name}: {len(items)}")

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")

    # Declared candidates:
    #   - 9 single models (each with its own temperature)
    #   - 1 DenseNet-121 3-seed ensemble (s42+s43+s44, ensemble_temperature.json)
    ENSEMBLE_TAGS = ["densenet121_base_s42", "densenet121_base_s43", "densenet121_base_s44"]
    DECLARED_CANDIDATES = [

        # (candidate_label, tags_list, is_ensemble_flag)
        ("densenet121_base_s42",    ["densenet121_base_s42"],    False),
        ("densenet121_base_s43",    ["densenet121_base_s43"],    False),
        ("densenet121_base_s44",    ["densenet121_base_s44"],    False),
        ("densenet121_ensemble",    ENSEMBLE_TAGS,               True),
        ("resnet50_base_s42",       ["resnet50_base_s42"],       False),
        ("resnet50_base_s43",       ["resnet50_base_s43"],       False),
        ("resnet50_base_s44",       ["resnet50_base_s44"],       False),
        ("efficientnet_b0_base_s42", ["efficientnet_b0_base_s42"], False),
        ("efficientnet_b0_base_s43", ["efficientnet_b0_base_s43"], False),
        ("efficientnet_b0_base_s44", ["efficientnet_b0_base_s44"], False),
    ]

    if args.all_candidates:
        candidates_to_run = DECLARED_CANDIDATES
    elif args.ensemble:
        candidates_to_run = [("densenet121_ensemble", ENSEMBLE_TAGS, True)]
    else:
        candidates_to_run = [(
            args.tag,
            [args.tag],
            False,
        )]

    protocol_dir = RESULTS_EXT_DIR / "protocol_candidates"

    SET_NAMES_6 = ["primary", "e1_secondary", "e2_secondary", "sa1", "sa2", "sa3"]
    for cand_label, cand_tags, cand_is_ensemble in candidates_to_run:
        print(f"\n[CANDIDATE] {cand_label}  (tags={cand_tags}  ensemble={cand_is_ensemble})")
        out_base = protocol_dir / cand_label
        out_base.mkdir(parents=True, exist_ok=True)

        # Pre-flight for this candidate: clean orphan .tmp files, report/skip done sets
        already_done = []
        for name in SET_NAMES_6:
            tmp_path = out_base / f"{name}.json.tmp"
            if tmp_path.exists():
                print(f"  [WARN] Removing orphan tmp: {tmp_path.name}")
                tmp_path.unlink()
            out_path = out_base / f"{name}.json"
            if out_path.exists():
                already_done.append(name)
        if already_done:
            print(f"  [INFO] Already done sets (skipped): {already_done}")
        if set(already_done) == set(SET_NAMES_6):
            print(f"  [INFO] All 6 sets done for {cand_label}. Skipping.")
            continue

        _run_single_or_ensemble(
            tags=cand_tags,
            is_ensemble=cand_is_ensemble,
            all_sets=all_sets,
            device=device,
            batch_size=args.batch_size,
            out_base=out_base,
            commit=commit,
            ts=ts,
        )

    print("\n[DONE] External evaluation complete.")
    if candidates_to_run:
        print(f"  Results: {protocol_dir.relative_to(PROJECT_ROOT)}/")
    print("  DISCLAIMER: Research prototype. NOT a diagnostic tool.")


def _do_dry_run_val(args) -> None:
    """Validation dry-run: tests the full code path without touching external data."""
    import torch
    import yaml
    from scipy.special import softmax as sp_softmax

    sys.path.insert(0, str(PROJECT_ROOT))
    from src.datasets import get_dataloaders
    from src.models import create_model

    if not (args.tag or args.ensemble or args.all_candidates):
        print("[ERROR] --dry-run-val requires --tag, --ensemble, or --all-candidates.")
        sys.exit(1)

    tags = (ALL_CANDIDATE_TAGS if (args.ensemble or args.all_candidates) else [args.tag])
    print(f"[DRY-RUN-VAL] Tags: {tags}")

    for tag in tags:
        verify_checkpoint(tag)

    # Use first tag's config for dataloading; all share the same data setup
    first_cfg = yaml.safe_load((RUNS_DIR / tags[0] / "config.yaml").read_text())
    loaders   = get_dataloaders(first_cfg)
    val_loader = loaders["val"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")

    all_scaled = []
    for tag in tags:
        tag_cfg = yaml.safe_load((RUNS_DIR / tag / "config.yaml").read_text())
        model = create_model(tag_cfg)
        ckpt  = torch.load(RUNS_DIR / tag / "best.pt", map_location=device)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state)
        model.to(device).eval()
        T = load_temperature(tag)

        logits_list, labels_list, fnames_list = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device)
                _amp_dv = device.type == "cuda"
                with torch.autocast(device_type=device.type, enabled=_amp_dv):
                    out = model(imgs)
                logits_list.append(out.float().cpu().numpy())
                labels_list.append(batch["label"].numpy())
                fnames_list.extend(
                    Path(pp).name for pp in batch.get("path", [""] * len(batch["label"]))
                )

        logits = np.concatenate(logits_list).astype(np.float32)
        labels = np.concatenate(labels_list)
        all_scaled.append(logits / T)
        print(f"  [{tag}] logits {logits.shape}, T={T:.4f}")

    avg = np.mean(all_scaled, axis=0)
    probs = sp_softmax(avg, axis=1)
    preds = probs.argmax(axis=1)

    # Quick metrics (no bootstrap for speed)
    from sklearn import metrics as skm
    bal_acc  = skm.balanced_accuracy_score(labels, preds)
    macro_f1 = skm.f1_score(labels, preds, average="macro", zero_division=0)
    qwk      = skm.cohen_kappa_score(labels, preds, weights="quadratic")
    print(f"\n[DRY-RUN-VAL] n={len(labels)}  "
          f"bal_acc={bal_acc:.4f}  macro_F1={macro_f1:.4f}  QWK={qwk:.4f}")
    per_cls = skm.recall_score(labels, preds, average=None, zero_division=0)
    for c, r in enumerate(per_cls):
        print(f"  KL{c} recall: {r:.4f}")
    print("[DRY-RUN-VAL] Code path OK. No external data was used.")


if __name__ == "__main__":
    main()
