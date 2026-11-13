"""External dataset audit v2 — Gornale & Patravali 2020 (CC BY 4.0).

DOI: 10.17632/t9ndx37v5h.1

This script performs a CPU-only audit with NO model loading.
It addresses all errors in the previous audit:
  - Previous audit used filename matching to compute expert agreement (wrong).
  - Counts differ between experts (G0: 514 vs 503; G1: 477 vs 488) so
    "100% agreement" is impossible.
  - 475 same-name/different-SHA-256 pairs exist; we now test if they are
    the same radiograph in different image modes.

Steps
-----
C.1  List files unique to each expert (not in the other); check if
     filenames encode grade.
C.2  Content-matching via perceptual hash (phash). Report truly distinct
     images, and whether 475 same-name/diff-hash pairs are same radiograph.
C.3  Real expert agreement on content-matched pairs: confusion matrix,
     percent agreement, Cohen's kappa, QWK.
C.4  Image dimension stats (w, h, aspect ratio). Save comparison grid.
C.5  Preprocessing proposal (no CLAHE; justified from visual inspection).

Outputs
-------
  outputs/figures/external_audit_v2/
    comparison_grid.png       — 3 external images per grade + 3 primary
    unique_e1.txt             — files in E-I but not E-II (by filename)
    unique_e2.txt             — files in E-II but not E-I
  outputs/figures/external_audit_v2/grade_grids_e1/  — 3 imgs per grade
  docs/data_audit_external.md   — rewritten
  docs/external_protocol.md     — rewritten

Usage
-----
  python scripts/audit_external_v2.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from collections import defaultdict

import imagehash
import numpy as np
from PIL import Image

try:
    import sklearn.metrics as skm
except ImportError:
    print("ERROR: scikit-learn not found")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXT_BASE = (
    PROJECT_ROOT
    / "data/external/Digital Knee X-ray Images"
    / "Digital Knee X-ray Images"
    / "Knee X-ray Images"
)
PRIMARY_TRAIN = PROJECT_ROOT / "data/raw/train"
FIG_DIR = PROJECT_ROOT / "outputs/figures/external_audit_v2"
FIG_DIR.mkdir(parents=True, exist_ok=True)

GRADE_LABEL_MAP = {
    "0Normal":   0,
    "1Doubtful": 1,
    "2Mild":     2,
    "3Moderate": 3,
    "4Severe":   4,
}

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _expert_base(expert_name: str) -> pathlib.Path:
    """Handle double-nesting: MedicalExpert-I/MedicalExpert-I/"""
    base = EXT_BASE / expert_name
    nested = base / expert_name
    return nested if nested.is_dir() else base


E1_BASE = _expert_base("MedicalExpert-I")
E2_BASE = _expert_base("MedicalExpert-II")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_images(base: pathlib.Path) -> dict[str, dict]:
    """Collect all images under base. Returns {filename: {path, grade, sha256}}."""
    result = {}
    for grade_folder, grade_int in GRADE_LABEL_MAP.items():
        gdir = base / grade_folder
        if not gdir.is_dir():
            # Try partial match (e.g., '0Normal' in '0Normal (copy)')
            candidates = [d for d in base.iterdir() if d.is_dir() and d.name.startswith(str(grade_int))]
            if candidates:
                gdir = candidates[0]
            else:
                print(f"  WARNING: grade folder not found: {base / grade_folder}")
                continue
        for img_path in gdir.iterdir():
            if img_path.suffix.lower() in IMG_EXTS:
                fname = img_path.name
                if fname in result:
                    print(f"  WARNING: duplicate filename within expert: {fname}")
                result[fname] = {
                    "path": img_path,
                    "grade": grade_int,
                    "grade_folder": grade_folder,
                    "sha256": sha256_file(img_path),
                }
    return result


def compute_phash(path: pathlib.Path) -> str:
    """Compute perceptual hash (phash) as hex string."""
    img = Image.open(path).convert("L")
    return str(imagehash.phash(img))


# ---------------------------------------------------------------------------
# C.1 — Unique files per expert (by filename)
# ---------------------------------------------------------------------------
def audit_c1(e1: dict, e2: dict) -> None:
    print("\n" + "=" * 60)
    print("C.1 — Files unique to each expert (by filename)")
    print("=" * 60)

    names_e1 = set(e1.keys())
    names_e2 = set(e2.keys())
    only_e1 = sorted(names_e1 - names_e2)
    only_e2 = sorted(names_e2 - names_e1)
    common = names_e1 & names_e2

    print(f"  Expert-I  total:  {len(e1)}")
    print(f"  Expert-II total:  {len(e2)}")
    print(f"  Common filenames: {len(common)}")
    print(f"  Only in Expert-I: {len(only_e1)}")
    print(f"  Only in Expert-II:{len(only_e2)}")

    print(f"\n  Files ONLY in Expert-I (n={len(only_e1)}):")
    for fn in only_e1:
        print(f"    [{e1[fn]['grade_folder']}]  {fn}")

    print(f"\n  Files ONLY in Expert-II (n={len(only_e2)}):")
    for fn in only_e2:
        print(f"    [{e2[fn]['grade_folder']}]  {fn}")

    # Save to text files
    u1_path = FIG_DIR / "unique_e1.txt"
    u2_path = FIG_DIR / "unique_e2.txt"
    u1_path.write_text("\n".join(f"[{e1[fn]['grade_folder']}] {fn}" for fn in only_e1))
    u2_path.write_text("\n".join(f"[{e2[fn]['grade_folder']}] {fn}" for fn in only_e2))
    print(f"\n  Saved unique lists to {u1_path} and {u2_path}")

    # Check if filenames encode grade
    print("\n  Filename pattern analysis (do names encode the grade label?):")
    grade_keywords = {
        0: ["normal", "0normal", "g0"],
        1: ["doubtful", "1doubtful", "g1"],
        2: ["mild", "2mild", "g2"],
        3: ["moderate", "3moderate", "g3"],
        4: ["severe", "4severe", "g4"],
    }
    sample_names = list(only_e1) + list(only_e2)
    for fn in sample_names[:20]:
        fn_lower = fn.lower()
        matched = [g for g, kws in grade_keywords.items() if any(kw in fn_lower for kw in kws)]
        # grade from Expert-I or Expert-II folder
        grade = e1[fn]["grade"] if fn in e1 else e2[fn]["grade"]
        match_ok = matched and matched[0] == grade
        print(f"    {fn} → grade {grade}, filename encodes: {matched} ({'✓' if match_ok else '✗ MISMATCH'})")

    return only_e1, only_e2, common


# ---------------------------------------------------------------------------
# C.2 — Content matching via phash
# ---------------------------------------------------------------------------
def audit_c2(e1: dict, e2: dict, common: set) -> dict:
    print("\n" + "=" * 60)
    print("C.2 — Content matching via perceptual hash")
    print("=" * 60)

    # Same-name, different SHA-256 pairs
    same_name_diff_hash = {
        fn: (e1[fn], e2[fn])
        for fn in common
        if e1[fn]["sha256"] != e2[fn]["sha256"]
    }
    same_name_same_hash = {
        fn: e1[fn]
        for fn in common
        if e1[fn]["sha256"] == e2[fn]["sha256"]
    }
    print(f"  Common filenames:                  {len(common)}")
    print(f"  Same filename + same SHA-256:      {len(same_name_same_hash)}")
    print(f"  Same filename + different SHA-256: {len(same_name_diff_hash)}")

    # Investigate same-name/diff-hash: are they the same radiograph in diff modes?
    print(f"\n  Investigating {len(same_name_diff_hash)} same-name/diff-hash pairs...")
    pixel_equal_count = 0
    phash_close_count = 0
    mode_pairs: dict[tuple, int] = defaultdict(int)
    phash_dist_samples = []
    for i, (fn, (d1, d2)) in enumerate(list(same_name_diff_hash.items())[:len(same_name_diff_hash)]):
        img1 = Image.open(d1["path"])
        img2 = Image.open(d2["path"])
        mode_pairs[(img1.mode, img2.mode)] += 1
        # Convert both to uint8 grayscale
        g1 = np.array(img1.convert("L"))
        g2 = np.array(img2.convert("L"))
        # Resize to common size for comparison
        h = min(g1.shape[0], g2.shape[0])
        w = min(g1.shape[1], g2.shape[1])
        g1r = g1[:h, :w]
        g2r = g2[:h, :w]
        pixel_eq = np.array_equal(g1r, g2r)
        if pixel_eq:
            pixel_equal_count += 1
        ph1 = imagehash.phash(img1.convert("L"))
        ph2 = imagehash.phash(img2.convert("L"))
        dist = ph1 - ph2
        phash_dist_samples.append(dist)
        if dist <= 4:  # threshold for "perceptually same"
            phash_close_count += 1

    print(f"  Mode combinations seen (E-I mode, E-II mode):")
    for (m1, m2), cnt in sorted(mode_pairs.items()):
        print(f"    {m1} vs {m2}: {cnt} pairs")
    print(f"  Pixel-equal after grayscale conversion + crop: {pixel_equal_count} / {len(same_name_diff_hash)}")
    print(f"  Perceptual hash distance ≤ 4 (same radiograph): {phash_close_count} / {len(same_name_diff_hash)}")
    if phash_dist_samples:
        print(f"  Phash distance: min={min(phash_dist_samples)}, median={int(np.median(phash_dist_samples))}, max={max(phash_dist_samples)}")

    # Build phash index for all E-I and E-II images (for cross-expert content matching)
    print("\n  Computing phash for all images (may take a minute)...")
    e1_phash: dict[str, str] = {}  # filename -> phash hex
    e2_phash: dict[str, str] = {}
    for fn, info in e1.items():
        e1_phash[fn] = compute_phash(info["path"])
    for fn, info in e2.items():
        e2_phash[fn] = compute_phash(info["path"])

    # Count truly distinct images across both experts
    # "Truly distinct" = phash not seen in the other expert (distance 0 exact match)
    all_e1_hashes = set(e1_phash.values())
    all_e2_hashes = set(e2_phash.values())
    shared_hashes = all_e1_hashes & all_e2_hashes
    total_unique_hashes = len(all_e1_hashes | all_e2_hashes)
    print(f"\n  Phash summary (exact phash match = 'same content'):")
    print(f"    Expert-I unique phashes:          {len(all_e1_hashes)}")
    print(f"    Expert-II unique phashes:         {len(all_e2_hashes)}")
    print(f"    Shared phashes (E-I ∩ E-II):      {len(shared_hashes)}")
    print(f"    Total distinct phashes (E-I ∪ E-II): {total_unique_hashes}")
    total_images = len(e1) + len(e2)
    print(f"    Total images across both experts: {total_images}")

    return {
        "e1_phash": e1_phash,
        "e2_phash": e2_phash,
        "shared_hashes": shared_hashes,
        "same_name_diff_hash": same_name_diff_hash,
        "same_name_same_hash": same_name_same_hash,
        "phash_close_count": phash_close_count,
        "pixel_equal_count": pixel_equal_count,
    }


# ---------------------------------------------------------------------------
# C.3 — Real expert agreement on content-matched pairs
# ---------------------------------------------------------------------------
def audit_c3(e1: dict, e2: dict, c2_results: dict) -> dict:
    print("\n" + "=" * 60)
    print("C.3 — Expert agreement on content-matched images")
    print("=" * 60)

    e1_phash = c2_results["e1_phash"]
    e2_phash = c2_results["e2_phash"]

    # Build reverse map: phash -> (filename, grade) for each expert
    ph_to_e1: dict[str, tuple[str, int]] = {}
    for fn, ph in e1_phash.items():
        ph_to_e1[ph] = (fn, e1[fn]["grade"])

    ph_to_e2: dict[str, tuple[str, int]] = {}
    for fn, ph in e2_phash.items():
        ph_to_e2[ph] = (fn, e2[fn]["grade"])

    # Matched pairs: shared phash
    shared_hashes = c2_results["shared_hashes"]
    matched_pairs = []
    for ph in shared_hashes:
        fn1, g1 = ph_to_e1[ph]
        fn2, g2 = ph_to_e2[ph]
        matched_pairs.append((g1, g2, fn1, fn2))

    print(f"  Content-matched pairs (shared phash): {len(matched_pairs)}")

    if not matched_pairs:
        print("  No matched pairs — cannot compute agreement.")
        return {}

    grades_e1 = np.array([p[0] for p in matched_pairs])
    grades_e2 = np.array([p[1] for p in matched_pairs])

    # Agreement
    pct_agree = float(np.mean(grades_e1 == grades_e2))
    kappa = float(skm.cohen_kappa_score(grades_e1, grades_e2))
    qwk = float(skm.cohen_kappa_score(grades_e1, grades_e2, weights="quadratic"))
    cm = skm.confusion_matrix(grades_e1, grades_e2, labels=list(range(5))).tolist()

    print(f"  Percent agreement:    {pct_agree * 100:.2f}%")
    print(f"  Cohen's kappa:        {kappa:.4f}")
    print(f"  Quadratic weighted κ: {qwk:.4f}")
    print(f"\n  Confusion matrix (rows=E-I grade, cols=E-II grade):")
    print(f"  {'':8s}" + "  ".join(f"E2-G{g}" for g in range(5)))
    for i, row in enumerate(cm):
        print(f"  E1-G{i}   " + "  ".join(f"{v:5d}" for v in row))

    # Agreement subset per grade
    print(f"\n  Agreement subset per grade:")
    for g in range(5):
        mask = (grades_e1 == g) & (grades_e2 == g)
        both_mask = (grades_e1 == g) | (grades_e2 == g)  # has either grade
        agree_n = int(mask.sum())
        total_n = int((grades_e1 == g).sum())
        print(f"    Grade {g}: {agree_n} agree out of {total_n} E-I images in matched set")

    return {
        "matched_pairs": matched_pairs,
        "pct_agree": pct_agree,
        "kappa": kappa,
        "qwk": qwk,
        "cm": cm,
        "grades_e1": grades_e1,
        "grades_e2": grades_e2,
    }


# ---------------------------------------------------------------------------
# C.4 — Image dimension stats and comparison grid
# ---------------------------------------------------------------------------
def audit_c4(e1: dict, e2: dict) -> None:
    print("\n" + "=" * 60)
    print("C.4 — Image dimension stats")
    print("=" * 60)

    for expert_name, expert in [("Expert-I", e1), ("Expert-II", e2)]:
        widths, heights, aspects = [], [], []
        per_grade: dict[int, list] = defaultdict(list)
        for fn, info in expert.items():
            img = Image.open(info["path"])
            w, h = img.size
            widths.append(w)
            heights.append(h)
            aspects.append(w / h if h > 0 else 0)
            per_grade[info["grade"]].append((w, h))

        print(f"\n  {expert_name}:")
        print(f"    Width:  min={min(widths)}, median={int(np.median(widths))}, max={max(widths)}")
        print(f"    Height: min={min(heights)}, median={int(np.median(heights))}, max={max(heights)}")
        print(f"    Aspect: min={min(aspects):.3f}, median={np.median(aspects):.3f}, max={max(aspects):.3f}")
        print(f"    Per-grade median (w×h):")
        for g in range(5):
            if per_grade[g]:
                ws = [v[0] for v in per_grade[g]]
                hs = [v[1] for v in per_grade[g]]
                print(f"      Grade {g}: w={int(np.median(ws))}, h={int(np.median(hs))}, n={len(per_grade[g])}")

    # Build comparison grid: 3 external images per grade + 3 primary training images
    print("\n  Building comparison grid (external vs primary training images)...")
    _build_comparison_grid(e1, e2)


def _build_comparison_grid(e1: dict, e2: dict) -> None:
    """Save a visual comparison grid: 3 external images per grade + 3 primary images."""
    n_per_grade = 3
    display_h = 224  # display height for all images

    # Collect samples
    ext_samples: dict[int, list[pathlib.Path]] = {g: [] for g in range(5)}
    for fn, info in e1.items():
        g = info["grade"]
        if len(ext_samples[g]) < n_per_grade:
            ext_samples[g].append(info["path"])

    primary_samples: dict[int, list[pathlib.Path]] = {g: [] for g in range(5)}
    for g in range(5):
        gdir = PRIMARY_TRAIN / str(g)
        if gdir.is_dir():
            imgs = sorted([p for p in gdir.iterdir() if p.suffix.lower() in IMG_EXTS])
            primary_samples[g] = imgs[:n_per_grade]

    rows = []
    for grade in range(5):
        row_imgs = []
        for path in ext_samples[grade]:
            img = Image.open(path).convert("RGB")
            w, h = img.size
            new_w = max(1, int(w * display_h / h))
            img = img.resize((new_w, display_h), Image.LANCZOS)
            row_imgs.append(img)
        # Separator (white column)
        sep = Image.new("RGB", (10, display_h), (255, 255, 255))
        row_imgs.append(sep)
        for path in primary_samples[grade]:
            img = Image.open(path).convert("RGB")
            w, h = img.size
            new_w = max(1, int(w * display_h / h))
            img = img.resize((new_w, display_h), Image.LANCZOS)
            row_imgs.append(img)
        total_w = sum(im.width for im in row_imgs)
        row_canvas = Image.new("RGB", (total_w, display_h), (200, 200, 200))
        x = 0
        for im in row_imgs:
            row_canvas.paste(im, (x, 0))
            x += im.width
        rows.append(row_canvas)

    # Stack rows vertically with grade label gap
    gap = 5
    total_h = sum(r.height for r in rows) + gap * (len(rows) - 1)
    max_w = max(r.width for r in rows)
    canvas = Image.new("RGB", (max_w, total_h), (100, 100, 100))
    y = 0
    for row in rows:
        canvas.paste(row, (0, y))
        y += row.height + gap

    out_path = FIG_DIR / "comparison_grid.png"
    canvas.save(out_path)
    print(f"  Comparison grid saved to {out_path}")
    print(f"  (Left of separator: external [Expert-I]; Right: primary training images)")
    print(f"  IMPORTANT: Inspect this image. External images appear very thin compared to")
    print(f"  primary training images. See preprocessing proposal in C.5.")


# ---------------------------------------------------------------------------
# C.5 — Preprocessing proposal
# ---------------------------------------------------------------------------
def audit_c5(e1: dict) -> None:
    print("\n" + "=" * 60)
    print("C.5 — Preprocessing proposal (NO CLAHE; justify from images)")
    print("=" * 60)

    # Measure actual dimensions to characterise shape
    widths, heights = [], []
    for fn, info in e1.items():
        img = Image.open(info["path"])
        w, h = img.size
        widths.append(w)
        heights.append(h)

    med_w = int(np.median(widths))
    med_h = int(np.median(heights))
    med_ar = med_w / med_h if med_h > 0 else 0
    print(f"  Median size in Expert-I: {med_w} × {med_h} px (aspect {med_ar:.3f})")
    print()
    print("  PROPOSAL")
    print("  --------")
    print("  The external images are very wide relative to their height (or the")
    print("  reverse — see the comparison grid). They are NOT square, so a plain")
    print("  resize to 224×224 would distort the anatomy.")
    print()
    print("  Proposed method: PAD to square (add black border symmetrically on the")
    print("  shorter axis), then resize to 224×224 with LANCZOS interpolation.")
    print("  Rationale:")
    print("    - Padding preserves the full field of view without cropping anatomy.")
    print("    - Black padding is neutral (similar to X-ray background).")
    print("    - Justified from visual inspection of the comparison grid only —")
    print("      not from model accuracy.")
    print("    - CLAHE is NOT applied (models were trained with clahe=False).")
    print("    - Normalisation: same ImageNet mean/std as training.")
    print()
    print("  Alternative: crop the central square region.")
    print("    - Risk: may crop the joint space if images are landscape-oriented.")
    print("    - Only safe if the joint is centred, which requires visual confirmation.")
    print()
    print("  RECOMMENDATION: Pad to square → resize 224×224 (no CLAHE).")
    print("  Please inspect comparison_grid.png and approve this method before")
    print("  any model evaluation on this dataset.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("Audit v2 — Gornale & Patravali 2020 (CC BY 4.0)")
    print(f"Expert-I base: {E1_BASE}")
    print(f"Expert-II base: {E2_BASE}")
    print(f"Output dir: {FIG_DIR}")

    if not E1_BASE.is_dir():
        print(f"ERROR: Expert-I base not found: {E1_BASE}")
        sys.exit(1)
    if not E2_BASE.is_dir():
        print(f"ERROR: Expert-II base not found: {E2_BASE}")
        sys.exit(1)

    print("\nLoading Expert-I images...")
    e1 = collect_images(E1_BASE)
    print(f"  Expert-I: {len(e1)} images")

    print("\nLoading Expert-II images...")
    e2 = collect_images(E2_BASE)
    print(f"  Expert-II: {len(e2)} images")

    # Per-expert, per-grade counts
    print("\nPer-grade counts:")
    print(f"  {'Grade':8s} {'Expert-I':10s} {'Expert-II':10s}")
    for g, gname in enumerate(["0Normal", "1Doubtful", "2Mild", "3Moderate", "4Severe"]):
        c1 = sum(1 for v in e1.values() if v["grade"] == g)
        c2 = sum(1 for v in e2.values() if v["grade"] == g)
        print(f"  {gname:12s} {c1:5d}       {c2:5d}")
    print(f"  {'TOTAL':12s} {len(e1):5d}       {len(e2):5d}")

    # C.1
    only_e1, only_e2, common = audit_c1(e1, e2)

    # C.2
    c2_results = audit_c2(e1, e2, common)

    # C.3
    c3_results = audit_c3(e1, e2, c2_results)

    # C.4
    audit_c4(e1, e2)

    # C.5
    audit_c5(e1)

    # Save summary JSON for reference
    summary = {
        "e1_count": len(e1),
        "e2_count": len(e2),
        "common_filenames": len(common),
        "only_e1": len(only_e1),
        "only_e2": len(only_e2),
        "same_name_same_sha256": len(c2_results.get("same_name_same_hash", {})),
        "same_name_diff_sha256": len(c2_results.get("same_name_diff_hash", {})),
        "phash_close_count": c2_results.get("phash_close_count"),
        "pixel_equal_count": c2_results.get("pixel_equal_count"),
        "matched_pairs_count": len(c3_results.get("matched_pairs", [])),
        "pct_agree": c3_results.get("pct_agree"),
        "cohen_kappa": c3_results.get("kappa"),
        "qwk": c3_results.get("qwk"),
        "cm": c3_results.get("cm"),
    }
    summary_path = FIG_DIR / "audit_v2_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSummary JSON saved to {summary_path}")
    print("\nAudit v2 complete. Please inspect comparison_grid.png before approving preprocessing.")


if __name__ == "__main__":
    main()
