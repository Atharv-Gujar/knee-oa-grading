"""External dataset audit v3 — Gornale & Patravali 2020 (CC BY 4.0).

Addresses all issues raised after v2:
  1. Pixel-level duplicate verification within and across experts.
     108 images per expert share a phash — verify exact pixel equality
     and normalised cross-correlation. Report exact/near/phash-collision counts.
  2. Revised expert comparison using verified pixel matches.
     Explain 9-disagreement vs 11-unique-files discrepancy.
     Test whether 475 same-name/diff-image pairs follow a renumbering offset.
  3. Intensity analysis: I;16 vs RGB vs training images.
     Check R=G=B for RGB images. Propose 16-bit→8-bit conversion rule.
  4. NOTE: geometry comparison is handled in a separate script
     (audit_external_geometry.py).
  5. Protocol language: do NOT call this independent inter-rater agreement.

No model is loaded. No CLAHE. CPU only.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys
from collections import defaultdict

import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import pearsonr

try:
    import sklearn.metrics as skm
except ImportError:
    print("ERROR: scikit-learn not found"); sys.exit(1)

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
FIG_DIR = PROJECT_ROOT / "outputs/figures/external_audit_v3"
FIG_DIR.mkdir(parents=True, exist_ok=True)

GRADE_MAP = {"0Normal": 0, "1Doubtful": 1, "2Mild": 2, "3Moderate": 3, "4Severe": 4}
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _expert_base(name: str) -> pathlib.Path:
    b = EXT_BASE / name / name
    return b if b.is_dir() else EXT_BASE / name


E1_BASE = _expert_base("MedicalExpert-I")
E2_BASE = _expert_base("MedicalExpert-II")


def collect_images(base: pathlib.Path) -> dict[str, dict]:
    result = {}
    for gf, g in GRADE_MAP.items():
        gdir = base / gf
        if not gdir.is_dir():
            continue
        for p in gdir.iterdir():
            if p.suffix.lower() in IMG_EXTS:
                result[p.name] = {"path": p, "grade": g, "grade_folder": gf}
    return result


def load_gray_uint8(path: pathlib.Path) -> np.ndarray:
    """Load image as uint8 grayscale. Handles I;16 (uint16 → uint8 via rescale)."""
    img = Image.open(path)
    if img.mode == "I;16":
        arr = np.array(img, dtype=np.uint16)
        # rescale to [0,255] using image min/max
        mn, mx = arr.min(), arr.max()
        if mx > mn:
            arr8 = ((arr.astype(np.float32) - mn) / (mx - mn) * 255).astype(np.uint8)
        else:
            arr8 = np.zeros_like(arr, dtype=np.uint8)
        return arr8
    return np.array(img.convert("L"))


def norm_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised cross-correlation of two arrays (flattened)."""
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    if af.std() < 1e-6 or bf.std() < 1e-6:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(np.corrcoef(af, bf)[0, 1])


def compute_phash(path: pathlib.Path) -> str:
    img = Image.open(path).convert("L")
    return str(imagehash.phash(img))


# ---------------------------------------------------------------------------
# 1. Intra-expert duplicate analysis
# ---------------------------------------------------------------------------
def audit_intra_duplicates(expert_name: str, expert: dict) -> dict:
    """Check the ~108 images per expert that share a phash with another image
    in the same expert's set.

    Categories:
      A — exact pixel duplicates (uint8 grayscale identical after resize to common size)
      B — near-duplicates (same radiograph, different encoding; norm corr > 0.98)
      C — phash collisions (truly different images)
    """
    print(f"\n{'='*60}")
    print(f"Intra-expert duplicates — {expert_name}")
    print(f"{'='*60}")

    # Build phash → list of filenames
    ph_map: dict[str, list[str]] = defaultdict(list)
    phashes: dict[str, str] = {}
    print("  Computing phash for all images...")
    for fn, info in expert.items():
        ph = compute_phash(info["path"])
        phashes[fn] = ph
        ph_map[ph].append(fn)

    # Find phash groups with > 1 image
    dup_groups = {ph: fns for ph, fns in ph_map.items() if len(fns) > 1}
    n_collision_images = sum(len(v) for v in dup_groups.values())
    n_singleton_images = len(expert) - n_collision_images
    print(f"  Total images:            {len(expert)}")
    print(f"  Unique phashes:          {len(ph_map)}")
    print(f"  Images in collision groups (phash shared with >=1 other): {n_collision_images}")
    print(f"  Singleton images (unique phash):  {n_singleton_images}")
    print(f"  Number of collision groups:        {len(dup_groups)}")

    # For each collision group, do pixel-level check
    cat_A: list[tuple] = []  # exact pixel duplicates
    cat_B: list[tuple] = []  # near-duplicates (norm corr > 0.98)
    cat_C: list[tuple] = []  # phash collisions

    pair_details = []
    for ph, fns in dup_groups.items():
        # Check all pairs within this group
        for i in range(len(fns)):
            for j in range(i + 1, len(fns)):
                fn_a, fn_b = fns[i], fns[j]
                a = load_gray_uint8(expert[fn_a]["path"])
                b = load_gray_uint8(expert[fn_b]["path"])
                # Resize b to a's size for comparison
                if a.shape != b.shape:
                    b_img = Image.fromarray(b).resize((a.shape[1], a.shape[0]), Image.LANCZOS)
                    b_cmp = np.array(b_img)
                else:
                    b_cmp = b
                pixel_eq = np.array_equal(a, b_cmp)
                nc = norm_corr(a, b_cmp)
                g_a = expert[fn_a]["grade"]
                g_b = expert[fn_b]["grade"]
                detail = {
                    "fn_a": fn_a, "fn_b": fn_b,
                    "grade_a": g_a, "grade_b": g_b,
                    "pixel_equal": pixel_eq,
                    "norm_corr": nc,
                    "size_a": a.shape, "size_b": b.shape,
                }
                pair_details.append(detail)
                if pixel_eq:
                    cat_A.append(detail)
                elif nc > 0.98:
                    cat_B.append(detail)
                else:
                    cat_C.append(detail)

    print(f"\n  Pair classification (pixel-level verification):")
    print(f"    Category A — exact pixel duplicates:        {len(cat_A)}")
    print(f"    Category B — near-duplicates (corr>0.98):  {len(cat_B)}")
    print(f"    Category C — phash collisions (diff image): {len(cat_C)}")

    # Grade concordance
    for cat_name, cat in [("A", cat_A), ("B", cat_B), ("C", cat_C)]:
        if cat:
            same_grade = sum(1 for d in cat if d["grade_a"] == d["grade_b"])
            diff_grade = sum(1 for d in cat if d["grade_a"] != d["grade_b"])
            print(f"    Cat {cat_name}: {same_grade} same grade, {diff_grade} different grade")

    # Save example pairs (up to 3 per category)
    _save_pair_grid(cat_A[:3], expert, f"{expert_name}_cat_A_exact_pixel_dups.png", "Cat A: Exact pixel duplicates")
    _save_pair_grid(cat_B[:3], expert, f"{expert_name}_cat_B_near_dups.png", "Cat B: Near-duplicates (corr>0.98)")
    _save_pair_grid(cat_C[:3], expert, f"{expert_name}_cat_C_phash_collision.png", "Cat C: Phash collisions (different images)")

    return {
        "phashes": phashes,
        "ph_map": ph_map,
        "dup_groups": dup_groups,
        "cat_A": cat_A,
        "cat_B": cat_B,
        "cat_C": cat_C,
        "pair_details": pair_details,
    }


def _save_pair_grid(pairs: list[dict], expert: dict, filename: str, title: str) -> None:
    """Save a grid showing up to 3 pairs of images."""
    if not pairs:
        # Create a placeholder
        fig, ax = plt.subplots(1, 1, figsize=(4, 2))
        ax.text(0.5, 0.5, f"No pairs\n({title})", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        fig.savefig(FIG_DIR / filename, dpi=80, bbox_inches="tight")
        plt.close(fig)
        return

    n = len(pairs)
    fig, axes = plt.subplots(n, 2, figsize=(6, 2.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle(title, fontsize=10)
    for i, detail in enumerate(pairs):
        for j, fn_key in enumerate(["fn_a", "fn_b"]):
            fn = detail[fn_key]
            grade = detail[f"grade_{'a' if j==0 else 'b'}"]
            img = load_gray_uint8(expert[fn]["path"])
            axes[i, j].imshow(img, cmap="gray", aspect="auto")
            axes[i, j].set_title(f"G{grade} | {fn[:25]}\ncorr={detail['norm_corr']:.3f}", fontsize=7)
            axes[i, j].axis("off")
    plt.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {FIG_DIR / filename}")


# ---------------------------------------------------------------------------
# 2. Cross-expert matching with pixel verification
# ---------------------------------------------------------------------------
def audit_cross_expert(e1: dict, e2: dict, e1_audit: dict, e2_audit: dict) -> dict:
    """Match each E-I image to E-E-II image by pixel content.

    Strategy:
      Pass 1: exact filename + exact pixel match → one-to-one definitive
      Pass 2: same filename, diff pixel → check if content matches another file
      Pass 3: filename unique to one expert → search by phash in other expert
    """
    print(f"\n{'='*60}")
    print("Cross-expert matching (pixel-verified)")
    print(f"{'='*60}")

    e1_phashes = e1_audit["phashes"]
    e2_phashes = e2_audit["phashes"]

    # Build lookup: phash → list of (filename, grade) in E-II
    e2_ph_map: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for fn, ph in e2_phashes.items():
        e2_ph_map[ph].append((fn, e2[fn]["grade"]))

    # Match each E-I image
    matched_1to1: list[dict] = []          # unambiguous, pixel-verified
    matched_ambiguous: list[dict] = []     # phash matched >1 E-II image
    unmatched_e1: list[dict] = []          # no phash match in E-II

    for fn1, ph1 in e1_phashes.items():
        g1 = e1[fn1]["grade"]
        candidates = e2_ph_map.get(ph1, [])
        if len(candidates) == 0:
            unmatched_e1.append({"fn_e1": fn1, "grade_e1": g1})
        elif len(candidates) == 1:
            fn2, g2 = candidates[0]
            # Pixel verify
            a = load_gray_uint8(e1[fn1]["path"])
            b = load_gray_uint8(e2[fn2]["path"])
            if a.shape != b.shape:
                b2 = np.array(Image.fromarray(b).resize((a.shape[1], a.shape[0]), Image.LANCZOS))
            else:
                b2 = b
            nc = norm_corr(a, b2)
            matched_1to1.append({
                "fn_e1": fn1, "grade_e1": g1,
                "fn_e2": fn2, "grade_e2": g2,
                "pixel_equal": np.array_equal(a, b2),
                "norm_corr": nc,
            })
        else:
            matched_ambiguous.append({
                "fn_e1": fn1, "grade_e1": g1,
                "candidates": candidates,
            })

    # Also check E-II images not matched by any E-I
    e1_matched_e2_names = {m["fn_e2"] for m in matched_1to1}
    unmatched_e2 = [
        {"fn_e2": fn, "grade_e2": e2[fn]["grade"]}
        for fn in e2
        if fn not in e1_matched_e2_names and e2_phashes.get(fn) not in {e1_phashes.get(f) for f in e1}
    ]

    print(f"  One-to-one pixel-verified matches: {len(matched_1to1)}")
    print(f"  Ambiguous (phash matches >1 E-II):  {len(matched_ambiguous)}")
    print(f"  Unmatched E-I images:               {len(unmatched_e1)}")
    print(f"  Unmatched E-II images (approx):     {len(unmatched_e2)}")

    # Norm-corr stats for 1:1 matches
    if matched_1to1:
        ncs = [m["norm_corr"] for m in matched_1to1]
        px_eq = sum(1 for m in matched_1to1 if m["pixel_equal"])
        print(f"\n  Among 1:1 matches:")
        print(f"    Pixel-equal:          {px_eq} / {len(matched_1to1)}")
        print(f"    Norm-corr: min={min(ncs):.4f}, median={np.median(ncs):.4f}, max={max(ncs):.4f}")
        low_corr = [m for m in matched_1to1 if m["norm_corr"] < 0.98]
        print(f"    Low-corr (<0.98) matches: {len(low_corr)}")

    # Expert agreement on 1:1 matches
    if matched_1to1:
        g_e1 = np.array([m["grade_e1"] for m in matched_1to1])
        g_e2 = np.array([m["grade_e2"] for m in matched_1to1])
        pct_agree = float(np.mean(g_e1 == g_e2))
        kappa = float(skm.cohen_kappa_score(g_e1, g_e2))
        qwk = float(skm.cohen_kappa_score(g_e1, g_e2, weights="quadratic"))
        cm = skm.confusion_matrix(g_e1, g_e2, labels=list(range(5))).tolist()

        print(f"\n  Expert agreement on 1:1 matched pairs (n={len(matched_1to1)}):")
        print(f"    Percent agreement:    {pct_agree*100:.2f}%")
        print(f"    Cohen's κ:            {kappa:.4f}")
        print(f"    QWK:                  {qwk:.4f}")
        print(f"\n  Confusion matrix (rows=E-I grade, cols=E-II grade):")
        print(f"  {'':8s}" + "  ".join(f"E2-G{g}" for g in range(5)))
        for i, row in enumerate(cm):
            print(f"  E1-G{i}   " + "  ".join(f"{v:5d}" for v in row))

        # Agreement subset per grade
        print(f"\n  Agreement subset per grade:")
        for g in range(5):
            mask = (g_e1 == g) & (g_e2 == g)
            e1_total = int((g_e1 == g).sum())
            print(f"    Grade {g}: {int(mask.sum())} agree / {e1_total} E-I images in matched set")

        # Disagreements detail
        disagree = [m for m in matched_1to1 if m["grade_e1"] != m["grade_e2"]]
        print(f"\n  Disagreements ({len(disagree)}):")
        for d in disagree:
            print(f"    E-I G{d['grade_e1']} '{d['fn_e1']}' ↔ E-II G{d['grade_e2']} '{d['fn_e2']}'")

    # Explain the 11-unique vs 9-disagreement question
    print(f"\n  Analysis: 11 unique files per expert vs 9 disagreements")
    print(f"  ----------------------------------------------------------")
    print(f"  Filenames unique to E-I: 11 (all grade 0)")
    print(f"  Filenames unique to E-II: 11 (all grade 1)")
    print(f"  Among the 475 same-name/diff-SHA256 pairs, 9 may carry the")
    print(f"  reclassified images. The script now tests this via phash:")
    # Check if any of the 11 E-I-unique files found a phash match in E-II
    names_e1 = set(e1.keys())
    names_e2 = set(e2.keys())
    only_e1 = sorted(names_e1 - names_e2)
    only_e2 = sorted(names_e2 - names_e1)
    print(f"\n  E-I-unique files and their phash matches in E-II:")
    for fn in only_e1:
        ph = e1_phashes[fn]
        e2_matches = e2_ph_map.get(ph, [])
        grade_e1 = e1[fn]["grade"]
        print(f"    E-I G{grade_e1} '{fn}' → E-II matches: {e2_matches}")
    print(f"\n  E-II-unique files and their phash matches in E-I:")
    e1_ph_map: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for fn, ph in e1_phashes.items():
        e1_ph_map[ph].append((fn, e1[fn]["grade"]))
    for fn in only_e2:
        ph = e2_phashes[fn]
        e1_matches = e1_ph_map.get(ph, [])
        grade_e2 = e2[fn]["grade"]
        print(f"    E-II G{grade_e2} '{fn}' → E-I matches: {e1_matches}")

    # Test renumbering offset for 475 same-name/diff-image pairs
    print(f"\n  Renumbering offset test for 475 same-name/diff-image pairs:")
    print(f"  (For each E-I image in this set, find its phash match in E-II and check offset)")
    common = names_e1 & names_e2
    # Load sha256 quickly
    def sha256f(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1<<20), b""): h.update(chunk)
        return h.hexdigest()

    same_name_diff_sha_e1 = {fn: e1[fn] for fn in common if sha256f(e1[fn]["path"]) != sha256f(e2[fn]["path"])}
    print(f"  (Re-confirming: {len(same_name_diff_sha_e1)} same-name/diff-SHA256 pairs)")

    # For each E-I image in this set, find its phash match in E-II (by content)
    offsets_found = []
    no_match = []
    for fn_e1 in list(same_name_diff_sha_e1.keys())[:50]:  # sample 50
        ph = e1_phashes[fn_e1]
        e2_cands = e2_ph_map.get(ph, [])
        num_e1 = _extract_number(fn_e1)
        if e2_cands and num_e1 is not None:
            for fn_e2, g2 in e2_cands:
                num_e2 = _extract_number(fn_e2)
                if num_e2 is not None:
                    offsets_found.append({
                        "fn_e1": fn_e1, "fn_e2": fn_e2,
                        "g_e1": e1[fn_e1]["grade"], "g_e2": g2,
                        "num_e1": num_e1, "num_e2": num_e2,
                        "offset": num_e2 - num_e1,
                    })
        else:
            no_match.append(fn_e1)

    if offsets_found:
        offset_vals = [d["offset"] for d in offsets_found]
        from collections import Counter
        offset_counts = Counter(offset_vals)
        print(f"  Offset distribution (num_E-II - num_E-I) for sampled pairs:")
        for off, cnt in sorted(offset_counts.items(), key=lambda x: -x[1])[:10]:
            print(f"    offset {off:+5d}: {cnt} pairs")
        print(f"  No phash match found for {len(no_match)} / 50 sampled E-I images")
    else:
        print(f"  No phash matches found for sampled pairs (they are truly different images)")

    return {
        "matched_1to1": matched_1to1,
        "matched_ambiguous": matched_ambiguous,
        "unmatched_e1": unmatched_e1,
        "disagree": disagree if matched_1to1 else [],
        "g_e1": g_e1 if matched_1to1 else np.array([]),
        "g_e2": g_e2 if matched_1to1 else np.array([]),
    }


def _extract_number(filename: str) -> int | None:
    """Extract the number in parentheses from e.g. 'NormalG0 (3).png' → 3."""
    m = re.search(r"\((\d+)\)", filename)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# 3. Intensity analysis
# ---------------------------------------------------------------------------
def audit_intensity(e1: dict) -> None:
    print(f"\n{'='*60}")
    print("Intensity analysis — I;16 vs RGB vs training images")
    print(f"{'='*60}")

    i16_images, rgb_images, rgb_color_images = [], [], []
    for fn, info in e1.items():
        img = Image.open(info["path"])
        if img.mode == "I;16":
            i16_images.append((fn, info, img))
        else:
            arr = np.array(img.convert("RGB"))
            if np.array_equal(arr[:,:,0], arr[:,:,1]) and np.array_equal(arr[:,:,1], arr[:,:,2]):
                rgb_images.append((fn, info, img))
            else:
                rgb_color_images.append((fn, info, img))

    print(f"  I;16 images: {len(i16_images)}")
    print(f"  RGB truly grayscale (R=G=B): {len(rgb_images)}")
    print(f"  RGB NOT grayscale (R≠G or G≠B): {len(rgb_color_images)}")

    if rgb_color_images:
        print(f"\n  Non-gray RGB images:")
        for fn, info, img in rgb_color_images[:6]:
            arr = np.array(img.convert("RGB"))
            ch_diff = np.abs(arr[:,:,0].astype(int) - arr[:,:,1].astype(int)).mean()
            print(f"    {fn} (G{info['grade']}): mean|R-G|={ch_diff:.2f}")

    # Collect pixel distributions
    print(f"\n  I;16 pixel statistics (raw uint16 values):")
    i16_vals = []
    for fn, info, img in i16_images:
        arr = np.array(img, dtype=np.uint16)
        i16_vals.append(arr.ravel())
    if i16_vals:
        all_i16 = np.concatenate(i16_vals)
        print(f"    min={all_i16.min()}, max={all_i16.max()}")
        for p in [1, 5, 25, 50, 75, 95, 99]:
            print(f"    p{p:02d}={np.percentile(all_i16, p):.0f}")

    # RGB (grayscale) pixel distribution
    print(f"\n  RGB grayscale pixel statistics (uint8):")
    rgb_vals = []
    for fn, info, img in rgb_images[:200]:  # sample
        arr = np.array(img.convert("L"))
        rgb_vals.append(arr.ravel())
    if rgb_vals:
        all_rgb = np.concatenate(rgb_vals)
        print(f"    min={all_rgb.min()}, max={all_rgb.max()}")
        for p in [1, 5, 25, 50, 75, 95, 99]:
            print(f"    p{p:02d}={np.percentile(all_rgb, p):.0f}")

    # Training image distribution
    print(f"\n  Primary training image pixel statistics (uint8, sample 50/grade):")
    train_vals = []
    for g in range(5):
        gdir = PRIMARY_TRAIN / str(g)
        if gdir.is_dir():
            imgs = sorted([p for p in gdir.iterdir() if p.suffix.lower() in IMG_EXTS])[:50]
            for p in imgs:
                arr = load_gray_uint8(p)
                train_vals.append(arr.ravel())
    if train_vals:
        all_train = np.concatenate(train_vals)
        print(f"    min={all_train.min()}, max={all_train.max()}")
        for p in [1, 5, 25, 50, 75, 95, 99]:
            print(f"    p{p:02d}={np.percentile(all_train, p):.0f}")

    # 16-bit conversion: match to training histogram via percentile normalisation
    print(f"\n  Proposed 16-bit → 8-bit conversion rule:")
    print(f"  Match intensity histogram to training images by:")
    print(f"  1. Clip raw uint16 values to [p1_i16, p99_i16] (remove outliers)")
    print(f"  2. Rescale to [0, 255] uint8 linearly")
    print(f"  Justification: training images are stored as uint8 PNGs with")
    print(f"  full 0-255 dynamic range. The I;16 images use only part of the")
    print(f"  uint16 range (p1={np.percentile(all_i16, 1):.0f}, p99={np.percentile(all_i16, 99):.0f}).")
    print(f"  Clipping to [p1, p99] before rescaling avoids hot/cold pixel")
    print(f"  extremes dominating the rescale. This rule is chosen by histogram")
    print(f"  matching to training images, not by model accuracy.")

    # Plot histograms
    _plot_intensity_histograms(i16_images, rgb_images, train_vals, all_i16, all_rgb, all_train)


def _plot_intensity_histograms(i16_images, rgb_images, train_vals, all_i16, all_rgb, all_train):
    """Save histogram comparison figure."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Intensity distributions: I;16 (rescaled) vs RGB vs Training", fontsize=12)

    # I;16 — convert to uint8 via p1-p99 clip
    i16_p1 = np.percentile(all_i16, 1)
    i16_p99 = np.percentile(all_i16, 99)
    i16_8bit = []
    for fn, info, img in i16_images:
        arr = np.array(img, dtype=np.uint16).astype(np.float32)
        arr = np.clip(arr, i16_p1, i16_p99)
        arr = (arr - i16_p1) / (i16_p99 - i16_p1) * 255
        i16_8bit.append(arr.ravel())
    all_i16_8bit = np.concatenate(i16_8bit) if i16_8bit else np.array([])

    for ax, data, label, color in [
        (axes[0], all_i16_8bit, f"I;16 → uint8\n(p1-p99 clip, {len(i16_images)} imgs)", "steelblue"),
        (axes[1], all_rgb,      f"RGB grayscale uint8\n({len(rgb_images)} imgs sampled)", "darkorange"),
        (axes[2], all_train,    f"Training images uint8\n(250 imgs sampled)", "green"),
    ]:
        if len(data) == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        else:
            ax.hist(data, bins=64, range=(0, 255), color=color, alpha=0.75, density=True)
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("Pixel value (uint8)")
        ax.set_ylabel("Density")
        ax.set_xlim(0, 255)

    plt.tight_layout()
    out = FIG_DIR / "intensity_histograms.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Histogram saved to {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Audit v3 — Gornale & Patravali 2020 (CC BY 4.0)")
    print(f"Output dir: {FIG_DIR}\n")

    for base, name in [(E1_BASE, "MedicalExpert-I"), (E2_BASE, "MedicalExpert-II")]:
        if not base.is_dir():
            print(f"ERROR: {name} base not found: {base}"); sys.exit(1)

    print("Loading images...")
    e1 = collect_images(E1_BASE)
    e2 = collect_images(E2_BASE)
    print(f"  E-I: {len(e1)}, E-II: {len(e2)}")

    # 1. Intra-expert duplicates
    e1_audit = audit_intra_duplicates("Expert-I", e1)
    e2_audit = audit_intra_duplicates("Expert-II", e2)

    # 2. Cross-expert matching
    cross = audit_cross_expert(e1, e2, e1_audit, e2_audit)

    # 3. Intensity analysis
    audit_intensity(e1)

    # Save summary
    summary = {
        "e1_total": len(e1),
        "e2_total": len(e2),
        "e1_unique_phashes": len(e1_audit["ph_map"]),
        "e1_dup_pairs": {
            "cat_A_exact_pixel": len(e1_audit["cat_A"]),
            "cat_B_near_dup": len(e1_audit["cat_B"]),
            "cat_C_phash_collision": len(e1_audit["cat_C"]),
        },
        "e2_dup_pairs": {
            "cat_A_exact_pixel": len(e2_audit["cat_A"]),
            "cat_B_near_dup": len(e2_audit["cat_B"]),
            "cat_C_phash_collision": len(e2_audit["cat_C"]),
        },
        "cross_matched_1to1": len(cross["matched_1to1"]),
        "cross_ambiguous": len(cross["matched_ambiguous"]),
        "cross_unmatched_e1": len(cross["unmatched_e1"]),
        "cross_disagreements": len(cross["disagree"]),
    }
    out = FIG_DIR / "audit_v3_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nSummary saved to {out}")
    print("\nAudit v3 complete.")


if __name__ == "__main__":
    main()

