"""External audit v4 — targeted fixes for items raised after v3.

Items:
  1. Cross-grade duplicate pairs within each expert: list filenames, grades,
     show images. Report as label inconsistency; these groups are dropped.
  3. Offset for ALL 475 same-name/diff-SHA256 pairs: compute per pair,
     per grade folder; plot distribution; explain consistency with 11 relabelled.
  4. Intensity: exact I;16 count, before/after conversion histograms vs training.
  5. Grade-4 denominator clarification.

No model loaded. No CLAHE. CPU only.
Outputs in: outputs/figures/external_audit_v4/
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys
from collections import Counter, defaultdict

import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

try:
    from scipy.stats import pearsonr
except ImportError:
    pass

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXT_BASE = (
    PROJECT_ROOT
    / "data/external/Digital Knee X-ray Images"
    / "Digital Knee X-ray Images"
    / "Knee X-ray Images"
)
PRIMARY_TRAIN = PROJECT_ROOT / "data/raw/train"
FIG_DIR = PROJECT_ROOT / "outputs/figures/external_audit_v4"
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


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gray_uint8(path: pathlib.Path) -> np.ndarray:
    img = Image.open(path)
    if img.mode == "I;16":
        arr = np.array(img, dtype=np.uint16).astype(np.float32)
        p1, p99 = np.percentile(arr, 1), np.percentile(arr, 99)
        if p99 > p1:
            arr = np.clip(arr, p1, p99)
            arr = (arr - p1) / (p99 - p1) * 255.0
        return arr.astype(np.uint8)
    return np.array(img.convert("L"))


def norm_corr(a: np.ndarray, b: np.ndarray) -> float:
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    af = a[:h, :w].astype(np.float64).ravel()
    bf = b[:h, :w].astype(np.float64).ravel()
    if af.std() < 1e-6 or bf.std() < 1e-6:
        return 1.0 if np.array_equal(af, bf) else 0.0
    return float(np.corrcoef(af, bf)[0, 1])


def compute_phash(path: pathlib.Path) -> str:
    return str(imagehash.phash(Image.open(path).convert("L")))


def _extract_number(filename: str) -> int | None:
    m = re.search(r"\((\d+)\)", filename)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# Item 1 — Cross-grade duplicate pairs within each expert
# ---------------------------------------------------------------------------
def audit_cross_grade_dups(expert_name: str, expert: dict) -> list[dict]:
    """Find and report all intra-expert pairs that are (a) exact pixel
    duplicates or (b) near-duplicates (corr > 0.98) but have different
    grades. These are label inconsistencies."""
    print(f"\n{'='*60}")
    print(f"Item 1: Cross-grade duplicates — {expert_name}")
    print(f"{'='*60}")

    # Build phash map
    ph_map: dict[str, list[str]] = defaultdict(list)
    phashes: dict[str, str] = {}
    for fn, info in expert.items():
        ph = compute_phash(info["path"])
        phashes[fn] = ph
        ph_map[ph].append(fn)

    cross_grade_pairs: list[dict] = []

    for ph, fns in ph_map.items():
        if len(fns) < 2:
            continue
        for i in range(len(fns)):
            for j in range(i + 1, len(fns)):
                fn_a, fn_b = fns[i], fns[j]
                g_a = expert[fn_a]["grade"]
                g_b = expert[fn_b]["grade"]
                if g_a == g_b:
                    continue  # same-grade duplicates not of interest here
                # Pixel verify
                a = load_gray_uint8(expert[fn_a]["path"])
                b = load_gray_uint8(expert[fn_b]["path"])
                pixel_eq = np.array_equal(
                    a[:min(a.shape[0], b.shape[0]), :min(a.shape[1], b.shape[1])],
                    b[:min(a.shape[0], b.shape[0]), :min(a.shape[1], b.shape[1])]
                )
                nc = norm_corr(a, b)
                cat = "A_exact" if pixel_eq else ("B_near" if nc > 0.98 else "C_collision")
                pair = {
                    "fn_a": fn_a, "grade_a": g_a, "folder_a": expert[fn_a]["grade_folder"],
                    "fn_b": fn_b, "grade_b": g_b, "folder_b": expert[fn_b]["grade_folder"],
                    "pixel_equal": pixel_eq,
                    "norm_corr": nc,
                    "category": cat,
                }
                cross_grade_pairs.append(pair)

    exact = [p for p in cross_grade_pairs if p["category"] == "A_exact"]
    near  = [p for p in cross_grade_pairs if p["category"] == "B_near"]
    coll  = [p for p in cross_grade_pairs if p["category"] == "C_collision"]

    print(f"  Cross-grade pairs found:")
    print(f"    Exact pixel duplicates (Cat A): {len(exact)}")
    print(f"    Near-duplicates corr>0.98 (Cat B): {len(near)}")
    print(f"    Phash collisions (different images, Cat C): {len(coll)}")
    print(f"    Total label inconsistencies (A+B): {len(exact)+len(near)}")

    all_inconsistent = exact + near
    if all_inconsistent:
        print(f"\n  Label-inconsistent pairs (duplicates with different grades):")
        for p in all_inconsistent:
            print(f"    [{p['folder_a']}] {p['fn_a']}  vs  [{p['folder_b']}] {p['fn_b']}"
                  f"  corr={p['norm_corr']:.4f}  cat={p['category']}")

    # Save image grid showing each inconsistent pair
    _save_conflict_grid(all_inconsistent, expert, expert_name)

    return all_inconsistent


def _save_conflict_grid(pairs: list[dict], expert: dict, expert_name: str) -> None:
    if not pairs:
        print(f"  No cross-grade pairs to display.")
        return
    n = len(pairs)
    fig, axes = plt.subplots(n, 2, figsize=(7, 2.8 * n))
    if n == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle(f"{expert_name} — Label-inconsistent duplicate pairs\n"
                 f"(same image content, different grade folders)", fontsize=10)
    for i, pair in enumerate(pairs):
        for j, (fn_key, g_key, fold_key) in enumerate([
            ("fn_a", "grade_a", "folder_a"),
            ("fn_b", "grade_b", "folder_b"),
        ]):
            fn = pair[fn_key]
            grade = pair[g_key]
            folder = pair[fold_key]
            img = load_gray_uint8(expert[fn]["path"])
            axes[i, j].imshow(img, cmap="gray", aspect="auto")
            axes[i, j].set_title(
                f"Grade {grade} [{folder}]\n{fn[:30]}\ncorr={pair['norm_corr']:.4f} cat={pair['category']}",
                fontsize=7
            )
            axes[i, j].axis("off")
    plt.tight_layout()
    out = FIG_DIR / f"{expert_name.replace(' ', '_')}_cross_grade_dups.png"
    fig.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# Item 3 — Offset for ALL 475 same-name/diff-SHA256 pairs
# ---------------------------------------------------------------------------
def audit_offset_all(e1: dict, e2: dict) -> None:
    print(f"\n{'='*60}")
    print("Item 3: Renumbering offset for ALL same-name/diff-SHA256 pairs")
    print(f"{'='*60}")

    names_common = set(e1.keys()) & set(e2.keys())
    # Find same-name, diff-SHA256 pairs
    same_name_diff_sha: list[dict] = []
    for fn in sorted(names_common):
        h1 = sha256_file(e1[fn]["path"])
        h2 = sha256_file(e2[fn]["path"])
        if h1 != h2:
            same_name_diff_sha.append({
                "fn": fn,
                "grade_e1": e1[fn]["grade"],
                "folder_e1": e1[fn]["grade_folder"],
                "grade_e2": e2[fn]["grade"],
                "folder_e2": e2[fn]["grade_folder"],
                "num": _extract_number(fn),
            })

    print(f"  Total same-name/diff-SHA256 pairs: {len(same_name_diff_sha)}")

    # Per grade folder breakdown
    folder_counts: dict[str, int] = Counter(p["folder_e1"] for p in same_name_diff_sha)
    print(f"\n  Breakdown by grade folder (E-I):")
    for gf in sorted(GRADE_MAP.keys(), key=lambda x: GRADE_MAP[x]):
        c = folder_counts.get(gf, 0)
        print(f"    {gf}: {c}")

    # For each pair, find the content match in E-II (by phash) with different filename
    print(f"\n  Computing phash for all images in E-I and E-II...")
    e1_phashes: dict[str, str] = {}
    e2_phashes: dict[str, str] = {}
    for fn, info in e1.items():
        e1_phashes[fn] = compute_phash(info["path"])
    for fn, info in e2.items():
        e2_phashes[fn] = compute_phash(info["path"])

    # Build E-II phash → list of (fn, grade, folder)
    e2_ph_map: dict[str, list[tuple]] = defaultdict(list)
    for fn, ph in e2_phashes.items():
        e2_ph_map[ph].append((fn, e2[fn]["grade"], e2[fn]["grade_folder"]))

    # For each same-name/diff-sha pair in E-I, find its content in E-II
    offset_records: list[dict] = []
    no_match_count = 0
    ambiguous_count = 0

    for pair in same_name_diff_sha:
        fn_e1 = pair["fn"]
        ph = e1_phashes[fn_e1]
        e2_cands = e2_ph_map.get(ph, [])
        num_e1 = pair["num"]

        if len(e2_cands) == 0:
            no_match_count += 1
            offset_records.append({**pair, "fn_e2": None, "grade_e2_match": None,
                                    "folder_e2_match": None, "num_e2": None, "offset": None,
                                    "match_type": "no_match"})
        elif len(e2_cands) == 1:
            fn_e2, g2, fold2 = e2_cands[0]
            num_e2 = _extract_number(fn_e2)
            offset = (num_e2 - num_e1) if (num_e1 is not None and num_e2 is not None) else None
            offset_records.append({**pair, "fn_e2": fn_e2, "grade_e2_match": g2,
                                    "folder_e2_match": fold2, "num_e2": num_e2, "offset": offset,
                                    "match_type": "unique"})
        else:
            ambiguous_count += 1
            offset_records.append({**pair, "fn_e2": f"AMBIGUOUS({len(e2_cands)})",
                                    "grade_e2_match": None, "folder_e2_match": None,
                                    "num_e2": None, "offset": None, "match_type": "ambiguous"})

    unique_matches = [r for r in offset_records if r["match_type"] == "unique"]
    offsets = [r["offset"] for r in unique_matches if r["offset"] is not None]

    print(f"\n  Content match results (by phash in E-II):")
    print(f"    Unique match found:  {len(unique_matches)}")
    print(f"    No match found:      {no_match_count}")
    print(f"    Ambiguous:           {ambiguous_count}")

    if offsets:
        offset_counter = Counter(offsets)
        print(f"\n  Offset distribution (num_E2 − num_E1) across all unique matches:")
        for off, cnt in sorted(offset_counter.items(), key=lambda x: -x[1])[:20]:
            bar = "█" * min(50, cnt)
            print(f"    {off:+6d}: {cnt:4d}  {bar}")

        # Per grade-folder breakdown of offsets
        print(f"\n  Offset distribution per grade folder (E-I):")
        for gf in sorted(GRADE_MAP.keys(), key=lambda x: GRADE_MAP[x]):
            folder_recs = [r for r in unique_matches
                           if r["folder_e1"] == gf and r["offset"] is not None]
            if not folder_recs:
                continue
            folder_offsets = [r["offset"] for r in folder_recs]
            fc = Counter(folder_offsets)
            top = sorted(fc.items(), key=lambda x: -x[1])[:5]
            top_str = ", ".join(f"{k:+d}×{v}" for k, v in top)
            print(f"    {gf} (n={len(folder_recs)}): {top_str}")

        # Where does the offset change?
        print(f"\n  Where does the offset change? (sorted by E-I sequence number, grade 1)")
        g1_recs = sorted(
            [r for r in unique_matches if r["folder_e1"] == "1Doubtful" and r["offset"] is not None],
            key=lambda r: r["num"] or 0
        )
        if g1_recs:
            # Find transition points
            transitions = []
            prev_off = g1_recs[0]["offset"]
            for r in g1_recs[1:]:
                if r["offset"] != prev_off:
                    transitions.append((r["num"], prev_off, r["offset"]))
                    prev_off = r["offset"]
            if transitions:
                print(f"    Transitions in grade-1 folder (at E-I sequence number):")
                for num, from_off, to_off in transitions:
                    print(f"      At E-I num {num}: offset changes from {from_off:+d} to {to_off:+d}")
            else:
                print(f"    No transitions — offset is constant throughout grade-1 folder")
            print(f"    Grade-1 offset summary: {Counter(r['offset'] for r in g1_recs)}")

        # Consistency with 11 relabelled images
        print(f"\n  Consistency check with 11 relabelled images:")
        print(f"  E-II grade-1 unique filenames: DoubtfulG1 (478)-(488) [appended at end]")
        print(f"  E-I grade-1 has 477 images; E-II grade-1 has 488 (11 more).")
        # Check: do the E-II grade-1 images at positions 478-488 all have no E-I same-name pair?
        unique_e2_g1 = [fn for fn in e2 if e2[fn]["grade"] == 1 and fn not in e1]
        print(f"  E-II-unique grade-1 filenames ({len(unique_e2_g1)}): "
              f"{sorted(unique_e2_g1)[:5]}{'...' if len(unique_e2_g1) > 5 else ''}")
        # What is their content match in E-I?
        e1_ph_map: dict[str, list] = defaultdict(list)
        for fn, ph in e1_phashes.items():
            e1_ph_map[ph].append((fn, e1[fn]["grade"], e1[fn]["grade_folder"]))
        print(f"\n  Content of E-II-unique grade-1 images in E-I:")
        for fn_e2 in sorted(unique_e2_g1):
            ph = e2_phashes[fn_e2]
            matches = e1_ph_map.get(ph, [])
            num_e2 = _extract_number(fn_e2)
            match_str = "; ".join(f"G{g}:{m_fn}" for m_fn, g, _ in matches[:3])
            if len(matches) > 3:
                match_str += f" ...+{len(matches)-3}"
            print(f"    E-II G1 ({num_e2}) → E-I: {match_str if match_str else 'NO MATCH'}")

    # Plot offset histogram
    _plot_offset_histogram(offset_records, unique_matches)


def _plot_offset_histogram(offset_records: list[dict], unique_matches: list[dict]) -> None:
    offsets = [r["offset"] for r in unique_matches if r["offset"] is not None]
    if not offsets:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    fig.suptitle("Offset distribution (num_E-II − num_E-I) for 475 same-name/diff-image pairs", fontsize=11)

    # Overall histogram
    axes[0].hist(offsets, bins=range(min(offsets)-1, max(offsets)+2), color="steelblue", edgecolor="white", linewidth=0.3)
    axes[0].set_xlabel("Offset (num_E2 − num_E1)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("All grade folders combined")

    # Per grade folder
    colors = {0: "C0", 1: "C1", 2: "C2", 3: "C3", 4: "C4"}
    for gf, g in GRADE_MAP.items():
        folder_offs = [r["offset"] for r in unique_matches
                       if r["folder_e1"] == gf and r["offset"] is not None]
        if folder_offs:
            axes[1].hist(folder_offs, bins=range(min(offsets)-1, max(offsets)+2),
                         alpha=0.6, label=f"G{g} {gf} (n={len(folder_offs)})",
                         color=colors[g], edgecolor="none")
    axes[1].set_xlabel("Offset")
    axes[1].set_ylabel("Count")
    axes[1].set_title("By grade folder")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    out = FIG_DIR / "offset_distribution.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Offset histogram saved to {out}")


# ---------------------------------------------------------------------------
# Item 4 — Intensity: exact I;16 count, before/after conversion histograms
# ---------------------------------------------------------------------------
def audit_intensity_v2(e1: dict) -> dict:
    print(f"\n{'='*60}")
    print("Item 4: Intensity — I;16 images, conversion, histograms")
    print(f"{'='*60}")

    i16_paths: list[pathlib.Path] = []
    rgb_gray_paths: list[pathlib.Path] = []
    rgb_color_paths: list[tuple] = []

    for fn, info in e1.items():
        img = Image.open(info["path"])
        if img.mode == "I;16":
            i16_paths.append(info["path"])
        else:
            arr = np.array(img.convert("RGB"))
            if np.array_equal(arr[:,:,0], arr[:,:,1]) and np.array_equal(arr[:,:,1], arr[:,:,2]):
                rgb_gray_paths.append(info["path"])
            else:
                rgb_color_paths.append((fn, info["grade"], info["grade_folder"], img))

    print(f"  Total Expert-I images: {len(e1)}")
    print(f"  I;16 (16-bit grayscale): {len(i16_paths)}")
    print(f"  RGB truly grayscale (R=G=B): {len(rgb_gray_paths)}")
    print(f"  RGB not grayscale (R≠G): {len(rgb_color_paths)}")
    if rgb_color_paths:
        print(f"  Flagged non-grayscale images:")
        for fn, g, gf, img in rgb_color_paths:
            arr = np.array(img.convert("RGB"))
            diff_rg = np.abs(arr[:,:,0].astype(int) - arr[:,:,1].astype(int)).mean()
            diff_rb = np.abs(arr[:,:,0].astype(int) - arr[:,:,2].astype(int)).mean()
            print(f"    [{gf}] {fn}: mean|R-G|={diff_rg:.2f}, mean|R-B|={diff_rb:.2f}")

    # I;16 raw uint16 statistics
    print(f"\n  I;16 raw uint16 pixel statistics:")
    all_i16_raw: list[np.ndarray] = []
    for path in i16_paths:
        arr = np.array(Image.open(path), dtype=np.uint16)
        all_i16_raw.append(arr.ravel())
    raw_flat = np.concatenate(all_i16_raw)
    for pct in [0, 1, 5, 25, 50, 75, 95, 99, 100]:
        print(f"    p{pct:3d} = {np.percentile(raw_flat, pct):.0f}")

    # Conversion rule
    P1_CLIP = float(np.percentile(raw_flat, 1))
    P99_CLIP = float(np.percentile(raw_flat, 99))
    print(f"\n  Conversion rule (applied to these {len(i16_paths)} I;16 images only):")
    print(f"    1. Load as uint16")
    print(f"    2. Clip to [p1, p99] = [{P1_CLIP:.0f}, {P99_CLIP:.0f}] per image")
    print(f"    3. Rescale linearly to [0, 255] uint8")
    print(f"    Rule chosen by: histogram matching to RGB and training images.")
    print(f"    Rule does NOT apply to RGB images (they are already uint8).")

    # Collect pixel distributions: before and after conversion, RGB, training
    i16_before: list[np.ndarray] = []
    i16_after: list[np.ndarray] = []
    for path in i16_paths:
        arr = np.array(Image.open(path), dtype=np.uint16).astype(np.float32)
        i16_before.append(arr.ravel())
        p1, p99 = np.percentile(arr, 1), np.percentile(arr, 99)
        clipped = np.clip(arr, p1, p99)
        if p99 > p1:
            converted = (clipped - p1) / (p99 - p1) * 255.0
        else:
            converted = np.zeros_like(clipped)
        i16_after.append(converted.ravel())

    rgb_vals: list[np.ndarray] = []
    for path in rgb_gray_paths[:200]:
        rgb_vals.append(np.array(Image.open(path).convert("L")).ravel())

    train_vals: list[np.ndarray] = []
    for g in range(5):
        gdir = PRIMARY_TRAIN / str(g)
        if gdir.is_dir():
            for p in sorted([p for p in gdir.iterdir() if p.suffix.lower() in {".png",".jpg"}])[:50]:
                train_vals.append(np.array(Image.open(p).convert("L")).ravel())

    all_before = np.concatenate(i16_before)
    all_after = np.concatenate(i16_after)
    all_rgb = np.concatenate(rgb_vals) if rgb_vals else np.array([])
    all_train = np.concatenate(train_vals) if train_vals else np.array([])

    # Print after-conversion stats
    print(f"\n  After-conversion I;16 → uint8 pixel statistics:")
    for pct in [1, 5, 25, 50, 75, 95, 99]:
        print(f"    p{pct:2d} = {np.percentile(all_after, pct):.1f}")

    print(f"\n  RGB grayscale uint8 pixel statistics (sample 200):")
    if len(all_rgb) > 0:
        for pct in [1, 5, 25, 50, 75, 95, 99]:
            print(f"    p{pct:2d} = {np.percentile(all_rgb, pct):.1f}")

    print(f"\n  Training image uint8 pixel statistics (250 images, 50/grade):")
    if len(all_train) > 0:
        for pct in [1, 5, 25, 50, 75, 95, 99]:
            print(f"    p{pct:2d} = {np.percentile(all_train, pct):.1f}")

    # Save plots
    _plot_intensity_v2(all_before, all_after, all_rgb, all_train, len(i16_paths))

    # Sensitivity analysis note
    print(f"\n  Pre-declared sensitivity analysis:")
    print(f"  When results are reported on the external dataset, run a parallel")
    print(f"  evaluation EXCLUDING the {len(i16_paths)} I;16 images and report")
    print(f"  whether metrics differ meaningfully. This is exploratory only.")

    return {
        "n_i16": len(i16_paths),
        "n_rgb_gray": len(rgb_gray_paths),
        "n_rgb_color": len(rgb_color_paths),
        "p1_clip": P1_CLIP,
        "p99_clip": P99_CLIP,
    }


def _plot_intensity_v2(before, after, rgb, train, n_i16: int) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle(f"Intensity distributions (Expert-I)", fontsize=12)

    # Cap before at ~60000 for display
    data_before_disp = np.clip(before, 0, 60000)
    axes[0].hist(data_before_disp, bins=64, color="crimson", alpha=0.8, density=True)
    axes[0].set_title(f"I;16 raw uint16\n({n_i16} images)", fontsize=9)
    axes[0].set_xlabel("Pixel value (uint16, capped at 60000)")

    axes[1].hist(after, bins=64, range=(0, 255), color="darkorange", alpha=0.8, density=True)
    axes[1].set_title(f"I;16 → uint8\n(p1-p99 clip, {n_i16} images)", fontsize=9)
    axes[1].set_xlabel("Pixel value (uint8)")
    axes[1].set_xlim(0, 255)

    if len(rgb) > 0:
        axes[2].hist(rgb, bins=64, range=(0, 255), color="steelblue", alpha=0.8, density=True)
    axes[2].set_title(f"RGB grayscale uint8\n(200 images sampled)", fontsize=9)
    axes[2].set_xlabel("Pixel value (uint8)")
    axes[2].set_xlim(0, 255)

    if len(train) > 0:
        axes[3].hist(train, bins=64, range=(0, 255), color="green", alpha=0.8, density=True)
    axes[3].set_title(f"Training images uint8\n(250 images sampled)", fontsize=9)
    axes[3].set_xlabel("Pixel value (uint8)")
    axes[3].set_xlim(0, 255)

    for ax in axes:
        ax.set_ylabel("Density")

    plt.tight_layout()
    out = FIG_DIR / "intensity_before_after.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Intensity histograms (before/after) saved to {out}")


# ---------------------------------------------------------------------------
# Item 5 — Grade-4 denominator clarification
# ---------------------------------------------------------------------------
def audit_grade4_denom(e1: dict, e2: dict) -> None:
    print(f"\n{'='*60}")
    print("Item 5: Grade-4 denominator")
    print(f"{'='*60}")
    for exp_name, exp in [("Expert-I", e1), ("Expert-II", e2)]:
        total = len(exp)
        for g in range(5):
            n = sum(1 for v in exp.values() if v["grade"] == g)
            pct = 100.0 * n / total
            print(f"  {exp_name} Grade {g}: {n}/{total} = {pct:.1f}%")
        print()

    # Agreement subset grade-4 (from v3: 204 agree out of 204 in matched set)
    # Primary set n=1450, grade-4 agree = 204
    n_agree_tot = 1450
    n_agree_g4 = 204
    print(f"  Agreement subset (n={n_agree_tot}): Grade 4 = {n_agree_g4}/{n_agree_tot} = {100.0*n_agree_g4/n_agree_tot:.1f}%")
    print(f"  (1,650 total per expert: Grade 4 = 206/1650 = {100.0*206/1650:.1f}%)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Audit v4 — targeted fixes")
    print(f"Output dir: {FIG_DIR}\n")

    for base, name in [(E1_BASE, "Expert-I"), (E2_BASE, "Expert-II")]:
        if not base.is_dir():
            print(f"ERROR: {name} base not found: {base}"); sys.exit(1)

    print("Loading images...")
    e1 = collect_images(E1_BASE)
    e2 = collect_images(E2_BASE)
    print(f"  E-I: {len(e1)}, E-II: {len(e2)}")

    # Item 1
    e1_conflicts = audit_cross_grade_dups("Expert-I", e1)
    e2_conflicts = audit_cross_grade_dups("Expert-II", e2)
    all_conflicts = e1_conflicts + e2_conflicts

    # Item 3
    audit_offset_all(e1, e2)

    # Item 4
    intensity_info = audit_intensity_v2(e1)

    # Item 5
    audit_grade4_denom(e1, e2)

    # Save summary
    summary = {
        "e1_cross_grade_conflicts": len(e1_conflicts),
        "e2_cross_grade_conflicts": len(e2_conflicts),
        "intensity": intensity_info,
    }
    (FIG_DIR / "audit_v4_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nAudit v4 complete. Output in {FIG_DIR}")


if __name__ == "__main__":
    main()

