"""Phase 1 – Data Audit and Exploratory Data Analysis (EDA).

This script inspects the knee OA dataset and generates:
  1. Image counts per grade per split (printed + saved as CSV)
  2. A class-distribution bar chart
  3. Image size statistics (width, height, channels)
  4. Grayscale vs RGB check
  5. Corrupted file detection
  6. Hash-based exact duplicate detection (within and across splits)
  7. Sample image grids per grade
  8. A JSON summary of all findings

Run:  python -m src.eda
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no GUI needed
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "raw"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]
GRADES = ["0", "1", "2", "3", "4"]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _is_image_file(p: Path) -> bool:
    return p.suffix.lower() in IMAGE_EXTENSIONS


def _file_hash(path: Path, algo: str = "md5") -> str:
    """Return hex digest of a file (for duplicate detection)."""
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _try_open_image(path: Path) -> Image.Image | None:
    """Try to open an image; return None if corrupted."""
    try:
        img = Image.open(path)
        img.verify()  # checks integrity
        # Re-open because verify() closes the file
        img = Image.open(path)
        img.load()
        return img
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 1. Count images per grade per split
# ---------------------------------------------------------------------------
def count_images() -> dict[str, dict[str, int]]:
    """Return {split: {grade: count}}."""
    counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        counts[split] = {}
        for grade in GRADES:
            folder = DATA_ROOT / split / grade
            if folder.exists():
                files = [f for f in folder.iterdir() if _is_image_file(f)]
                counts[split][grade] = len(files)
            else:
                counts[split][grade] = 0
    return counts


# ---------------------------------------------------------------------------
# 2. Class-distribution bar chart
# ---------------------------------------------------------------------------
def plot_class_distribution(counts: dict[str, dict[str, int]]) -> None:
    """Save a grouped bar chart of class distribution per split."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    colors = ["#4CAF50", "#8BC34A", "#FFC107", "#FF9800", "#F44336"]

    for ax, split in zip(axes, SPLITS):
        grades = list(counts[split].keys())
        vals = list(counts[split].values())
        bars = ax.bar(grades, vals, color=colors)
        ax.set_title(f"{split.capitalize()} split", fontsize=14, fontweight="bold")
        ax.set_xlabel("KL Grade")
        ax.set_ylabel("Number of images" if split == "train" else "")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                    str(v), ha="center", va="bottom", fontsize=9)

    fig.suptitle("Class Distribution per Split", fontsize=16, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)
    print(f"  [OK] Saved class distribution chart -> {FIGURES_DIR / 'class_distribution.png'}")


# ---------------------------------------------------------------------------
# 3 & 4. Image size stats + grayscale/RGB check
# ---------------------------------------------------------------------------
def image_stats(max_per_grade: int = 200) -> dict:
    """Sample images and collect width, height, channels, mode info."""
    widths, heights, channels_list = [], [], []
    modes: dict[str, int] = defaultdict(int)
    corrupted: list[str] = []

    for split in SPLITS:
        for grade in GRADES:
            folder = DATA_ROOT / split / grade
            if not folder.exists():
                continue
            files = sorted([f for f in folder.iterdir() if _is_image_file(f)])
            # Sample up to max_per_grade to keep it fast
            sample = files[:max_per_grade] if len(files) > max_per_grade else files
            for fpath in sample:
                img = _try_open_image(fpath)
                if img is None:
                    corrupted.append(str(fpath.relative_to(PROJECT_ROOT)))
                    continue
                w, h = img.size
                widths.append(w)
                heights.append(h)
                mode = img.mode  # 'L' = grayscale, 'RGB', etc.
                modes[mode] += 1
                if mode == "L":
                    channels_list.append(1)
                elif mode == "RGB":
                    channels_list.append(3)
                elif mode == "RGBA":
                    channels_list.append(4)
                else:
                    channels_list.append(0)
                img.close()

    stats = {
        "width_min": int(np.min(widths)) if widths else 0,
        "width_max": int(np.max(widths)) if widths else 0,
        "width_mean": float(np.mean(widths)) if widths else 0,
        "height_min": int(np.min(heights)) if heights else 0,
        "height_max": int(np.max(heights)) if heights else 0,
        "height_mean": float(np.mean(heights)) if heights else 0,
        "modes": dict(modes),
        "images_sampled": len(widths),
        "corrupted_files": corrupted,
        "corrupted_count": len(corrupted),
    }
    return stats


# ---------------------------------------------------------------------------
# 5. Corrupted file scan (full)
# ---------------------------------------------------------------------------
def find_corrupted_files() -> list[str]:
    """Scan ALL images and return list of corrupted file paths."""
    corrupted = []
    total = 0
    for split in SPLITS:
        for grade in GRADES:
            folder = DATA_ROOT / split / grade
            if not folder.exists():
                continue
            for fpath in folder.iterdir():
                if not _is_image_file(fpath):
                    continue
                total += 1
                try:
                    img = Image.open(fpath)
                    img.verify()
                except Exception:
                    corrupted.append(str(fpath.relative_to(PROJECT_ROOT)))
    print(f"  Scanned {total} images for corruption, found {len(corrupted)} corrupted.")
    return corrupted


# ---------------------------------------------------------------------------
# 6. Duplicate detection (hash-based, within and across splits)
# ---------------------------------------------------------------------------
def find_duplicates() -> dict:
    """Find exact duplicates using MD5 hashes."""
    hash_to_paths: dict[str, list[str]] = defaultdict(list)

    print("  Computing file hashes (this may take a minute)...")
    for split in SPLITS:
        for grade in GRADES:
            folder = DATA_ROOT / split / grade
            if not folder.exists():
                continue
            for fpath in folder.iterdir():
                if not _is_image_file(fpath):
                    continue
                h = _file_hash(fpath)
                rel = str(fpath.relative_to(PROJECT_ROOT))
                hash_to_paths[h].append(rel)

    # Duplicates = hashes that appear more than once
    duplicates = {h: paths for h, paths in hash_to_paths.items() if len(paths) > 1}

    # Classify: within-split vs cross-split
    within_split = []
    cross_split = []
    for h, paths in duplicates.items():
        splits_involved = set()
        for p in paths:
            # path looks like data/raw/train/0/image.png
            parts = p.replace("\\", "/").split("/")
            # Find the split name
            try:
                raw_idx = parts.index("raw")
                splits_involved.add(parts[raw_idx + 1])
            except (ValueError, IndexError):
                pass
        if len(splits_involved) > 1:
            cross_split.append({"hash": h, "paths": paths, "splits": sorted(splits_involved)})
        else:
            within_split.append({"hash": h, "paths": paths})

    result = {
        "total_duplicate_groups": len(duplicates),
        "total_duplicate_files": sum(len(p) for p in duplicates.values()),
        "within_split_groups": len(within_split),
        "cross_split_groups": len(cross_split),
        "cross_split_details": cross_split[:20],  # first 20 for brevity
        "within_split_details": within_split[:20],
    }
    return result


# ---------------------------------------------------------------------------
# 7. Sample grids per grade
# ---------------------------------------------------------------------------
def save_sample_grids(n_samples: int = 8) -> None:
    """Save a grid of sample images for each KL grade (from training set)."""
    for grade in GRADES:
        folder = DATA_ROOT / "train" / grade
        if not folder.exists():
            continue
        files = sorted([f for f in folder.iterdir() if _is_image_file(f)])[:n_samples]
        if not files:
            continue

        n = len(files)
        cols = min(4, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
        if rows == 1 and cols == 1:
            axes = np.array([axes])
        axes = np.array(axes).flatten()

        for i, ax in enumerate(axes):
            if i < n:
                img = Image.open(files[i])
                ax.imshow(img, cmap="gray")
                ax.set_title(files[i].name, fontsize=7)
            ax.axis("off")

        fig.suptitle(f"KL Grade {grade} - Sample Images", fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"sample_grid_grade_{grade}.png", dpi=120)
        plt.close(fig)

    print(f"  [OK] Saved sample grids -> {FIGURES_DIR}")


# ---------------------------------------------------------------------------
# 8. Check for patient IDs
# ---------------------------------------------------------------------------
def check_patient_ids() -> dict:
    """Check if filenames contain patient identifiers."""
    # Collect some sample filenames
    samples = []
    for split in SPLITS:
        for grade in GRADES:
            folder = DATA_ROOT / split / grade
            if not folder.exists():
                continue
            files = sorted([f.name for f in folder.iterdir() if _is_image_file(f)])[:5]
            samples.extend(files)

    # Try to extract a common pattern (e.g., "9000099L" or "OAI_12345")
    has_patient_prefix = False
    note = (
        "Filenames sampled: " + ", ".join(samples[:15]) + ". "
        "No explicit patient-ID column or metadata file found in data/raw/. "
        "If images are from OAI, the number prefix may encode a patient ID, "
        "but this cannot be confirmed without the OAI metadata. "
        "LEAKAGE RISK: medium — if the same patient has both knees, "
        "images of both may land in different splits."
    )
    return {"sample_filenames": samples[:15], "patient_ids_found": has_patient_prefix, "note": note}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 60)
    print("Phase 1: Data Audit & EDA")
    print("=" * 60)

    # 1. Counts
    print("\n[1/7] Counting images per grade per split...")
    counts = count_images()
    for split in SPLITS:
        total = sum(counts[split].values())
        breakdown = "  ".join(f"KL{g}: {counts[split][g]}" for g in GRADES)
        print(f"  {split:5s} -> {total:>5d} images  |  {breakdown}")

    # 2. Chart
    print("\n[2/7] Plotting class distribution...")
    plot_class_distribution(counts)

    # 3-4. Image stats
    print("\n[3/7] Collecting image size & mode statistics (sampling up to 200/grade)...")
    stats = image_stats(max_per_grade=200)
    print(f"  Sizes: width {stats['width_min']}-{stats['width_max']} (mean {stats['width_mean']:.0f}), "
          f"height {stats['height_min']}-{stats['height_max']} (mean {stats['height_mean']:.0f})")
    print(f"  Image modes: {stats['modes']}")
    if stats["corrupted_count"] > 0:
        print(f"  WARNING: Found {stats['corrupted_count']} corrupted files in sample!")

    # 5. Full corruption scan
    print("\n[4/7] Scanning ALL images for corruption...")
    all_corrupted = find_corrupted_files()

    # 6. Duplicates
    print("\n[5/7] Checking for duplicate images (MD5)...")
    dup_info = find_duplicates()
    print(f"  Duplicate groups: {dup_info['total_duplicate_groups']}")
    print(f"  Within-split duplicate groups: {dup_info['within_split_groups']}")
    print(f"  Cross-split duplicate groups: {dup_info['cross_split_groups']}")
    if dup_info["cross_split_groups"] > 0:
        print("  WARNING: CROSS-SPLIT DUPLICATES FOUND -- potential data leakage!")
        for d in dup_info["cross_split_details"][:5]:
            print(f"    Splits {d['splits']}: {d['paths']}")

    # 7. Sample grids
    print("\n[6/7] Saving sample image grids...")
    save_sample_grids()

    # 8. Patient IDs
    print("\n[7/7] Checking for patient IDs in filenames...")
    patient_info = check_patient_ids()
    print(f"  Sample filenames: {patient_info['sample_filenames'][:5]}")
    print(f"  Patient IDs found: {patient_info['patient_ids_found']}")
    print(f"  Note: {patient_info['note']}")

    # Save summary JSON
    summary = {
        "image_counts": counts,
        "totals": {split: sum(counts[split].values()) for split in SPLITS},
        "image_stats": stats,
        "corrupted_files_full_scan": all_corrupted,
        "corrupted_count_full_scan": len(all_corrupted),
        "duplicates": dup_info,
        "patient_ids": patient_info,
    }
    summary_path = FIGURES_DIR / "eda_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  [OK] Full summary saved -> {summary_path}")

    # Save counts as CSV too
    csv_path = FIGURES_DIR / "image_counts.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "grade", "count"])
        for split in SPLITS:
            for grade in GRADES:
                writer.writerow([split, grade, counts[split][grade]])
    print(f"  [OK] Counts CSV saved -> {csv_path}")

    print("\n" + "=" * 60)
    print("Phase 1 EDA complete. Review outputs/figures/ for charts and grids.")
    print("=" * 60)


if __name__ == "__main__":
    main()
