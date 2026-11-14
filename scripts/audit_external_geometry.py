"""Geometry comparison script — 4 preprocessing options for external images.

For each grade (0-4), shows 3 external Expert-I images side-by-side under
4 resize strategies, plus 3 primary training images for visual comparison.

Options:
  A. Pad to square (black border, symmetric) → resize 224×224
  B. Pad with replicated edge → resize 224×224
  C. Centre crop to square → resize 224×224
  D. Stretch (direct resize) → 224×224

No CLAHE. No model. CPU only.
Output: outputs/figures/external_audit_v3/geometry_comparison_grade{g}.png
"""
from __future__ import annotations

import pathlib
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
GRADE_NAMES = {0: "0Normal", 1: "1Doubtful", 2: "2Mild", 3: "3Moderate", 4: "4Severe"}
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
TARGET = 224


def _expert_base(name: str) -> pathlib.Path:
    b = EXT_BASE / name / name
    return b if b.is_dir() else EXT_BASE / name


E1_BASE = _expert_base("MedicalExpert-I")


def collect_grade_images(base: pathlib.Path, grade: int, n: int = 3) -> list[pathlib.Path]:
    gf = GRADE_NAMES[grade]
    gdir = base / gf
    if not gdir.is_dir():
        return []
    imgs = sorted([p for p in gdir.iterdir() if p.suffix.lower() in IMG_EXTS])
    return imgs[:n]


def to_gray_uint8(path: pathlib.Path) -> np.ndarray:
    """Load as uint8 grayscale. I;16 uses p1-p99 clip rescale."""
    img = Image.open(path)
    if img.mode == "I;16":
        arr = np.array(img, dtype=np.uint16).astype(np.float32)
        p1, p99 = np.percentile(arr, 1), np.percentile(arr, 99)
        if p99 > p1:
            arr = np.clip(arr, p1, p99)
            arr = (arr - p1) / (p99 - p1) * 255.0
        return arr.astype(np.uint8)
    return np.array(img.convert("L"))


def option_A_pad_black(arr: np.ndarray, target: int = TARGET) -> np.ndarray:
    """Pad to square with black (0) border, then resize."""
    h, w = arr.shape
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=np.uint8)
    top = (side - h) // 2
    left = (side - w) // 2
    canvas[top:top+h, left:left+w] = arr
    return np.array(Image.fromarray(canvas).resize((target, target), Image.LANCZOS))


def option_B_pad_edge(arr: np.ndarray, target: int = TARGET) -> np.ndarray:
    """Pad to square by replicating edge pixels, then resize."""
    h, w = arr.shape
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=np.uint8)
    top = (side - h) // 2
    left = (side - w) // 2
    canvas[top:top+h, left:left+w] = arr
    # Fill top padding
    if top > 0:
        canvas[:top, left:left+w] = arr[0:1, :]
    # Fill bottom padding
    bot = top + h
    if bot < side:
        canvas[bot:, left:left+w] = arr[-1:, :]
    # Fill left padding
    if left > 0:
        canvas[:, :left] = canvas[:, left:left+1]
    # Fill right padding
    right = left + w
    if right < side:
        canvas[:, right:] = canvas[:, right-1:right]
    return np.array(Image.fromarray(canvas).resize((target, target), Image.LANCZOS))


def option_C_centre_crop(arr: np.ndarray, target: int = TARGET) -> np.ndarray:
    """Crop central square, then resize."""
    h, w = arr.shape
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    cropped = arr[top:top+side, left:left+side]
    return np.array(Image.fromarray(cropped).resize((target, target), Image.LANCZOS))


def option_D_stretch(arr: np.ndarray, target: int = TARGET) -> np.ndarray:
    """Direct stretch to target×target (distorts aspect ratio)."""
    return np.array(Image.fromarray(arr).resize((target, target), Image.LANCZOS))


OPTIONS = [
    ("A. Pad black",     option_A_pad_black,  "Preserves full FOV.\nBlack borders may confuse\nmodel expecting content."),
    ("B. Pad edge",      option_B_pad_edge,   "Preserves full FOV.\nEdge repetition may\nadd unnatural borders."),
    ("C. Centre crop",   option_C_centre_crop,"Preserves aspect ratio.\nMay lose joint edges\nif image is wider than tall."),
    ("D. Stretch",       option_D_stretch,    "No data loss.\nDistorts anatomy\n(~1.85× horizontal squeeze)."),
]


def build_geometry_grid(grade: int) -> None:
    ext_paths = collect_grade_images(E1_BASE, grade, n=3)
    train_gdir = PRIMARY_TRAIN / str(grade)
    train_paths = []
    if train_gdir.is_dir():
        train_paths = sorted([p for p in train_gdir.iterdir()
                              if p.suffix.lower() in IMG_EXTS])[:3]

    n_ext = len(ext_paths)
    n_train = len(train_paths)
    n_opts = len(OPTIONS)

    # Layout: rows = images (ext then train), cols = options + 1 original
    # Columns: Original | Opt A | Opt B | Opt C | Opt D
    n_cols = 1 + n_opts  # original + 4 options
    n_rows = n_ext + n_train  # 3 external + 3 training

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 2.4, n_rows * 2.6),
        gridspec_kw={"hspace": 0.05, "wspace": 0.05},
    )
    # Ensure 2D
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    grade_label = GRADE_NAMES[grade]

    # Column headers
    col_labels = ["Original"] + [opt[0] for opt in OPTIONS]
    for col_idx, lbl in enumerate(col_labels):
        axes[0, col_idx].set_title(lbl, fontsize=8, fontweight="bold")

    # Subtitle for each option (what it loses)
    for col_idx, (name, fn, loses) in enumerate(OPTIONS):
        # Print loses text below last row
        pass  # Will annotate differently

    row_idx = 0
    # External images
    for i, path in enumerate(ext_paths):
        arr = to_gray_uint8(path)
        h, w = arr.shape
        # Original (shown at actual aspect ratio)
        ax = axes[row_idx, 0]
        ax.imshow(arr, cmap="gray", aspect="auto")
        ax.set_ylabel(f"Ext G{grade} #{i+1}\n{w}×{h}px", fontsize=7, rotation=0,
                      labelpad=60, va="center")
        ax.yaxis.set_label_coords(-0.3, 0.5)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        # Options
        for col_idx, (name, opt_fn, loses) in enumerate(OPTIONS):
            out = opt_fn(arr)
            axes[row_idx, col_idx + 1].imshow(out, cmap="gray",
                                               vmin=0, vmax=255, aspect="equal")
            axes[row_idx, col_idx + 1].tick_params(
                left=False, bottom=False, labelleft=False, labelbottom=False)
        row_idx += 1

    # Training images
    for i, path in enumerate(train_paths):
        arr = to_gray_uint8(path)
        h, w = arr.shape
        ax = axes[row_idx, 0]
        # Show at 224×224 (already preprocessed to that size during training)
        arr_224 = option_A_pad_black(arr)
        ax.imshow(arr_224, cmap="gray", aspect="equal")
        ax.set_ylabel(f"Train G{grade} #{i+1}\n{w}×{h}px", fontsize=7, rotation=0,
                      labelpad=60, va="center")
        ax.yaxis.set_label_coords(-0.3, 0.5)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for col_idx in range(n_opts):
            axes[row_idx, col_idx + 1].axis("off")
        axes[row_idx, 1].text(0.5, 0.5, "(same as\ntraining)", ha="center", va="center",
                               fontsize=7, transform=axes[row_idx, 1].transAxes)
        row_idx += 1

    # Add "loses" annotations as xlabel on bottom row for each option column
    for col_idx, (name, opt_fn, loses) in enumerate(OPTIONS):
        axes[-1, col_idx + 1].set_xlabel(loses, fontsize=6.5, labelpad=4)

    # Separator line between external and training rows
    fig.text(0.5, 1.0 - (n_ext / n_rows) - 0.01,
             "── External images above │ Training images below ──",
             ha="center", va="top", fontsize=8, color="gray")

    fig.suptitle(
        f"Grade {grade} ({grade_label}) — Preprocessing options at 224×224\n"
        f"Left col: original; Cols 2-5: pad-black / pad-edge / centre-crop / stretch",
        fontsize=9, y=1.02,
    )

    out = FIG_DIR / f"geometry_grade{grade}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved grade {grade}: {out}")


def main():
    print("Geometry comparison grids")
    for g in range(5):
        build_geometry_grid(g)
    print("Done.")


if __name__ == "__main__":
    main()

