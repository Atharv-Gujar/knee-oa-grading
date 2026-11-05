"""Generate visual grids showing the effect of training augmentation.

Saves to outputs/figures/:
  - augmented_samples_grade_{0..4}.png  : augmented versions of one image per grade
  - clahe_comparison.png                : side-by-side with and without CLAHE

Run:  python -m src.visualise_augmentations
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

import albumentations as A
from albumentations.pytorch import ToTensorV2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "raw"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def denormalize(img_tensor: np.ndarray) -> np.ndarray:
    """Undo ImageNet normalisation for display purposes.

    Args:
        img_tensor: Array of shape (H, W, 3), float, normalised.

    Returns:
        uint8 array clipped to [0, 255].
    """
    img = img_tensor * IMAGENET_STD + IMAGENET_MEAN
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def get_augmentation_pipeline(cfg: dict) -> A.Compose:
    """Build the augmentation pipeline (without ToTensorV2 -- we keep numpy)."""
    aug = cfg.get("augmentation", {})
    return A.Compose([
        A.Rotate(limit=aug.get("rotation_limit", 10),
                 border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.Affine(translate_percent={"x": (-aug.get("translate_limit", 0.1),
                                            aug.get("translate_limit", 0.1)),
                                     "y": (-aug.get("translate_limit", 0.1),
                                            aug.get("translate_limit", 0.1))},
                 scale=(1 - aug.get("scale_limit", 0.1),
                        1 + aug.get("scale_limit", 0.1)),
                 rotate=0,
                 border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=aug.get("brightness_limit", 0.2),
            contrast_limit=aug.get("contrast_limit", 0.2), p=0.5),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
    ])


def load_first_image(grade: str) -> np.ndarray:
    """Load the first image from a training grade folder as RGB numpy."""
    folder = DATA_ROOT / "train" / grade
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() in IMAGE_EXTENSIONS:
            img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    raise FileNotFoundError(f"No images found in {folder}")


def save_augmented_grid(grade: str, cfg: dict, n_augmented: int = 8) -> None:
    """Save a grid: original + n_augmented versions of one image."""
    original = load_first_image(grade)
    pipeline = get_augmentation_pipeline(cfg)

    cols = 3
    rows = 3  # 1 original + 8 augmented = 9 cells
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes_flat = axes.flatten()

    # First cell: original (just normalised then denormalised for consistency)
    norm = A.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist())
    normed = norm(image=original)["image"]
    axes_flat[0].imshow(denormalize(normed))
    axes_flat[0].set_title("Original", fontsize=8, fontweight="bold")
    axes_flat[0].axis("off")

    # Remaining cells: augmented
    for i in range(1, rows * cols):
        if i <= n_augmented:
            aug_img = pipeline(image=original.copy())["image"]
            axes_flat[i].imshow(denormalize(aug_img))
            axes_flat[i].set_title(f"Aug #{i}", fontsize=8)
        axes_flat[i].axis("off")

    fig.suptitle(f"KL Grade {grade} - Augmentation Examples", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / f"augmented_samples_grade_{grade}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  [OK] {out.name}")


def save_clahe_comparison() -> None:
    """Save a side-by-side comparison: no CLAHE vs CLAHE for each grade."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    fig, axes = plt.subplots(2, 5, figsize=(15, 6))

    for col, grade in enumerate(["0", "1", "2", "3", "4"]):
        img_gray = cv2.imread(
            str(sorted(
                [f for f in (DATA_ROOT / "train" / grade).iterdir()
                 if f.suffix.lower() in IMAGE_EXTENSIONS]
            )[0]),
            cv2.IMREAD_GRAYSCALE,
        )

        # Top row: original
        axes[0, col].imshow(img_gray, cmap="gray")
        axes[0, col].set_title(f"KL {grade} - Original", fontsize=8)
        axes[0, col].axis("off")

        # Bottom row: CLAHE
        img_clahe = clahe.apply(img_gray)
        axes[1, col].imshow(img_clahe, cmap="gray")
        axes[1, col].set_title(f"KL {grade} - CLAHE", fontsize=8)
        axes[1, col].axis("off")

    fig.suptitle("CLAHE Contrast Enhancement Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "clahe_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  [OK] {out.name}")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()

    print("Generating augmented sample grids...")
    for grade in ["0", "1", "2", "3", "4"]:
        save_augmented_grid(grade, cfg)

    print("\nGenerating CLAHE comparison...")
    save_clahe_comparison()

    print("\nDone! Check outputs/figures/ for the new images.")


if __name__ == "__main__":
    main()
