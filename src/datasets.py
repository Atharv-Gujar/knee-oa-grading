"""Dataset and transforms for knee OA grading.

This module provides:
  - KneeOADataset: a PyTorch Dataset that loads images from the folder structure
  - get_train_transforms / get_val_transforms: Albumentations pipelines
  - get_dataloaders: convenience function to build train/val/test DataLoaders

Key design decisions:
  - Images are already 224x224 grayscale PNGs.
  - Grayscale is converted to 3-channel (required by ImageNet-pretrained models).
  - CLAHE is **configurable** (on/off) so we can measure its effect as an ablation.
  - Training augmentation: rotation, scale/translate, brightness/contrast, hflip.
  - Validation/test: deterministic preprocessing only (no augmentation).
  - No vertical flip (knees don't appear upside-down in real X-rays).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


# ImageNet normalisation values (used by all timm pretrained models)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Supported image extensions
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}


class KneeOADataset(Dataset):
    """PyTorch Dataset for the Knee OA Severity Grading dataset.

    Expects the folder layout:  root_dir/{grade_0..4}/*.png

    Each image is loaded, optionally processed with CLAHE, converted to
    3-channel, and then passed through an Albumentations transform pipeline.

    Args:
        root_dir: Path to the split directory (e.g. data/raw/train).
        transform: An Albumentations Compose pipeline.
        use_clahe: Whether to apply CLAHE contrast enhancement.
        clahe_clip_limit: CLAHE clip limit (default 2.0).
        clahe_tile_grid_size: CLAHE tile grid size (default 8).
    """

    def __init__(
        self,
        root_dir: str | Path,
        transform: A.Compose | None = None,
        use_clahe: bool = False,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: int = 8,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.use_clahe = use_clahe

        # Store only the CLAHE parameters, NOT a cv2.CLAHE object.
        # cv2.CLAHE is not picklable on Windows, which causes DataLoader
        # workers (num_workers > 0) to crash with TypeError.
        # The object is created lazily per __getitem__ call and not stored.
        self._clahe_clip_limit = clahe_clip_limit
        self._clahe_tile_grid_size = clahe_tile_grid_size

        # Build the list of (image_path, label) pairs
        self.samples: list[tuple[Path, int]] = []
        self.class_counts: dict[int, int] = {}

        for grade in sorted(os.listdir(self.root_dir)):
            grade_dir = self.root_dir / grade
            if not grade_dir.is_dir():
                continue
            try:
                label = int(grade)
            except ValueError:
                continue  # skip non-numeric folders

            count = 0
            for fname in sorted(os.listdir(grade_dir)):
                fpath = grade_dir / fname
                if fpath.suffix.lower() in IMAGE_EXTENSIONS:
                    self.samples.append((fpath, label))
                    count += 1
            self.class_counts[label] = count

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return a dict with keys: 'image' (tensor), 'label' (int), 'path' (str)."""
        img_path, label = self.samples[idx]

        # Load as grayscale numpy array (uint8)
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"Failed to load image: {img_path}")

        # Optional CLAHE contrast enhancement.
        # The cv2.CLAHE object is created here (not stored on self) to avoid
        # pickling errors in DataLoader workers on Windows.
        if self.use_clahe:
            _clahe = cv2.createCLAHE(
                clipLimit=self._clahe_clip_limit,
                tileGridSize=(self._clahe_tile_grid_size, self._clahe_tile_grid_size),
            )
            img = _clahe.apply(img)

        # Convert grayscale to 3-channel (pretrained models expect 3 channels)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        # Apply Albumentations transforms
        if self.transform is not None:
            transformed = self.transform(image=img)
            img = transformed["image"]

        return {"image": img, "label": label, "path": str(img_path)}

    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse-frequency class weights for weighted loss.

        Returns:
            Tensor of shape (num_classes,) with weight for each class.
            Higher weight = rarer class.
        """
        total = sum(self.class_counts.values())
        num_classes = len(self.class_counts)
        weights = []
        for c in range(num_classes):
            count = self.class_counts.get(c, 1)  # avoid division by zero
            weights.append(total / (num_classes * count))
        return torch.tensor(weights, dtype=torch.float32)

    def get_sampler_weights(self) -> torch.Tensor:
        """Compute per-sample weights for WeightedRandomSampler.

        Each sample gets the inverse frequency of its class.

        Returns:
            Tensor of shape (len(dataset),) with a weight per sample.
        """
        total = sum(self.class_counts.values())
        num_classes = len(self.class_counts)
        class_weight = {}
        for c in range(num_classes):
            count = self.class_counts.get(c, 1)
            class_weight[c] = total / (num_classes * count)

        sample_weights = torch.tensor(
            [class_weight[label] for _, label in self.samples],
            dtype=torch.float64,
        )
        return sample_weights


# ---------------------------------------------------------------------------
# Transform pipelines
# ---------------------------------------------------------------------------

def get_train_transforms(cfg: dict) -> A.Compose:
    """Build the training augmentation pipeline from a config dict.

    Training pipeline:
      1. (No resize needed -- images are already 224x224)
      2. Rotation (+-10 degrees)
      3. ShiftScaleRotate (small scale and translate)
      4. RandomBrightnessContrast
      5. HorizontalFlip
      6. Normalize (ImageNet stats)
      7. ToTensorV2

    Args:
        cfg: The full experiment config dict (parsed from YAML).

    Returns:
        An Albumentations Compose pipeline.
    """
    aug_cfg = cfg.get("augmentation", {})

    transforms = [
        A.Rotate(
            limit=aug_cfg.get("rotation_limit", 10),
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.5,
        ),
        A.Affine(
            translate_percent={"x": (-aug_cfg.get("translate_limit", 0.1),
                                     aug_cfg.get("translate_limit", 0.1)),
                               "y": (-aug_cfg.get("translate_limit", 0.1),
                                     aug_cfg.get("translate_limit", 0.1))},
            scale=(1 - aug_cfg.get("scale_limit", 0.1),
                   1 + aug_cfg.get("scale_limit", 0.1)),
            rotate=0,  # rotation already handled above
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.5,
        ),
        A.RandomBrightnessContrast(
            brightness_limit=aug_cfg.get("brightness_limit", 0.2),
            contrast_limit=aug_cfg.get("contrast_limit", 0.2),
            p=0.5,
        ),
    ]

    if aug_cfg.get("horizontal_flip", True):
        transforms.append(A.HorizontalFlip(p=0.5))

    # Never add vertical flip (knees don't appear upside-down)
    assert not aug_cfg.get("vertical_flip", False), \
        "Vertical flip is disabled for knee X-rays."

    # Normalize and convert to tensor (always applied)
    transforms.extend([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

    return A.Compose(transforms)


def get_val_transforms(cfg: dict) -> A.Compose:
    """Build the validation/test transform pipeline.

    Validation/test pipeline (deterministic, no augmentation):
      1. Normalize (ImageNet stats)
      2. ToTensorV2

    Args:
        cfg: The full experiment config dict (parsed from YAML).

    Returns:
        An Albumentations Compose pipeline.
    """
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def get_dataloaders(cfg: dict) -> dict[str, DataLoader]:
    """Build train, val, and test DataLoaders from the config.

    Args:
        cfg: The full experiment config dict.

    Returns:
        Dict with keys 'train', 'val', 'test', each mapping to a DataLoader.
    """
    data_cfg = cfg.get("data", {})
    preproc_cfg = cfg.get("preprocessing", {})
    sampler_cfg = cfg.get("sampler", {})
    batch_size = cfg.get("training", {}).get("batch_size", 32)
    num_workers = data_cfg.get("num_workers", 2)
    # persistent_workers=True eliminates per-epoch worker restart overhead (~14s/epoch
    # on RTX 3050 Ti with num_workers=2). Has no effect on results. Default: True.
    # Only meaningful when num_workers > 0.
    persistent = data_cfg.get("persistent_workers", True) and num_workers > 0

    # CLAHE settings (ablation: on/off)
    use_clahe = preproc_cfg.get("use_clahe", False)
    clahe_clip = preproc_cfg.get("clahe_clip_limit", 2.0)
    clahe_tile = preproc_cfg.get("clahe_tile_grid_size", 8)

    # Build datasets
    train_ds = KneeOADataset(
        root_dir=data_cfg.get("train_dir", "data/raw/train"),
        transform=get_train_transforms(cfg),
        use_clahe=use_clahe,
        clahe_clip_limit=clahe_clip,
        clahe_tile_grid_size=clahe_tile,
    )
    val_ds = KneeOADataset(
        root_dir=data_cfg.get("val_dir", "data/raw/val"),
        transform=get_val_transforms(cfg),
        use_clahe=use_clahe,
        clahe_clip_limit=clahe_clip,
        clahe_tile_grid_size=clahe_tile,
    )
    test_ds = KneeOADataset(
        root_dir=data_cfg.get("test_dir", "data/raw/test"),
        transform=get_val_transforms(cfg),
        use_clahe=use_clahe,
        clahe_clip_limit=clahe_clip,
        clahe_tile_grid_size=clahe_tile,
    )

    # Sampler: 'none' = plain shuffle (default for baselines),
    #          'weighted' = oversample rare classes
    sampler_name = sampler_cfg.get("name", "none")
    train_sampler = None
    train_shuffle = True

    if sampler_name == "weighted":
        sampler_weights = train_ds.get_sampler_weights()
        train_sampler = WeightedRandomSampler(
            weights=sampler_weights,
            num_samples=len(train_ds),
            replacement=True,
        )
        train_shuffle = False  # sampler and shuffle are mutually exclusive

    # Build DataLoaders
    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=train_sampler,
            shuffle=train_shuffle if train_sampler is None else False,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=persistent,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=persistent,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=persistent,
        ),
    }

    return loaders

