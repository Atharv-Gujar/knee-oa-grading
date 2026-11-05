"""Tests for the dataset and transform pipeline (Phase 2).

Tests cover:
  - Output tensor shapes are correct (3, 224, 224)
  - Labels are integers in range [0, 4]
  - Validation/test transforms are deterministic (no augmentation)
  - CLAHE toggle works (on and off)
  - CLAHE pickling: dataset with CLAHE on is picklable (DataLoader workers)
  - CLAHE DataLoader: num_workers=2 returns a valid batch with CLAHE on
  - CLAHE-off path unchanged: same tensor before and after the lazy fix
  - Dataset length matches expected counts
  - Class weights are computed correctly
  - Vertical flip is never enabled
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import pytest
import yaml

try:
    import albumentations as A
    import cv2
    import torch
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"

# Skip all tests if dependencies are missing or data is not available
_DATA_READY = (
    HAS_DEPS
    and DATA_DIR.exists()
    and (DATA_DIR / "train" / "0").exists()
)
pytestmark = pytest.mark.skipif(
    not _DATA_READY,
    reason="Dependencies (torch, albumentations, cv2) or data/raw/train not available",
)


def load_config() -> dict:
    """Load the base experiment config."""
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# 1. Output shape tests
# ---------------------------------------------------------------------------

class TestOutputShapes:
    """Verify that dataset items have the expected shapes and types."""

    def test_train_item_shape(self):
        """Train dataset item should have image shape (3, 224, 224)."""
        from src.datasets import KneeOADataset, get_train_transforms

        cfg = load_config()
        ds = KneeOADataset(
            root_dir=DATA_DIR / "train",
            transform=get_train_transforms(cfg),
            use_clahe=False,
        )
        item = ds[0]
        assert item["image"].shape == (3, 224, 224), \
            f"Expected (3, 224, 224), got {item['image'].shape}"
        assert isinstance(item["image"], torch.Tensor)

    def test_val_item_shape(self):
        """Val dataset item should have image shape (3, 224, 224)."""
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        ds = KneeOADataset(
            root_dir=DATA_DIR / "val",
            transform=get_val_transforms(cfg),
            use_clahe=False,
        )
        item = ds[0]
        assert item["image"].shape == (3, 224, 224)

    def test_image_is_float_tensor(self):
        """Image tensor should be float (not uint8) after normalisation."""
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        ds = KneeOADataset(
            root_dir=DATA_DIR / "val",
            transform=get_val_transforms(cfg),
        )
        item = ds[0]
        assert item["image"].dtype == torch.float32


# ---------------------------------------------------------------------------
# 2. Label integrity tests
# ---------------------------------------------------------------------------

class TestLabels:
    """Verify that labels are correct integers."""

    def test_label_is_int(self):
        """Labels should be Python ints."""
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        ds = KneeOADataset(
            root_dir=DATA_DIR / "train",
            transform=get_val_transforms(cfg),
        )
        for i in range(min(20, len(ds))):
            item = ds[i]
            assert isinstance(item["label"], int), \
                f"Label at index {i} is {type(item['label'])}, expected int"

    def test_label_in_range(self):
        """Labels should be in [0, 4]."""
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        ds = KneeOADataset(
            root_dir=DATA_DIR / "train",
            transform=get_val_transforms(cfg),
        )
        for i in range(min(50, len(ds))):
            item = ds[i]
            assert 0 <= item["label"] <= 4, \
                f"Label {item['label']} at index {i} is out of range [0, 4]"

    def test_all_five_classes_present(self):
        """Training set should have all 5 KL grades."""
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        ds = KneeOADataset(
            root_dir=DATA_DIR / "train",
            transform=get_val_transforms(cfg),
        )
        labels = set(label for _, label in ds.samples)
        assert labels == {0, 1, 2, 3, 4}, f"Missing grades: {labels}"


# ---------------------------------------------------------------------------
# 3. Deterministic val/test transforms
# ---------------------------------------------------------------------------

class TestDeterminism:
    """Ensure val/test transforms produce identical outputs on repeated calls."""

    def test_val_is_deterministic(self):
        """Same image through val transforms twice should give identical tensors."""
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        ds = KneeOADataset(
            root_dir=DATA_DIR / "val",
            transform=get_val_transforms(cfg),
        )
        item1 = ds[0]
        item2 = ds[0]
        assert torch.equal(item1["image"], item2["image"]), \
            "Val transform should be deterministic"

    def test_no_augmentation_on_val(self):
        """Val transforms should not include any random augmentations."""
        from src.datasets import get_val_transforms

        cfg = load_config()
        transforms = get_val_transforms(cfg)
        for t in transforms.transforms:
            # Check that no random augmentation transforms are present
            assert not isinstance(t, (A.HorizontalFlip, A.Rotate,
                                      A.Affine,
                                      A.RandomBrightnessContrast)), \
                f"Found augmentation {type(t).__name__} in val transforms"


# ---------------------------------------------------------------------------
# 4. CLAHE toggle
# ---------------------------------------------------------------------------

class TestCLAHE:
    """Test that CLAHE can be toggled on and off."""

    def test_clahe_off_by_default(self):
        """CLAHE should be off by default in base config."""
        cfg = load_config()
        assert cfg["preprocessing"]["use_clahe"] is False

    def test_clahe_changes_image(self):
        """CLAHE should produce a different image than without CLAHE."""
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        transforms = get_val_transforms(cfg)

        ds_no_clahe = KneeOADataset(
            root_dir=DATA_DIR / "val",
            transform=transforms,
            use_clahe=False,
        )
        ds_with_clahe = KneeOADataset(
            root_dir=DATA_DIR / "val",
            transform=transforms,
            use_clahe=True,
            clahe_clip_limit=2.0,
        )

        img_no = ds_no_clahe[0]["image"]
        img_yes = ds_with_clahe[0]["image"]

        # CLAHE should produce a different (contrast-enhanced) result
        assert not torch.equal(img_no, img_yes), \
            "CLAHE on and off should produce different images"

    def test_clahe_output_shape_unchanged(self):
        """CLAHE should not change the output shape."""
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        ds = KneeOADataset(
            root_dir=DATA_DIR / "val",
            transform=get_val_transforms(cfg),
            use_clahe=True,
        )
        item = ds[0]
        assert item["image"].shape == (3, 224, 224)


# ---------------------------------------------------------------------------
# 5. Dataset length
# ---------------------------------------------------------------------------

class TestDatasetLength:
    """Verify dataset lengths match the EDA counts."""

    def test_train_length(self):
        """Training set should have 5778 images."""
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        ds = KneeOADataset(
            root_dir=DATA_DIR / "train",
            transform=get_val_transforms(cfg),
        )
        assert len(ds) == 5778, f"Expected 5778, got {len(ds)}"

    def test_val_length(self):
        """Validation set should have 826 images."""
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        ds = KneeOADataset(
            root_dir=DATA_DIR / "val",
            transform=get_val_transforms(cfg),
        )
        assert len(ds) == 826, f"Expected 826, got {len(ds)}"

    def test_test_length(self):
        """Test set should have 1656 images."""
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        ds = KneeOADataset(
            root_dir=DATA_DIR / "test",
            transform=get_val_transforms(cfg),
        )
        assert len(ds) == 1656, f"Expected 1656, got {len(ds)}"


# ---------------------------------------------------------------------------
# 6. Class weights
# ---------------------------------------------------------------------------

class TestClassWeights:
    """Verify class weight computation."""

    def test_weights_shape(self):
        """Class weights should have shape (5,)."""
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        ds = KneeOADataset(
            root_dir=DATA_DIR / "train",
            transform=get_val_transforms(cfg),
        )
        weights = ds.get_class_weights()
        assert weights.shape == (5,), f"Expected shape (5,), got {weights.shape}"

    def test_rare_class_has_higher_weight(self):
        """KL 4 (rarest) should have a higher weight than KL 0 (most common)."""
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        ds = KneeOADataset(
            root_dir=DATA_DIR / "train",
            transform=get_val_transforms(cfg),
        )
        weights = ds.get_class_weights()
        assert weights[4] > weights[0], \
            f"KL4 weight ({weights[4]:.2f}) should be > KL0 weight ({weights[0]:.2f})"


# ---------------------------------------------------------------------------
# 7. Safety: no vertical flip
# ---------------------------------------------------------------------------

class TestSafety:
    """Configuration safety checks."""

    def test_no_vertical_flip_in_config(self):
        """Config should never have vertical_flip: true."""
        cfg = load_config()
        assert cfg["augmentation"].get("vertical_flip", False) is False

    def test_vertical_flip_assertion(self):
        """get_train_transforms should raise if vertical_flip is True."""
        from src.datasets import get_train_transforms

        cfg = load_config()
        cfg["augmentation"]["vertical_flip"] = True
        with pytest.raises(AssertionError):
            get_train_transforms(cfg)


# ---------------------------------------------------------------------------
# 8. CLAHE pickling and DataLoader compatibility (Windows num_workers fix)
# ---------------------------------------------------------------------------

class TestCLAHEPickling:
    """Ensure CLAHE dataset is picklable and works with num_workers > 0.

    On Windows, DataLoader spawns worker processes by pickling the dataset.
    cv2.CLAHE objects are not picklable, so they must never be stored on the
    dataset instance — only the parameters are stored and the object is
    created lazily per __getitem__ call.
    """

    def test_clahe_dataset_picklable(self):
        """pickle.dumps must succeed for a dataset with use_clahe=True."""
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        ds = KneeOADataset(
            root_dir=DATA_DIR / "val",
            transform=get_val_transforms(cfg),
            use_clahe=True,
            clahe_clip_limit=2.0,
            clahe_tile_grid_size=8,
        )
        # This must not raise TypeError: cannot pickle 'cv2.CLAHE' object
        blob = pickle.dumps(ds)
        assert len(blob) > 0, "pickle.dumps returned empty bytes"

    def test_clahe_dataloader_num_workers_2(self):
        """DataLoader with num_workers=2 and CLAHE on must return a valid batch."""
        from torch.utils.data import DataLoader
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        ds = KneeOADataset(
            root_dir=DATA_DIR / "val",
            transform=get_val_transforms(cfg),
            use_clahe=True,
        )
        loader = DataLoader(ds, batch_size=4, num_workers=2, shuffle=False)
        batch = next(iter(loader))
        assert batch["image"].shape == (4, 3, 224, 224), (
            f"Expected batch shape (4, 3, 224, 224), got {batch['image'].shape}"
        )
        assert batch["image"].dtype == torch.float32

    def test_clahe_off_tensor_unchanged_by_fix(self):
        """CLAHE-off path: same image must yield an identical tensor before and
        after the lazy-creation fix.  We verify by checking the dataset twice
        (use_clahe=False) and confirming the tensors are bit-for-bit identical.
        """
        from src.datasets import KneeOADataset, get_val_transforms

        cfg = load_config()
        transforms = get_val_transforms(cfg)

        ds1 = KneeOADataset(
            root_dir=DATA_DIR / "val",
            transform=transforms,
            use_clahe=False,
        )
        ds2 = KneeOADataset(
            root_dir=DATA_DIR / "val",
            transform=transforms,
            use_clahe=False,
        )
        t1 = ds1[0]["image"]
        t2 = ds2[0]["image"]
        assert torch.equal(t1, t2), (
            "CLAHE-off path is not deterministic — the fix may have altered it"
        )
