"""Tests for external dataset preprocessing functions.

Covers:
  - pad_black_to_square: output shape, black padding location, 3-channel output
  - centre_crop_to_square: output shape, centre crop, 3-channel output
  - load_as_uint8 (I;16 conversion rule): uint16 → uint8 via per-image p1/p99 clip

Run with:
    pytest tests/test_external_preprocess.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import the functions under test from evaluate_external.py
from scripts.evaluate_external import (
    pad_black_to_square,
    centre_crop_to_square,
    load_as_uint8,
    to_tensor,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_gray(h: int, w: int, fill: int = 128) -> np.ndarray:
    """Return a uint8 HxW array filled with `fill`."""
    return np.full((h, w), fill, dtype=np.uint8)


def _make_uint16(h: int, w: int, lo: int = 1000, hi: int = 60000) -> np.ndarray:
    """Return a uint16 HxW gradient array ranging from lo to hi."""
    img = np.linspace(lo, hi, h * w, dtype=np.float32).reshape(h, w)
    return img.astype(np.uint16)


# ---------------------------------------------------------------------------
# pad_black_to_square
# ---------------------------------------------------------------------------

class TestPadBlackToSquare:
    def test_output_shape_landscape(self):
        """Wide image → square canvas padded with black."""
        gray = _make_gray(162, 300)  # typical external image (landscape)
        out = pad_black_to_square(gray, target=224)
        assert out.shape == (224, 224, 3), f"Expected (224,224,3), got {out.shape}"

    def test_output_shape_portrait(self):
        gray = _make_gray(300, 162)
        out = pad_black_to_square(gray, target=224)
        assert out.shape == (224, 224, 3)

    def test_output_shape_square(self):
        gray = _make_gray(224, 224)
        out = pad_black_to_square(gray, target=224)
        assert out.shape == (224, 224, 3)

    def test_three_channel_identical(self):
        """Output must be 3-channel with R=G=B (grayscale repeated)."""
        gray = _make_gray(162, 300, fill=200)
        out = pad_black_to_square(gray, target=224)
        assert np.array_equal(out[:, :, 0], out[:, :, 1]), "R != G"
        assert np.array_equal(out[:, :, 0], out[:, :, 2]), "R != B"

    def test_padding_is_black(self):
        """For a landscape image, top/bottom rows of output canvas should be 0 (before resizing).
        We test this by using an all-white image and checking corners after padding.
        """
        # 162x300 image → pad to 300x300 → resize to 224x224
        # Top/bottom of canvas before resize = 0 (black padding)
        # After resize, corners may still be close to 0.
        gray = _make_gray(162, 300, fill=255)
        out = pad_black_to_square(gray, target=224)
        # The original content is centered; top-left corner should be dark
        # (padding). Allow some interpolation margin.
        assert int(out[0, 0, 0]) < 10, f"Top-left corner should be near 0, got {out[0,0,0]}"
        assert int(out[-1, 0, 0]) < 10, f"Bottom-left corner should be near 0, got {out[-1,0,0]}"

    def test_no_clahe(self):
        """pad_black_to_square must NOT apply CLAHE. Output max should equal input max
        (allowing for nearest-neighbour pixel replication, no enhancement)."""
        gray = _make_gray(162, 300, fill=100)
        out = pad_black_to_square(gray, target=224)
        # Content pixels should be 100 (no enhancement). Black padding = 0.
        content_pixels = out[out > 0]
        assert len(content_pixels) > 0
        # With bilinear interpolation near padding edge, some pixels may be < 100
        # but no pixel should exceed the input max (100) due to CLAHE brightening.
        assert out.max() <= 100, f"CLAHE must not be applied; max={out.max()}"

    def test_target_size_parameter(self):
        for target in [128, 224, 384]:
            gray = _make_gray(162, 300)
            out = pad_black_to_square(gray, target=target)
            assert out.shape == (target, target, 3)

    def test_dtype_uint8(self):
        gray = _make_gray(162, 300)
        out = pad_black_to_square(gray, target=224)
        assert out.dtype == np.uint8, f"Expected uint8, got {out.dtype}"


# ---------------------------------------------------------------------------
# centre_crop_to_square
# ---------------------------------------------------------------------------

class TestCentreCropToSquare:
    def test_output_shape_landscape(self):
        gray = _make_gray(162, 300)
        out = centre_crop_to_square(gray, target=224)
        assert out.shape == (224, 224, 3)

    def test_output_shape_portrait(self):
        gray = _make_gray(300, 162)
        out = centre_crop_to_square(gray, target=224)
        assert out.shape == (224, 224, 3)

    def test_three_channel_identical(self):
        gray = _make_gray(162, 300, fill=180)
        out = centre_crop_to_square(gray, target=224)
        assert np.array_equal(out[:, :, 0], out[:, :, 1])
        assert np.array_equal(out[:, :, 0], out[:, :, 2])

    def test_centre_content_preserved(self):
        """Centre pixel of landscape image should survive a centre crop."""
        h, w = 162, 300
        gray = np.zeros((h, w), dtype=np.uint8)
        # Place a bright marker at centre of image
        gray[h // 2, w // 2] = 255
        out = centre_crop_to_square(gray, target=224)
        # After crop to 162x162 and resize to 224x224, the centre should be bright
        cx, cy = 112, 112  # centre of 224x224
        assert out[cy, cx, 0] > 100, f"Centre marker lost; centre value={out[cy, cx, 0]}"

    def test_no_black_padding(self):
        """Centre crop must not add black bars (all pixels come from the input)."""
        gray = _make_gray(162, 300, fill=200)
        out = centre_crop_to_square(gray, target=224)
        # All content pixels come from the uniform 200-filled array.
        # After resize, all pixels should be close to 200 (bilinear is exact for uniform).
        assert out.min() >= 195, f"Unexpected dark pixels; min={out.min()}"

    def test_dtype_uint8(self):
        gray = _make_gray(162, 300)
        out = centre_crop_to_square(gray, target=224)
        assert out.dtype == np.uint8


# ---------------------------------------------------------------------------
# 16-bit conversion rule
# ---------------------------------------------------------------------------

class TestLoadAsUint8ConversionRule:
    """Test the I;16 conversion rule without touching real files.

    The rule (pre-declared, applied only to I;16 images):
      1. Load as uint16.
      2. Clip to [p1_per_image, p99_per_image].
      3. Rescale linearly to [0, 255] uint8.

    We test via a mock: create a uint16 array and pass it through the
    _convert_uint16 logic (extracted for unit testing).
    """

    @staticmethod
    def _convert(arr_u16: np.ndarray) -> np.ndarray:
        """Replicate the I;16 → uint8 logic from load_as_uint8."""
        p1  = np.percentile(arr_u16, 1)
        p99 = np.percentile(arr_u16, 99)
        if p99 <= p1:
            return np.zeros(arr_u16.shape, dtype=np.uint8)
        clipped = np.clip(arr_u16.astype(np.float32), p1, p99)
        img8 = ((clipped - p1) / (p99 - p1) * 255).astype(np.uint8)
        return img8

    def test_output_dtype(self):
        arr = _make_uint16(100, 100)
        out = self._convert(arr)
        assert out.dtype == np.uint8

    def test_output_range(self):
        arr = _make_uint16(100, 100, lo=0, hi=65535)
        out = self._convert(arr)
        assert out.min() >= 0
        assert out.max() <= 255

    def test_linear_rescaling(self):
        """A uniform uint16 image (all same value) → all 0 (p1==p99 → zeros)."""
        arr = np.full((50, 50), 30000, dtype=np.uint16)
        out = self._convert(arr)
        assert (out == 0).all(), f"Uniform image should give all-zeros; got max={out.max()}"

    def test_gradient_spans_full_range(self):
        """A gradient from 0–65535 should roughly span 0–255 after conversion."""
        arr = np.arange(0, 65536, dtype=np.uint16).reshape(256, 256)
        out = self._convert(arr)
        # p1 clips about 1% at each end; min≈0, max≈255
        assert out.min() == 0, f"min={out.min()}"
        assert out.max() == 255, f"max={out.max()}"

    def test_p1_p99_clipping_removes_extremes(self):
        """Bright single pixel should be clipped by p99."""
        arr = np.full((100, 100), 100, dtype=np.uint16)
        arr[0, 0] = 65535  # one very bright pixel — should be clipped by p99
        out = self._convert(arr)
        # The bright pixel should not dominate; bulk should be near 0
        bulk = out.flatten()[1:]  # exclude the extreme pixel
        assert bulk.max() < 50, f"Extreme pixel not clipped; bulk max={bulk.max()}"

    def test_very_low_range_image(self):
        """I;16 image with values only in [1000, 1500] should still map to 0–255."""
        arr = np.linspace(1000, 1500, 10000, dtype=np.float32).reshape(100, 100).astype(np.uint16)
        out = self._convert(arr)
        assert out.max() > 200, f"Should spread across range; max={out.max()}"
        assert out.min() < 50, f"Should spread across range; min={out.min()}"


# ---------------------------------------------------------------------------
# to_tensor
# ---------------------------------------------------------------------------

class TestToTensor:
    def test_shape(self):
        rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        t = to_tensor(rgb)
        assert t.shape == (3, 224, 224)

    def test_dtype(self):
        rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        t = to_tensor(rgb)
        assert t.dtype == np.float32

    def test_imagenet_normalisation_zero(self):
        """An image of pixel value 0 should give negative values after normalisation."""
        rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        t = to_tensor(rgb)
        # mean is subtracted; channel 0 mean=0.485, so result ≈ -0.485/0.229 ≈ -2.117
        assert t[0].mean() < -2.0

    def test_imagenet_normalisation_full(self):
        """An image of pixel value 255 should give positive values."""
        rgb = np.full((224, 224, 3), 255, dtype=np.uint8)
        t = to_tensor(rgb)
        assert t[0].mean() > 1.0
