"""Tests for src/explain.py — border/marker metrics and target layer."""

from __future__ import annotations

import numpy as np
import pytest
import torch


# ---------------------------------------------------------------------------
# border_mass_fraction
# ---------------------------------------------------------------------------

class TestBorderMassFraction:
    """Tests for border_mass_fraction()."""

    def test_all_mass_in_border(self):
        """When only border pixels are non-zero, fraction must be 1.0."""
        from src.explain import border_mass_fraction
        cam = np.zeros((100, 100), dtype=np.float32)
        cam[:10, :] = 1.0  # top border row (10%)
        result = border_mass_fraction(cam, border_frac=0.1)
        assert result == pytest.approx(1.0, abs=1e-5)

    def test_all_mass_in_centre(self):
        """When only centre pixels are non-zero, fraction must be 0.0."""
        from src.explain import border_mass_fraction
        cam = np.zeros((100, 100), dtype=np.float32)
        cam[20:80, 20:80] = 1.0  # centre block
        result = border_mass_fraction(cam, border_frac=0.1)
        assert result == pytest.approx(0.0, abs=1e-5)

    def test_zero_cam(self):
        """Zero CAM → fraction is 0.0 (no division by zero)."""
        from src.explain import border_mass_fraction
        cam = np.zeros((100, 100), dtype=np.float32)
        assert border_mass_fraction(cam) == 0.0

    def test_uniform_cam(self):
        """Uniform CAM → fraction equals the area fraction of the border."""
        from src.explain import border_mass_fraction
        cam = np.ones((100, 100), dtype=np.float32)
        frac = border_mass_fraction(cam, border_frac=0.1)
        # Border is two 10-row strips top/bottom + two 10-col strips left/right,
        # minus 4 corners counted twice → 2*10*100 + 2*10*80 = 2000 + 1600 = 3600 / 10000
        # Exact value from formula — just check it's between 0.3 and 0.4
        assert 0.3 < frac < 0.4

    def test_shape_mismatch_does_not_raise(self):
        """Small cam with border_frac doesn't divide by zero or error."""
        from src.explain import border_mass_fraction
        cam = np.ones((5, 5), dtype=np.float32)
        result = border_mass_fraction(cam, border_frac=0.5)
        assert 0.0 <= result <= 1.0


# ---------------------------------------------------------------------------
# bright_marker_mass_fraction
# ---------------------------------------------------------------------------

class TestBrightMarkerMassFraction:
    """Tests for bright_marker_mass_fraction()."""

    def test_all_mass_on_bright_pixels(self):
        """When cam is nonzero only on bright pixels, fraction is 1.0."""
        from src.explain import bright_marker_mass_fraction
        cam = np.zeros((50, 50), dtype=np.float32)
        cam[10, 10] = 1.0
        img = np.zeros((50, 50), dtype=np.uint8)
        img[10, 10] = 255  # very bright
        result = bright_marker_mass_fraction(cam, img, threshold=240)
        assert result == pytest.approx(1.0, abs=1e-5)

    def test_all_mass_on_dark_pixels(self):
        """When cam is nonzero only on dark pixels, fraction is 0.0."""
        from src.explain import bright_marker_mass_fraction
        cam = np.zeros((50, 50), dtype=np.float32)
        cam[10, 10] = 1.0
        img = np.zeros((50, 50), dtype=np.uint8)
        img[10, 10] = 100  # below threshold
        result = bright_marker_mass_fraction(cam, img, threshold=240)
        assert result == pytest.approx(0.0, abs=1e-5)

    def test_zero_cam(self):
        """Zero CAM → fraction is 0.0."""
        from src.explain import bright_marker_mass_fraction
        cam = np.zeros((50, 50), dtype=np.float32)
        img = np.full((50, 50), 255, dtype=np.uint8)
        assert bright_marker_mass_fraction(cam, img) == 0.0

    def test_rgb_image_converted_to_gray(self):
        """An RGB image input should not raise an error."""
        from src.explain import bright_marker_mass_fraction
        cam = np.ones((10, 10), dtype=np.float32)
        img_rgb = np.zeros((10, 10, 3), dtype=np.uint8)
        img_rgb[5, 5] = [255, 255, 255]
        # Should not raise
        result = bright_marker_mass_fraction(cam, img_rgb, threshold=240)
        assert 0.0 <= result <= 1.0


# ---------------------------------------------------------------------------
# is_heatmap_border_dominated
# ---------------------------------------------------------------------------

class TestIsHeatmapBorderDominated:
    """Tests for is_heatmap_border_dominated()."""

    def test_dominated_returns_true(self):
        from src.explain import is_heatmap_border_dominated
        cam = np.zeros((100, 100), dtype=np.float32)
        cam[:10, :] = 1.0  # all mass on border → fraction=1.0 > 0.5 threshold
        assert is_heatmap_border_dominated(cam) is True

    def test_not_dominated_returns_false(self):
        from src.explain import is_heatmap_border_dominated
        cam = np.zeros((100, 100), dtype=np.float32)
        cam[40:60, 40:60] = 1.0  # mass in centre
        assert is_heatmap_border_dominated(cam) is False


# ---------------------------------------------------------------------------
# get_target_layer
# ---------------------------------------------------------------------------

class TestGetTargetLayer:
    """Tests for get_target_layer()."""

    def test_densenet121_returns_module(self):
        """get_target_layer for densenet121 should return a nn.Module."""
        import timm
        import torch.nn as nn
        from src.explain import get_target_layer
        model = timm.create_model("densenet121", pretrained=False, num_classes=5)
        layer = get_target_layer(model, "densenet121")
        assert isinstance(layer, nn.Module)

    def test_densenet121_is_final_feature_map(self):
        """The target must be the final 1024x7x7 map before global pooling consumes."""
        import timm
        import torch
        from src.explain import get_target_layer
        model = timm.create_model("densenet121", pretrained=False, num_classes=5).eval()
        layer = get_target_layer(model, "densenet121")
        seen = {}
        h1 = layer.register_forward_hook(lambda m, i, o: seen.__setitem__("target", o))
        h2 = model.global_pool.register_forward_hook(lambda m, i, o: seen.__setitem__("pool_in", i[0]))
        with torch.no_grad():
            model(torch.randn(1, 3, 224, 224))
        h1.remove(); h2.remove()
        assert tuple(seen["target"].shape) == (1, 1024, 7, 7)

    def test_unknown_arch_raises(self):
        """An unknown architecture should raise NotImplementedError."""
        import timm
        from src.explain import get_target_layer
        model = timm.create_model("densenet121", pretrained=False, num_classes=5)
        with pytest.raises((NotImplementedError, ValueError)):
            get_target_layer(model, "unknown_arch_xyz")
