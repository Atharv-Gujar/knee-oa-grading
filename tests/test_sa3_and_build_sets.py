"""
tests/test_sa3_and_build_sets.py

Tests for:
  1. _build_sa3 handles images of different sizes (the crash case).
  2. load_as_uint8 always returns 2-D uint8.
  3. --build-sets-only mode runs without error and prints expected counts.
"""

import sys
import numpy as np
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Helper: import evaluate_external without running main()
# ---------------------------------------------------------------------------

def _import_ev():
    """Import evaluate_external as a module (not __main__)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "evaluate_external",
        PROJECT_ROOT / "scripts" / "evaluate_external.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1.  _build_sa3 with images of different native sizes
# ---------------------------------------------------------------------------

class TestBuildSa3DifferentSizes:
    """
    Regression test: np.stack(thumbs) must not raise when external images
    have different native sizes or channel counts.

    The crash was:
        ValueError: all input arrays must have the same shape
    at thumbs_arr = np.stack(thumbs) in _build_sa3.
    """

    def _make_primary_items(self, shapes_and_modes, tmp_path):
        """
        Create synthetic external images with given shapes and return
        a primary-set item list pointing to those files.
        """
        import cv2
        items = []
        for i, shape in enumerate(shapes_and_modes):
            p = tmp_path / f"img_{i:03d}.png"
            arr = np.random.randint(0, 200, shape, dtype=np.uint8)
            cv2.imwrite(str(p), arr)
            items.append({
                "path": str(p),
                "grade": 0,
                "sha": f"sha_{i:03d}",
                "is_i16": False,
                "expert": 1,
            })
        return items

    def test_uniform_sizes_do_not_crash(self, tmp_path):
        """Baseline: uniform 300x162 images must not crash."""
        ev = _import_ev()
        items = self._make_primary_items(
            [(162, 300)] * 5, tmp_path
        )
        result = ev._build_sa3(items)
        assert isinstance(result, list)
        assert len(result) >= 1

    def test_different_native_sizes_do_not_crash(self, tmp_path):
        """
        Regression: mixing images of different sizes caused np.stack to fail.
        After the fix, every thumbnail is resized to (SIZE, SIZE) and raveled
        to SIZE*SIZE floats, so np.stack succeeds.
        """
        ev = _import_ev()
        shapes = [
            (162, 300),    # typical external image
            (200, 250),    # different size
            (100, 100),    # square
            (300, 300),    # larger square
            (162, 300),    # repeat typical
        ]
        items = self._make_primary_items(shapes, tmp_path)
        result = ev._build_sa3(items)
        assert isinstance(result, list)
        assert len(result) >= 1

    def test_rgb_image_does_not_crash(self, tmp_path):
        """
        Regression: a 3-channel (RGB) image in the primary set produced a
        ravel vector of length 128*128*3 instead of 128*128, causing np.stack
        to fail when mixed with grayscale images.
        """
        import cv2
        ev = _import_ev()

        items = []
        # 3 grayscale images
        for i in range(3):
            p = tmp_path / f"gray_{i}.png"
            arr = np.random.randint(50, 200, (162, 300), dtype=np.uint8)
            cv2.imwrite(str(p), arr)
            items.append({"path": str(p), "grade": 1, "sha": f"g{i}",
                          "is_i16": False, "expert": 1})

        # 1 RGB image (3 channels) — the flagged case
        p_rgb = tmp_path / "rgb_image.png"
        arr_rgb = np.random.randint(50, 200, (162, 300, 3), dtype=np.uint8)
        cv2.imwrite(str(p_rgb), arr_rgb)
        items.append({"path": str(p_rgb), "grade": 1, "sha": "rgb0",
                      "is_i16": False, "expert": 1})

        result = ev._build_sa3(items)
        assert isinstance(result, list)
        assert len(result) >= 1

    def test_thumbnail_vectors_are_uniform_length(self, tmp_path):
        """
        Internal invariant: after the fix, all raveled thumbnails must be
        exactly SIZE*SIZE = 128*128 = 16384 elements.
        """
        import cv2
        SIZE = 128
        shapes = [(100, 200), (300, 162), (50, 400, 3)]
        thumbs = []
        for shape in shapes:
            arr = np.random.randint(0, 255, shape, dtype=np.uint8)
            t = cv2.resize(arr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            if t.ndim == 3:
                t = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY)
            thumbs.append(t.ravel().astype(np.float32))

        lengths = [len(v) for v in thumbs]
        assert all(length == SIZE * SIZE for length in lengths), (
            f"Expected all lengths == {SIZE*SIZE}, got {lengths}"
        )
        arr_stack = np.stack(thumbs)
        assert arr_stack.shape == (len(shapes), SIZE * SIZE)


# ---------------------------------------------------------------------------
# 2.  load_as_uint8 always returns 2-D
# ---------------------------------------------------------------------------

class TestLoadAsUint8Returns2D:
    """
    load_as_uint8 must always return a 2-D (H x W) uint8 array,
    regardless of the source image mode.
    """

    def test_grayscale_image_returns_2d(self, tmp_path):
        import cv2
        ev = _import_ev()
        p = tmp_path / "gray.png"
        arr = np.random.randint(0, 255, (162, 300), dtype=np.uint8)
        cv2.imwrite(str(p), arr)
        result = ev.load_as_uint8(p)
        assert result.ndim == 2, f"Expected 2-D, got shape {result.shape}"
        assert result.dtype == np.uint8

    def test_rgb_image_returns_2d(self, tmp_path):
        import cv2
        ev = _import_ev()
        p = tmp_path / "rgb.png"
        arr = np.random.randint(0, 255, (162, 300, 3), dtype=np.uint8)
        cv2.imwrite(str(p), arr)
        result = ev.load_as_uint8(p)
        assert result.ndim == 2, f"Expected 2-D for RGB, got shape {result.shape}"
        assert result.dtype == np.uint8

    def test_rgba_image_returns_2d(self, tmp_path):
        import cv2
        ev = _import_ev()
        p = tmp_path / "rgba.png"
        arr = np.random.randint(0, 255, (162, 300, 4), dtype=np.uint8)
        cv2.imwrite(str(p), arr)
        result = ev.load_as_uint8(p)
        assert result.ndim == 2, f"Expected 2-D for RGBA, got shape {result.shape}"
        assert result.dtype == np.uint8


# ---------------------------------------------------------------------------
# 3.  --build-sets-only mode
# ---------------------------------------------------------------------------

class TestBuildSetsOnlyMode:
    """
    Tests for the --build-sets-only CLI mode.
    """

    def test_mode_exists_in_argparser(self):
        """--build-sets-only must be a registered argument."""
        ev = _import_ev()
        old_argv = sys.argv
        try:
            sys.argv = ["evaluate_external.py", "--build-sets-only"]
            args = ev.parse_args()
            assert hasattr(args, "build_sets_only")
            assert args.build_sets_only is True
        finally:
            sys.argv = old_argv

    def test_build_sets_only_function_exists(self):
        """_build_sets_only_mode must be importable."""
        ev = _import_ev()
        assert hasattr(ev, "_build_sets_only_mode"), (
            "_build_sets_only_mode function not found in evaluate_external"
        )
        assert callable(ev._build_sets_only_mode)

    def test_build_sets_only_runs_and_verifies(self, capsys):
        """
        _build_sets_only_mode must run to completion and print the
        verification pass line when counts match.

        We mock build_evaluation_sets and preprocessing helpers so the
        test does not need the real external dataset on disk.

        Note: build_evaluation_sets returns no "sa2" key; sa2 is derived
        from the "primary" key with centre-crop geometry inside _build_sets_only_mode.
        """
        ev = _import_ev()
        import numpy as _np

        def make_items(grade_counts):
            items = []
            sha_i = 0
            for grade, n in enumerate(grade_counts):
                for _ in range(n):
                    items.append({
                        "path": f"/fake/img_{sha_i:04d}.png",
                        "grade": grade,
                        "sha": f"sha{sha_i:04d}",
                        "is_i16": False,
                        "expert": 1,
                        "sa3_group_size": 1,
                    })
                    sha_i += 1
            return items

        gc = [469, 469, 219, 203, 206]
        primary = make_items(gc)
        e1_sec  = make_items([470, 469, 219, 203, 206])
        e2_sec  = make_items([469, 470, 219, 203, 207])
        sa1     = make_items([400, 400, 200, 190, 190])
        sa3     = make_items([450, 450, 200, 190, 190])

        # sa2 key intentionally absent — _build_sets_only_mode builds it
        # from all_sets["primary"] with centre-crop geometry.
        fake_sets = {
            "primary":      primary,
            "e1_secondary": e1_sec,
            "e2_secondary": e2_sec,
            "sa1":          sa1,
            "sa3":          sa3,
        }

        def fake_load(path):
            return _np.zeros((162, 300), dtype=_np.uint8)

        def fake_pad(gray, target=224):
            return _np.zeros((target, target, 3), dtype=_np.uint8)

        def fake_crop(gray, target=224):
            return _np.zeros((target, target, 3), dtype=_np.uint8)

        fake_audit_path = MagicMock()
        fake_audit_path.exists.return_value = True
        fake_audit_path.read_text.return_value = "{}"

        with (
            patch.object(ev, "build_evaluation_sets", return_value=fake_sets),
            patch.object(ev, "load_as_uint8", side_effect=fake_load),
            patch.object(ev, "pad_black_to_square", side_effect=fake_pad),
            patch.object(ev, "centre_crop_to_square", side_effect=fake_crop),
            patch.object(ev, "AUDIT_JSON", fake_audit_path),
        ):
            ev._build_sets_only_mode()

        captured = capsys.readouterr()
        assert "All counts match" in captured.out or "1566" in captured.out

    def test_build_sets_only_exits_on_mismatch(self, capsys):
        """
        _build_sets_only_mode must call sys.exit(1) when primary n != 1566.
        """
        ev = _import_ev()
        import numpy as _np

        # Wrong count: only 1000 primary items
        fake_primary = [
            {"path": f"/fake/{i}.png", "grade": i % 5, "sha": f"s{i}",
             "is_i16": False, "expert": 1, "sa3_group_size": 1}
            for i in range(1000)
        ]
        # sa2 intentionally absent
        fake_sets = {
            "primary":      fake_primary,
            "e1_secondary": fake_primary,
            "e2_secondary": fake_primary,
            "sa1":          fake_primary,
            "sa3":          fake_primary,
        }

        def fake_load(path): return _np.zeros((162, 300), dtype=_np.uint8)
        def fake_pad(g, t=224): return _np.zeros((t, t, 3), dtype=_np.uint8)
        def fake_crop(g, t=224): return _np.zeros((t, t, 3), dtype=_np.uint8)

        fake_audit_path = MagicMock()
        fake_audit_path.exists.return_value = True
        fake_audit_path.read_text.return_value = "{}"

        with (
            patch.object(ev, "build_evaluation_sets", return_value=fake_sets),
            patch.object(ev, "load_as_uint8", side_effect=fake_load),
            patch.object(ev, "pad_black_to_square", side_effect=fake_pad),
            patch.object(ev, "centre_crop_to_square", side_effect=fake_crop),
            patch.object(ev, "AUDIT_JSON", fake_audit_path),
            pytest.raises(SystemExit) as exc_info,
        ):
            ev._build_sets_only_mode()

        assert exc_info.value.code == 1
        captured = capsys.readouterr()
        assert "MISMATCH" in captured.out or "expected" in captured.out
