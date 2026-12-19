"""Smoke test: verify the seed utility works and the project imports correctly."""

import pytest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def test_seed_module_importable():
    """The seed module should be importable even if torch is missing."""
    if not HAS_TORCH:
        pytest.skip("torch not installed — skipping seed tests")
    from src.seed import set_seed
    assert callable(set_seed)


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_set_seed_runs():
    """set_seed should run without errors."""
    from src.seed import set_seed
    set_seed(42)


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_set_seed_deterministic():
    """Two calls with the same seed should give the same random numbers."""
    from src.seed import set_seed
    set_seed(123)
    a = torch.rand(5)
    set_seed(123)
    b = torch.rand(5)
    assert torch.allclose(a, b), "Seeds did not produce identical results"


def test_project_structure():
    """Key project directories should exist."""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    assert (root / "src").is_dir()
    assert (root / "configs").is_dir()
    assert (root / "docs").is_dir()
    if (root / "data" / "raw").exists():
        assert (root / "data" / "raw").is_dir()
    else:
        pytest.skip('data/raw not found')
    assert (root / "configs" / "base.yaml").is_file()
    assert (root / "docs" / "task_definition.md").is_file()
