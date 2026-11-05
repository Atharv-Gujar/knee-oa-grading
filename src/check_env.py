"""Environment checker for knee OA detection project.

Run this script to verify that your GPU, PyTorch, and all
dependencies are correctly installed and working.

Usage:
    python -m src.check_env
"""

from __future__ import annotations

import platform
import sys


def check_python() -> None:
    """Print Python version info."""
    print(f"Python:    {platform.python_version()}")
    print(f"Platform:  {platform.platform()}")


def check_pytorch() -> bool:
    """Check PyTorch installation and CUDA availability.

    Returns:
        True if CUDA is available.
    """
    try:
        import torch
    except ImportError:
        print("PyTorch:   NOT INSTALLED")
        return False

    print(f"PyTorch:   {torch.__version__}")
    print(f"CUDA built-in version: {torch.version.cuda or 'None (CPU-only build)'}")
    print(f"cuDNN:     {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'N/A'}")

    if not torch.cuda.is_available():
        print("CUDA:      NOT AVAILABLE")
        print("           -> You have a CPU-only PyTorch build.")
        print("           -> Reinstall with CUDA support (see report).")
        return False

    gpu_count = torch.cuda.device_count()
    print(f"CUDA:      AVAILABLE ({gpu_count} device(s))")
    for i in range(gpu_count):
        name = torch.cuda.get_device_name(i)
        mem = torch.cuda.get_device_properties(i).total_mem / (1024 ** 3)
        cap = torch.cuda.get_device_capability(i)
        print(f"  GPU {i}:  {name}")
        print(f"           Memory: {mem:.1f} GB")
        print(f"           Compute capability: {cap[0]}.{cap[1]}")

    # Quick functionality test
    print("\nQuick GPU test...")
    try:
        x = torch.randn(100, 100, device="cuda")
        y = torch.matmul(x, x.T)
        result = y.sum().item()
        print(f"  Matrix multiply on GPU: OK (result={result:.2f})")
    except Exception as e:
        print(f"  Matrix multiply on GPU: FAILED ({e})")
        return False

    # AMP test
    print("\nAMP (mixed precision) test...")
    try:
        with torch.autocast(device_type="cuda"):
            a = torch.randn(64, 64, device="cuda")
            b = torch.matmul(a, a.T)
        print(f"  AMP autocast: OK")
    except Exception as e:
        print(f"  AMP autocast: FAILED ({e})")

    return True


def check_dependencies() -> None:
    """Check that all required packages are importable."""
    packages = {
        "timm": "timm",
        "albumentations": "albumentations",
        "cv2": "opencv-python",
        "numpy": "numpy",
        "pandas": "pandas",
        "sklearn": "scikit-learn",
        "yaml": "pyyaml",
        "wandb": "wandb",
    }

    print("\nDependencies:")
    for import_name, pip_name in packages.items():
        try:
            mod = __import__(import_name)
            ver = getattr(mod, "__version__", "?")
            print(f"  {pip_name:<20s} {ver}")
        except ImportError:
            print(f"  {pip_name:<20s} NOT INSTALLED")


def check_vram_estimate() -> None:
    """Estimate if models will fit in VRAM at different batch sizes."""
    try:
        import torch
    except ImportError:
        return

    if not torch.cuda.is_available():
        return

    total_mem = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
    print(f"\nVRAM planning (total: {total_mem:.1f} GB):")
    print(f"  ResNet-50 at bs=16 + AMP:    ~1.5 GB -> should fit")
    print(f"  ResNet-50 at bs=32 + AMP:    ~2.5 GB -> should fit")
    print(f"  DenseNet-121 at bs=16 + AMP: ~1.5 GB -> should fit")
    print(f"  DenseNet-121 at bs=32 + AMP: ~2.5 GB -> should fit")
    print(f"  EfficientNet-B0 at bs=16:    ~1.2 GB -> should fit")
    print(f"  EfficientNet-B0 at bs=32:    ~2.0 GB -> should fit")
    if total_mem < 5:
        print(f"  WARNING: With {total_mem:.1f} GB VRAM, batch_size=32 may be tight.")
        print(f"           Use batch_size=16 and AMP=True as defaults.")


def main() -> None:
    """Run all checks."""
    print("=" * 55)
    print("Knee OA Detection - Environment Check")
    print("=" * 55)

    check_python()
    print()

    gpu_ok = check_pytorch()
    check_dependencies()
    check_vram_estimate()

    print()
    print("=" * 55)
    if gpu_ok:
        print("STATUS: GPU is ready for training!")
    else:
        print("STATUS: GPU NOT available. Fix PyTorch install.")
    print("=" * 55)


if __name__ == "__main__":
    main()
