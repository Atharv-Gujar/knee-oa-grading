"""VRAM and timing benchmark for baseline models.

Measures peak VRAM (torch.cuda.max_memory_allocated) and wall-clock
seconds per epoch estimate for each model × batch-size combination.

Usage:
    python -m src.benchmark_vram

Output: a Markdown table printed to stdout + saved to outputs/benchmark_vram.md
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["resnet50", "densenet121", "efficientnet_b0"]
BATCH_SIZES = [16, 32]
N_TRAIN_MEASURE = 30   # batches used to measure train speed (after 5 warmup)
N_WARMUP = 5

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def load_base_cfg() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def benchmark_one(model_name: str, batch_size: int, device: torch.device) -> dict:
    """Run benchmark for one (model, batch_size) combo.

    Returns dict with:
        peak_vram_mb  : peak VRAM in MB during training (after warmup)
        train_s_epoch : estimated seconds for one full training epoch
        val_s_epoch   : measured seconds for one full val pass
        total_s_epoch : train_s_epoch + val_s_epoch
        oom           : True if OOM occurred
    """
    from src.datasets import KneeOADataset, get_train_transforms, get_val_transforms
    from src.models import create_model

    cfg = load_base_cfg()
    cfg["model"]["name"] = model_name
    cfg["training"]["batch_size"] = batch_size
    cfg["training"]["amp"] = True

    # Build datasets
    train_ds = KneeOADataset(
        root_dir=PROJECT_ROOT / "data" / "raw" / "train",
        transform=get_train_transforms(cfg),
        use_clahe=False,
    )
    val_ds = KneeOADataset(
        root_dir=PROJECT_ROOT / "data" / "raw" / "val",
        transform=get_val_transforms(cfg),
        use_clahe=False,
    )

    n_train_batches = len(train_ds) // batch_size   # drop_last=True equivalent
    n_val_batches   = (len(val_ds) + batch_size - 1) // batch_size

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True, drop_last=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True,
    )

    # Build model
    model = create_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    # --- Training benchmark ---
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    model.train()
    batch_times: list[float] = []
    oom = False

    try:
        for i, batch in enumerate(train_loader):
            if i >= N_WARMUP + N_TRAIN_MEASURE:
                break

            images = batch["image"].to(device)
            labels = torch.as_tensor(batch["label"], dtype=torch.long).to(device)

            t0 = time.perf_counter()
            optimizer.zero_grad()
            with torch.autocast("cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()

            if i >= N_WARMUP:
                batch_times.append(t1 - t0)

    except torch.cuda.OutOfMemoryError:
        oom = True
        torch.cuda.empty_cache()

    if oom or not batch_times:
        return {
            "model": model_name,
            "batch": batch_size,
            "peak_vram_mb": -1,
            "train_s_epoch": -1,
            "val_s_epoch": -1,
            "total_s_epoch": -1,
            "oom": True,
        }

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / 1e6
    avg_batch_s  = sum(batch_times) / len(batch_times)
    train_s_epoch = avg_batch_s * n_train_batches

    # --- Val benchmark (full pass) ---
    model.eval()
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            with torch.autocast("cuda"):
                _ = model(images)
    torch.cuda.synchronize(device)
    val_s_epoch = time.perf_counter() - t0

    # Cleanup
    del model, optimizer, train_loader, val_loader
    torch.cuda.empty_cache()

    return {
        "model": model_name,
        "batch": batch_size,
        "peak_vram_mb": round(peak_vram_mb),
        "train_s_epoch": round(train_s_epoch, 1),
        "val_s_epoch": round(val_s_epoch, 1),
        "total_s_epoch": round(train_s_epoch + val_s_epoch, 1),
        "oom": False,
    }


def main() -> None:
    if not torch.cuda.is_available():
        print("ERROR: No CUDA GPU available. Benchmark requires a GPU.")
        return

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1e6
    print(f"\nGPU: {gpu_name}  |  Total VRAM: {total_vram:.0f} MB")
    print(f"Dataset: 5,778 train / 826 val  |  AMP: ON  |  num_workers: 0")
    print(f"Warmup batches: {N_WARMUP}  |  Measured batches: {N_TRAIN_MEASURE}\n")

    rows: list[dict] = []
    for model_name in MODELS:
        for batch_size in BATCH_SIZES:
            print(f"  Benchmarking {model_name:20s}  batch={batch_size} ...", end="", flush=True)
            result = benchmark_one(model_name, batch_size, device)
            rows.append(result)
            if result["oom"]:
                print(" OOM")
            else:
                print(f" peak {result['peak_vram_mb']} MB  |  {result['total_s_epoch']}s/epoch")

    # Print table
    header = (
        f"\n{'Model':<22} {'Batch':>5}  {'Peak VRAM':>10}  "
        f"{'Train s/ep':>10}  {'Val s/ep':>8}  {'Total s/ep':>11}  {'Note'}"
    )
    sep = "-" * len(header)
    print(f"\n{header}")
    print(sep)

    lines = [header, sep]
    for r in rows:
        if r["oom"]:
            line = (
                f"{r['model']:<22} {r['batch']:>5}  "
                f"{'OOM':>10}  {'—':>10}  {'—':>8}  {'—':>11}  OOM (>4 GB)"
            )
        else:
            vram_str  = f"{r['peak_vram_mb']} MB"
            total_str = f"{r['total_s_epoch']}s"
            ep30_min  = round(r["total_s_epoch"] * 30 / 60, 1)
            line = (
                f"{r['model']:<22} {r['batch']:>5}  "
                f"{vram_str:>10}  "
                f"{r['train_s_epoch']:>10.1f}  "
                f"{r['val_s_epoch']:>8.1f}  "
                f"{total_str:>11}  "
                f"30 ep ~= {ep30_min} min"
            )
        print(line)
        lines.append(line)

    # Save markdown
    md_path = OUTPUT_DIR / "benchmark_vram.md"
    with open(md_path, "w") as f:
        f.write(f"# VRAM & Timing Benchmark\n\n")
        f.write(f"**GPU:** {gpu_name}  \n")
        f.write(f"**Total VRAM:** {total_vram:.0f} MB  \n")
        f.write(f"**AMP:** ON | **num_workers:** 0 | **Dataset:** 5,778 train / 826 val\n\n")
        f.write("| Model | Batch | Peak VRAM | Train s/ep | Val s/ep | Total s/ep | 30 ep est |\n")
        f.write("|-------|-------|-----------|-----------|---------|-----------|----------|\n")
        for r in rows:
            if r["oom"]:
                f.write(f"| {r['model']} | {r['batch']} | OOM | — | — | — | OOM |\n")
            else:
                ep30_min = round(r["total_s_epoch"] * 30 / 60, 1)
                f.write(
                    f"| {r['model']} | {r['batch']} "
                    f"| {r['peak_vram_mb']} MB "
                    f"| {r['train_s_epoch']:.1f} "
                    f"| {r['val_s_epoch']:.1f} "
                    f"| {r['total_s_epoch']:.1f} "
                    f"| {ep30_min} min |\n"
                )
    print(f"\n  Saved → {md_path}")


if __name__ == "__main__":
    main()

