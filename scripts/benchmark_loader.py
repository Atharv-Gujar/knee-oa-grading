"""Measure epoch wall time and data-loading vs GPU time.

Tests persistent_workers=False vs True with num_workers=2, batch_size=32.
Reports total epoch time, data-loading time and GPU compute time separately.
Only 2 epochs per setting to keep this fast (no gradient steps — inference only
would not reflect training time, so we do real training steps).

Usage:
  python scripts/benchmark_loader.py --config configs/baselines/resnet50_base_s42.yaml
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

import sys
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import KneeOADataset, get_train_transforms, get_val_transforms
from src.losses import create_loss
from src.models import create_model
from src.seed import set_seed
from torch.utils.data import DataLoader


def time_epoch(loader: DataLoader, model: nn.Module, criterion: nn.Module,
               optimizer, device, scaler, amp_enabled: bool) -> dict:
    """Train one epoch and return timing breakdown."""
    model.train()
    total_time = 0.0
    data_time = 0.0
    gpu_time = 0.0

    t_start = time.perf_counter()
    t_data = time.perf_counter()

    for batch in loader:
        data_elapsed = time.perf_counter() - t_data
        data_time += data_elapsed

        t_gpu = time.perf_counter()
        images = batch["image"].to(device, non_blocking=True)
        labels = torch.as_tensor(batch["label"], dtype=torch.long).to(device, non_blocking=True)
        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_time += time.perf_counter() - t_gpu

        t_data = time.perf_counter()

    total_time = time.perf_counter() - t_start
    return {
        "total_s": round(total_time, 2),
        "data_s": round(data_time, 2),
        "gpu_s": round(gpu_time, 2),
        "batches": len(loader),
    }


def run_setting(cfg: dict, persistent: bool, n_epochs: int = 2) -> list[dict]:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = cfg.get("training", {}).get("amp", True) and device.type == "cuda"

    data_cfg = cfg.get("data", {})
    preproc = cfg.get("preprocessing", {})
    bs = cfg.get("training", {}).get("batch_size", 32)

    train_ds = KneeOADataset(
        root_dir=data_cfg.get("train_dir", "data/raw/train"),
        transform=get_train_transforms(cfg),
        use_clahe=preproc.get("use_clahe", False),
    )
    loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True,
        num_workers=data_cfg.get("num_workers", 2),
        pin_memory=True, drop_last=True,
        persistent_workers=persistent,
    )

    model = create_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = create_loss(cfg).to(device)
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    results = []
    for ep in range(n_epochs):
        t = time_epoch(loader, model, criterion, optimizer, device, scaler, amp_enabled)
        results.append(t)
        label = "persistent" if persistent else "non-persistent"
        print(f"  [{label}] epoch {ep+1}: total={t['total_s']}s  "
              f"data={t['data_s']}s  gpu={t['gpu_s']}s")

    if persistent and hasattr(loader, '_iterator') and loader._iterator is not None:
        loader._iterator._shutdown_workers()

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baselines/resnet50_base_s42.yaml")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    print(f"Config: {args.config}  |  batch={cfg['training']['batch_size']}"
          f"  |  num_workers={cfg['data']['num_workers']}  |  epochs={args.epochs}\n")

    print("--- persistent_workers=False ---")
    r_false = run_setting(cfg, persistent=False, n_epochs=args.epochs)

    print("\n--- persistent_workers=True ---")
    r_true = run_setting(cfg, persistent=True, n_epochs=args.epochs)

    # Summary (skip epoch 1 warmup, use epoch 2 as representative)
    idx = min(1, args.epochs - 1)
    f = r_false[idx]
    t = r_true[idx]
    print(f"\n{'='*55}")
    print(f"Summary (epoch {idx+1}, warmup excluded):")
    print(f"  persistent=False : total={f['total_s']}s  "
          f"data={f['data_s']}s ({100*f['data_s']/f['total_s']:.0f}%)  "
          f"gpu={f['gpu_s']}s ({100*f['gpu_s']/f['total_s']:.0f}%)")
    print(f"  persistent=True  : total={t['total_s']}s  "
          f"data={t['data_s']}s ({100*t['data_s']/t['total_s']:.0f}%)  "
          f"gpu={t['gpu_s']}s ({100*t['gpu_s']/t['total_s']:.0f}%)")
    speedup = f['total_s'] / t['total_s'] if t['total_s'] > 0 else 1
    print(f"  Speedup: {speedup:.2f}x  (persistent saves "
          f"{f['total_s'] - t['total_s']:.1f}s/epoch)")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()

