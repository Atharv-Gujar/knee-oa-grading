"""Sequential multi-config training runner.

Runs a list of YAML configs one after another on a single GPU.
Auto-resumes each run from its last.pt if present.

Usage:
  python scripts/runner.py configs/baselines/resnet50_base_s42.yaml configs/baselines/resnet50_clahe_s42.yaml
  python scripts/runner.py configs/baselines/*.yaml --smoke-test
  python scripts/runner.py configs/baselines/*.yaml --stop-on-failure

Environment variables to set before calling:
  WANDB_MODE=disabled
  PYTHONUTF8=1
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
PYTHON = str(Path(sys.executable))


def get_run_tag(config_path: Path, smoke_test: bool = False) -> str:
    """Derive run_tag the same way train.py does."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    tag = cfg.get("run_tag")
    if not tag:
        model = cfg["model"]["name"]
        variant = cfg.get("variant", "base")
        seed = cfg.get("training", {}).get("seed", 42)
        tag = f"{model}_{variant}_s{seed}"
    if smoke_test:
        tag += "_smoke"
    return tag


def is_already_done(run_tag: str) -> bool:
    """Return True if metrics.json already exists for this run tag."""
    return (RUNS_DIR / run_tag / "metrics.json").exists()


def run_config(config_path: Path, smoke_test: bool = False) -> bool:
    """Run a single config. Returns True on success."""
    run_tag = get_run_tag(config_path, smoke_test)

    if is_already_done(run_tag) and not smoke_test:
        print(f"  [runner] SKIP  {run_tag}  (metrics.json already exists)\n")
        return True

    last_pt = RUNS_DIR / run_tag / "last.pt"
    cmd = [PYTHON, "-m", "src.train", "--config", str(config_path)]
    if smoke_test:
        cmd.append("--smoke-test")
    if last_pt.exists():
        cmd.append("--resume")
        print(f"  [runner] Resuming {run_tag} from last.pt")
    else:
        print(f"  [runner] Starting {run_tag}")

    env = os.environ.copy()
    env.setdefault("WANDB_MODE", "disabled")
    env.setdefault("PYTHONUTF8", "1")
    root_str = str(PROJECT_ROOT)
    pythonpath = env.get("PYTHONPATH", "")
    if root_str not in pythonpath:
        env["PYTHONPATH"] = root_str + (os.pathsep + pythonpath if pythonpath else "")

    start = time.time()
    result = subprocess.run(cmd, env=env, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - start

    if result.returncode == 0:
        print(f"  [runner] DONE   {run_tag}  ({elapsed / 60:.1f} min)\n")
        return True
    else:
        print(f"  [runner] FAILED {run_tag}  (exit {result.returncode}, {elapsed / 60:.1f} min)\n")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multiple training configs sequentially")
    parser.add_argument("configs", nargs="+", help="YAML config files to run in order")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Pass --smoke-test to every run")
    parser.add_argument("--stop-on-failure", action="store_true",
                        help="Abort the queue if any run fails")
    args = parser.parse_args()

    configs = [Path(c) for c in args.configs]
    for cfg_path in configs:
        if not cfg_path.exists():
            print(f"[runner] ERROR: config not found: {cfg_path}")
            sys.exit(1)

    total = len(configs)
    print(f"\n[runner] Queue: {total} config(s)  smoke={args.smoke_test}")
    for i, cfg_path in enumerate(configs, 1):
        tag = get_run_tag(cfg_path, args.smoke_test)
        done = " (already done)" if is_already_done(tag) else ""
        print(f"  [{i}/{total}] {tag}{done}")
    print()

    failures: list[str] = []
    for i, cfg_path in enumerate(configs, 1):
        tag = get_run_tag(cfg_path, args.smoke_test)
        print("=" * 60)
        print(f"[runner] [{i}/{total}] {tag}  ({cfg_path.name})")
        print("=" * 60)
        ok = run_config(cfg_path, smoke_test=args.smoke_test)
        if not ok:
            failures.append(tag)
            if args.stop_on_failure:
                print("[runner] Aborting queue (--stop-on-failure).")
                break

    print("\n[runner] ===== Summary =====")
    for cfg_path in configs:
        tag = get_run_tag(cfg_path, args.smoke_test)
        if tag in failures:
            status = "FAILED"
        elif is_already_done(tag):
            status = "OK    "
        else:
            status = "OK    "
        print(f"  {status}  {tag}")

    if failures:
        print(f"\n[runner] {len(failures)} run(s) failed.")
        sys.exit(1)
    else:
        print(f"\n[runner] All {total} run(s) completed successfully.")


if __name__ == "__main__":
    main()
