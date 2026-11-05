"""Aggregate results from all completed runs into CSV and a markdown table.

Reads every outputs/runs/*/metrics.json and produces:
  outputs/results/baselines.csv        — one row per run
  outputs/results/baselines_summary.md — mean +/- std per (model, variant)

Usage:
  python scripts/aggregate_results.py
  python scripts/aggregate_results.py --runs-dir outputs/runs --out-dir outputs/results
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_all_metrics(runs_dir: Path) -> list[dict]:
    """Load every metrics.json from outputs/runs/*/."""
    rows = []
    for metrics_path in sorted(runs_dir.glob("*/metrics.json")):
        try:
            with open(metrics_path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"  [warn] Could not load {metrics_path}: {e}")
            continue

        run_tag = data.get("run_tag", metrics_path.parent.name)
        cfg = data.get("config", {})
        model_name = cfg.get("model", {}).get("name", "unknown")
        variant = cfg.get("variant", "base")
        seed = cfg.get("training", {}).get("seed", "?")
        clahe = cfg.get("preprocessing", {}).get("use_clahe", False)
        loss_name = cfg.get("loss", {}).get("name", "cross_entropy")
        epochs_trained = data.get("epochs_trained", "?")
        timestamp = data.get("timestamp", "")

        per_class = data.get("per_class", {})
        row = {
            "run_tag": run_tag,
            "model": model_name,
            "variant": variant,
            "seed": seed,
            "clahe": clahe,
            "loss": loss_name,
            "epochs_trained": epochs_trained,
            "val_accuracy": round(data.get("accuracy", float("nan")), 4),
            "val_macro_f1": round(data.get("macro_f1", float("nan")), 4),
            "val_qwk": round(data.get("quadratic_weighted_kappa", float("nan")), 4),
            "val_mae": round(data.get("mae_grades", float("nan")), 4),
            "best_val_macro_f1": round(data.get("best_val_macro_f1", float("nan")), 4),
            "recall_KL0": round(per_class.get("KL0", {}).get("recall", float("nan")), 4),
            "recall_KL1": round(per_class.get("KL1", {}).get("recall", float("nan")), 4),
            "recall_KL2": round(per_class.get("KL2", {}).get("recall", float("nan")), 4),
            "recall_KL3": round(per_class.get("KL3", {}).get("recall", float("nan")), 4),
            "recall_KL4": round(per_class.get("KL4", {}).get("recall", float("nan")), 4),
            "timestamp": timestamp,
        }
        rows.append(row)

    return rows


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Group by (model, variant) and compute mean +/- std over seeds."""
    numeric_cols = [
        "val_accuracy", "val_macro_f1", "val_qwk", "val_mae",
        "recall_KL0", "recall_KL1", "recall_KL2", "recall_KL3", "recall_KL4",
    ]
    group_cols = ["model", "variant", "clahe", "loss"]

    mean_df = df.groupby(group_cols)[numeric_cols].mean().round(4)
    std_df = df.groupby(group_cols)[numeric_cols].std(ddof=1).round(4).fillna(0.0)
    count_df = df.groupby(group_cols)["seed"].count().rename("n_seeds")

    summary = mean_df.copy()
    for col in numeric_cols:
        summary[f"{col}_std"] = std_df[col]
    summary = summary.join(count_df).reset_index()
    return summary


def summary_to_markdown(summary: pd.DataFrame) -> str:
    """Format summary DataFrame as a readable markdown table."""
    lines = [
        "# Baseline Results Summary\n",
        "_Mean ± std over seeds from saved metrics.json files only._\n",
        "Numbers that are not yet available show as `nan`.\n",
        "",
        "| Model | Variant | CLAHE | Loss | Seeds | Val Acc | Macro-F1 | QWK | MAE |"
        " R(KL0) | R(KL1) | R(KL2) | R(KL3) | R(KL4) |",
        "|-------|---------|-------|------|-------|---------|----------|-----|-----|"
        "--------|--------|--------|--------|--------|",
    ]

    def fmt(mean, std):
        if math.isnan(mean):
            return "nan"
        return f"{mean:.4f}±{std:.4f}"

    for _, r in summary.iterrows():
        line = (
            f"| {r['model']} | {r['variant']} | {'on' if r['clahe'] else 'off'} "
            f"| {r['loss']} | {int(r['n_seeds'])} "
            f"| {fmt(r['val_accuracy'], r['val_accuracy_std'])} "
            f"| {fmt(r['val_macro_f1'], r['val_macro_f1_std'])} "
            f"| {fmt(r['val_qwk'], r['val_qwk_std'])} "
            f"| {fmt(r['val_mae'], r['val_mae_std'])} "
            f"| {fmt(r['recall_KL0'], r['recall_KL0_std'])} "
            f"| {fmt(r['recall_KL1'], r['recall_KL1_std'])} "
            f"| {fmt(r['recall_KL2'], r['recall_KL2_std'])} "
            f"| {fmt(r['recall_KL3'], r['recall_KL3_std'])} "
            f"| {fmt(r['recall_KL4'], r['recall_KL4_std'])} |"
        )
        lines.append(line)

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate run metrics into CSV and markdown")
    parser.add_argument(
        "--runs-dir", type=str,
        default=str(PROJECT_ROOT / "outputs" / "runs"),
        help="Directory containing run subdirectories",
    )
    parser.add_argument(
        "--out-dir", type=str,
        default=str(PROJECT_ROOT / "outputs" / "results"),
        help="Directory to write CSV and markdown output",
    )
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_all_metrics(runs_dir)
    if not rows:
        print(f"No metrics.json files found under {runs_dir}. Nothing to aggregate.")
        return

    df = pd.DataFrame(rows)
    csv_path = out_dir / "baselines.csv"
    df.to_csv(csv_path, index=False)
    print(f"Wrote {len(df)} rows to {csv_path}")

    summary = build_summary(df)
    md = summary_to_markdown(summary)
    md_path = out_dir / "baselines_summary.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"Wrote summary to {md_path}")
    print()
    print(md)


if __name__ == "__main__":
    main()

