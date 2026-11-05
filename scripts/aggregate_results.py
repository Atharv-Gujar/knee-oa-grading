"""Aggregate best-epoch results from completed runs into CSV and markdown.

Reads every outputs/runs/*/metrics_best.json (skips *_smoke and runs
without metrics_best.json). Groups by (model, variant) and reports
mean ± std (sample std, ddof=1) over seeds.

Usage:
  python scripts/aggregate_results.py
  python scripts/aggregate_results.py --runs-dir outputs/runs --out-dir outputs/results
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_all_metrics_best(runs_dir: Path) -> tuple[list[dict], list[str]]:
    """Load every metrics_best.json. Returns (rows, skipped_tags)."""
    rows = []
    skipped = []

    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        tag = run_dir.name

        # Skip smoke tests
        if tag.endswith("_smoke"):
            skipped.append(f"{tag} (smoke test)")
            continue

        mb_path = run_dir / "metrics_best.json"
        if not mb_path.exists():
            skipped.append(f"{tag} (no metrics_best.json)")
            continue

        try:
            d = json.loads(mb_path.read_text())
        except Exception as e:
            skipped.append(f"{tag} (JSON error: {e})")
            continue

        cfg = d.get("config", {})
        model_name  = cfg.get("model", {}).get("name", "unknown")
        variant     = cfg.get("variant", "base")
        seed        = cfg.get("training", {}).get("seed", "?")
        clahe       = cfg.get("preprocessing", {}).get("use_clahe", False)
        loss_name   = cfg.get("loss", {}).get("name", "cross_entropy")
        best_epoch  = d.get("best_epoch_1idx", "?")
        git_commit  = d.get("git_commit", "n/a")

        pc = d.get("per_class", {})
        row = {
            "run_tag":        tag,
            "model":          model_name,
            "variant":        variant,
            "seed":           seed,
            "clahe":          clahe,
            "loss":           loss_name,
            "best_epoch":     best_epoch,
            "git_commit":     git_commit,
            "num_samples":    d.get("num_samples", None),
            "val_accuracy":   round(d.get("accuracy",                   float("nan")), 4),
            "val_macro_f1":   round(d.get("macro_f1",                   float("nan")), 4),
            "val_qwk":        round(d.get("quadratic_weighted_kappa",   float("nan")), 4),
            "val_mae":        round(d.get("mae_grades",                 float("nan")), 4),
            "within_one_acc": round(d.get("within_one_grade_accuracy",  float("nan")), 4),
            "recall_KL0":     round(pc.get("KL0", {}).get("recall",     float("nan")), 4),
            "prec_KL1":       round(pc.get("KL1", {}).get("precision",  float("nan")), 4),
            "recall_KL1":     round(pc.get("KL1", {}).get("recall",     float("nan")), 4),
            "recall_KL2":     round(pc.get("KL2", {}).get("recall",     float("nan")), 4),
            "recall_KL3":     round(pc.get("KL3", {}).get("recall",     float("nan")), 4),
            "recall_KL4":     round(pc.get("KL4", {}).get("recall",     float("nan")), 4),
        }
        rows.append(row)

    return rows, skipped


NUMERIC_COLS = [
    "val_accuracy", "val_macro_f1", "val_qwk", "val_mae", "within_one_acc",
    "recall_KL0", "prec_KL1", "recall_KL1", "recall_KL2", "recall_KL3", "recall_KL4",
]
GROUP_COLS = ["model", "variant", "clahe", "loss"]


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Group by (model, variant, clahe, loss), mean ± std (ddof=1) over seeds."""
    mean_df  = df.groupby(GROUP_COLS)[NUMERIC_COLS].mean().round(4)
    std_df   = df.groupby(GROUP_COLS)[NUMERIC_COLS].std(ddof=1).round(4).fillna(0.0)
    count_df = df.groupby(GROUP_COLS)["seed"].count().rename("n_seeds")
    seeds_df = df.groupby(GROUP_COLS)["seed"].apply(
        lambda s: "+".join(str(x) for x in sorted(s))
    ).rename("seeds")

    summary = mean_df.copy()
    for col in NUMERIC_COLS:
        summary[f"{col}_std"] = std_df[col]
    summary = summary.join(count_df).join(seeds_df).reset_index()
    return summary


def fmt(mean: float, std: float) -> str:
    if math.isnan(mean):
        return "nan"
    return f"{mean:.4f}±{std:.4f}"


def summary_to_markdown(summary: pd.DataFrame) -> str:
    lines = [
        "# Baseline Results Summary (best-epoch, val set)\n",
        "> Source: `outputs/runs/*/metrics_best.json`  ",
        "> Std = sample std (ddof=1) over seeds.  ",
        "> Test set **not** evaluated.\n",
        "| Model | Variant | CLAHE | Loss | Seeds | Val Acc | Macro-F1 | QWK | MAE"
        " | ±1 Acc | KL1 Prec | KL1 Rec | KL0 Rec | KL2 Rec | KL3 Rec | KL4 Rec |",
        "|-------|---------|-------|------|-------|---------|----------|-----|----"
        "|--------|----------|---------|---------|---------|---------|---------|",
    ]
    for _, r in summary.iterrows():
        line = (
            f"| {r['model']} | {r['variant']} | {'on' if r['clahe'] else 'off'} "
            f"| {r['loss']} | {r['seeds']} "
            f"| {fmt(r['val_accuracy'],   r['val_accuracy_std'])} "
            f"| {fmt(r['val_macro_f1'],   r['val_macro_f1_std'])} "
            f"| {fmt(r['val_qwk'],        r['val_qwk_std'])} "
            f"| {fmt(r['val_mae'],        r['val_mae_std'])} "
            f"| {fmt(r['within_one_acc'], r['within_one_acc_std'])} "
            f"| {fmt(r['prec_KL1'],       r['prec_KL1_std'])} "
            f"| {fmt(r['recall_KL1'],     r['recall_KL1_std'])} "
            f"| {fmt(r['recall_KL0'],     r['recall_KL0_std'])} "
            f"| {fmt(r['recall_KL2'],     r['recall_KL2_std'])} "
            f"| {fmt(r['recall_KL3'],     r['recall_KL3_std'])} "
            f"| {fmt(r['recall_KL4'],     r['recall_KL4_std'])} |"
        )
        lines.append(line)
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default=str(PROJECT_ROOT / "outputs" / "runs"))
    parser.add_argument("--out-dir",  default=str(PROJECT_ROOT / "outputs" / "results"))
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, skipped = load_all_metrics_best(runs_dir)

    if skipped:
        print("Skipped runs:")
        for s in skipped:
            print(f"  - {s}")

    if not rows:
        print("No metrics_best.json files found. Nothing to aggregate.")
        return

    df = pd.DataFrame(rows)
    csv_path = out_dir / "baselines.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nWrote {len(df)} rows to {csv_path}")

    summary = build_summary(df)
    md = summary_to_markdown(summary)
    md_path = out_dir / "baselines_summary.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"Wrote summary to {md_path}\n")
    print(md)


if __name__ == "__main__":
    main()
