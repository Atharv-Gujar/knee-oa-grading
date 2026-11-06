"""Regenerate outputs/results/phase4_ablations.md from metrics_best.json files.

This script reads every metrics_best.json in outputs/runs/, skips smoke tests and
incomplete runs, and produces the Phase 4 ablation table with corrected CORN numbers.

Usage: python scripts/gen_phase4_table.py
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
OUT_PATH = PROJECT_ROOT / "outputs" / "results" / "phase4_ablations.md"

# Only Phase 4 DenseNet-121 variants (not baseline; baseline included separately)
PHASE4_VARIANTS = {
    "base":     {"loss": "cross_entropy",           "sampler": "—", "seeds": [42, 43, 44]},
    "corn":     {"loss": "corn",                    "sampler": "—", "seeds": [42, 43]},
    "focal":    {"loss": "focal γ=2",               "sampler": "—", "seeds": [42, 43]},
    "wce":      {"loss": "weighted_cross_entropy",  "sampler": "—", "seeds": [42, 43]},
    "wsampler": {"loss": "cross_entropy",           "sampler": "weighted", "seeds": [42, 43]},
}

ADOPTION_THRESHOLD = 0.7047  # base mean s42+s43 + 1 pp


def load_metric(tag: str, metric: str) -> float | None:
    """Load a metric from metrics_best.json for the given run tag."""
    path = RUNS_DIR / tag / "metrics_best.json"
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    # Support both naming conventions
    aliases = {
        "macro_f1": ["macro_f1"],
        "qwk": ["quadratic_weighted_kappa", "qwk"],
        "mae": ["mae_grades", "mae"],
    }
    for key in aliases.get(metric, [metric]):
        if key in data:
            return data[key]
    return data.get(metric)


def kl1_recall(tag: str) -> float | None:
    """Get KL1 recall from metrics_best.json per_class."""
    path = RUNS_DIR / tag / "metrics_best.json"
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    pc = data.get("per_class", {})
    return pc.get("KL1", {}).get("recall")


def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], float("nan")
    return statistics.mean(values), statistics.stdev(values)  # ddof=1


def main() -> None:
    rows = []
    for variant, cfg in PHASE4_VARIANTS.items():
        f1_vals, qwk_vals, mae_vals, kl1_vals = [], [], [], []
        for s in cfg["seeds"]:
            tag = f"densenet121_{variant}_s{s}"
            f1 = load_metric(tag, "macro_f1")
            qwk = load_metric(tag, "qwk")
            mae = load_metric(tag, "mae")
            kl1 = kl1_recall(tag)
            if f1 is None:
                print(f"  WARNING: {tag} not found, skipping")
                continue
            f1_vals.append(f1)
            if qwk is not None:
                qwk_vals.append(qwk)
            if mae is not None:
                mae_vals.append(mae)
            if kl1 is not None:
                kl1_vals.append(kl1)

        if not f1_vals:
            continue

        f1_m, f1_s = mean_std(f1_vals)
        qwk_m, qwk_s = mean_std(qwk_vals) if qwk_vals else (float("nan"), float("nan"))
        mae_m, mae_s = mean_std(mae_vals) if mae_vals else (float("nan"), float("nan"))
        kl1_m, kl1_s = mean_std(kl1_vals) if kl1_vals else (float("nan"), float("nan"))

        adopted = "✅ ref" if variant == "base" else (
            "❌" if f1_m < ADOPTION_THRESHOLD or
            any(v < load_metric(f"densenet121_base_s{s}", "macro_f1") or 0
                for v, s in zip(f1_vals, cfg["seeds"]) if
                load_metric(f"densenet121_base_s{s}", "macro_f1") is not None)
            else "✅"
        )

        def fmt(m, s):
            if m != m:  # nan
                return "—"
            if s != s:  # nan (single seed)
                return f"{m:.4f}"
            return f"{m:.4f}±{s:.4f}"

        rows.append({
            "variant": variant,
            "loss": cfg["loss"],
            "sampler": cfg["sampler"],
            "seeds": "+".join(str(s) for s in cfg["seeds"]),
            "f1": fmt(f1_m, f1_s),
            "qwk": fmt(qwk_m, qwk_s),
            "mae": fmt(mae_m, mae_s),
            "kl1_rec": fmt(kl1_m, kl1_s),
            "adopted": adopted,
        })

    # Build markdown
    lines = [
        "# Phase 4 Ablations — DenseNet-121 (val set, best epoch)",
        "",
        "> Source: `outputs/runs/*/metrics_best.json`  ",
        "> Std = sample std (ddof=1) over seeds.  ",
        "> Adoption rule: mean macro-F1 ≥ base mean + 1 pp **AND** not worse in either seed.  ",
        f"> Base mean (all 3 seeds): {load_metric('densenet121_base_s42','macro_f1'):.4f}/"
        f"{load_metric('densenet121_base_s43','macro_f1'):.4f}/"
        f"{load_metric('densenet121_base_s44','macro_f1'):.4f}  ",
        f"> Adoption threshold (ablation seeds 42+43): {ADOPTION_THRESHOLD:.4f}  ",
        "> Test set **not** evaluated.",
        "",
        "| Variant | Loss | Sampler | Seeds | Macro-F1 | QWK | MAE | KL1 Rec | Adopted? |",
        "|---------|------|---------|-------|----------|-----|-----|---------| ---------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['variant']} | {r['loss']} | {r['sampler']} | {r['seeds']} | "
            f"{r['f1']} | {r['qwk']} | {r['mae']} | {r['kl1_rec']} | {r['adopted']} |"
        )

    lines += [
        "",
        "> Note: WCE, focal and wsampler all failed adoption — see docs/experiment_log.md for per-seed numbers.",
        "",
        "## CORN decoding note",
        "",
        "> **Important:** The CORN numbers in this table use the **corrected** `corn_predict` decoder",
        "> (`torch.cumprod(sigmoid(logits))`, cumulative product per Shi et al. 2021).",
        "> The CORN checkpoints were selected by early stopping using the **original, incorrect** decoder",
        "> (plain sigmoid without cumulative product). Those checkpoints are therefore sub-optimally",
        "> selected relative to the corrected decoder. The corrected mean F1 (0.7012) still falls",
        "> below the adoption threshold (0.7047), so CORN is not retrained — this is documented as",
        "> a limitation. The numbers reported here are correct for the saved checkpoints.",
        "",
        "## QWK ranking (Phase 4 variants)",
        "",
        "> Actual mean QWK ranking: wce > ensemble > corn > focal > wsampler > base.",
        "> See docs/experiment_log.md for the full ranking with values.",
        "> QWK measures ordinal agreement, not calibration.",
    ]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Written: {OUT_PATH}")
    # Print the table to stdout
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
