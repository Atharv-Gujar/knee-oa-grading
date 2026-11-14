"""Build Phase 5 test tables from saved JSON files only.

Usage
-----
  python scripts/make_test_tables.py

Reads:
  outputs/runs/*/metrics_test.json  (9 files)
  outputs/results/ensemble_test.json

Writes:
  outputs/results/test_tables.md

Prints the same content to stdout.

Notes on ECE
------------
The 'ece' field in every metrics_test.json is computed AFTER temperature
scaling (temperature T is applied before metrics are computed in
evaluate_tag()). ECE-before-scaling is NOT stored in the test JSONs —
it was stored in temperature.json (val set, in-sample) but was not
re-computed on the test split. We report only after-scaling ECE here and
say so explicitly.

Per-class precision/recall/F1 and confusion matrices are present in the
test JSONs (fields: 'per_class', 'confusion_matrix'). We print them in
a separate section. This is a descriptive read of saved results — no
model is loaded, no metric is recomputed.

Bootstrap CIs were computed at evaluation time (patient-level, 10 000
resamples), stored in 'bootstrap_95ci', and are printed verbatim.

No significance claims are made between close results.
"""
from __future__ import annotations

import json
import pathlib
import statistics
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"

ARCH_SEEDS: dict[str, list[str]] = {
    "DenseNet-121": ["densenet121_base_s42", "densenet121_base_s43", "densenet121_base_s44"],
    "ResNet-50":    ["resnet50_base_s42",    "resnet50_base_s43",    "resnet50_base_s44"],
    "EfficientNet-B0": [
        "efficientnet_b0_base_s42",
        "efficientnet_b0_base_s43",
        "efficientnet_b0_base_s44",
    ],
}
GRADE_NAMES = ["KL0", "KL1", "KL2", "KL3", "KL4"]


# ---------------------------------------------------------------------------
# Load helpers
# ---------------------------------------------------------------------------

def load_single(tag: str) -> dict:
    path = RUNS_DIR / tag / "metrics_test.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing: {path}")
    d = json.loads(path.read_text())
    assert d.get("split") == "test", f"{path}: split is not 'test'"
    return d


def load_ensemble() -> dict:
    path = RESULTS_DIR / "ensemble_test.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing: {path}")
    d = json.loads(path.read_text())
    assert d.get("split") == "test", f"{path}: split is not 'test'"
    return d


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def pct(v: float) -> str:
    return f"{v * 100:.2f}"


def fmt_ci(lo: float, hi: float) -> str:
    return f"[{lo * 100:.2f}, {hi * 100:.2f}]"


def mean_std(vals: list[float]) -> tuple[float, float]:
    mu = statistics.mean(vals)
    sd = statistics.stdev(vals)  # ddof=1 (sample std)
    return mu, sd


# ---------------------------------------------------------------------------
# Main table builder
# ---------------------------------------------------------------------------

def build_tables() -> str:
    lines: list[str] = []

    def p(*args, **kwargs):
        lines.append(" ".join(str(a) for a in args))

    p("# Phase 5 Test-Set Results")
    p("")
    p("> **Note:** These tables are built from saved JSON files only.")
    p("> No model is loaded; no metric is recomputed.")
    p("> ECE values are **after temperature scaling** (ECE before scaling is not")
    p("> stored in the test JSONs — see `temperature.json` for val-set ECE before/after).")
    p("> Bootstrap 95% CIs are patient-level (10 000 resamples, seed 42), computed")
    p("> at evaluation time and read verbatim from the saved files.")
    p("> Mean and std are over 3 seeds (sample std, ddof=1).")
    p("> No significance claims are made between close results.")
    p("")

    # --- Summary table ---
    p("## 1. Summary table")
    p("")
    hdr = (
        "| Model | Acc % | Macro-F1 % | QWK | MAE | ±1 Acc % | ECE (after T) | T (mean) |"
    )
    sep = "|" + "|".join(["---"] * 8) + "|"
    p(hdr)
    p(sep)

    per_seed_rows: dict[str, list[dict]] = {}

    for arch, tags in ARCH_SEEDS.items():
        rows = [load_single(t) for t in tags]
        per_seed_rows[arch] = rows
        accs  = [r["accuracy"]    for r in rows]
        f1s   = [r["macro_f1"]    for r in rows]
        qwks  = [r["qwk"]         for r in rows]
        maes  = [r["mae"]         for r in rows]
        w1s   = [r["within_one"]  for r in rows]
        eces  = [r["ece"]         for r in rows]
        Ts    = [r["temperature"] for r in rows]

        mu_acc, sd_acc = mean_std(accs)
        mu_f1,  sd_f1  = mean_std(f1s)
        mu_qwk, sd_qwk = mean_std(qwks)
        mu_mae, sd_mae = mean_std(maes)
        mu_w1,  sd_w1  = mean_std(w1s)
        mu_ece, sd_ece = mean_std(eces)
        mu_T           = statistics.mean(Ts)

        p(
            f"| {arch} (3 seeds) "
            f"| {pct(mu_acc)} ± {pct(sd_acc)} "
            f"| {pct(mu_f1)} ± {pct(sd_f1)} "
            f"| {mu_qwk:.4f} ± {sd_qwk:.4f} "
            f"| {mu_mae:.4f} ± {sd_mae:.4f} "
            f"| {pct(mu_w1)} ± {pct(sd_w1)} "
            f"| {mu_ece:.4f} ± {sd_ece:.4f} "
            f"| {mu_T:.4f} |"
        )

    ens = load_ensemble()
    p(
        f"| Ensemble (DN121 s42+s43+s44) "
        f"| {pct(ens['accuracy'])} "
        f"| {pct(ens['macro_f1'])} "
        f"| {ens['qwk']:.4f} "
        f"| {ens['mae']:.4f} "
        f"| {pct(ens['within_one'])} "
        f"| {ens['ece']:.4f} "
        f"| {ens['temperature']:.4f} |"
    )
    p("")

    # --- Per-seed detail ---
    p("## 2. Per-seed detail")
    p("")
    hdr2 = "| Tag | Acc % | Macro-F1 % | QWK | MAE | ±1 Acc % | ECE (after T) | T |"
    sep2 = "|" + "|".join(["---"] * 8) + "|"
    p(hdr2)
    p(sep2)
    for arch, tags in ARCH_SEEDS.items():
        for tag in tags:
            r = load_single(tag)
            p(
                f"| {tag} "
                f"| {pct(r['accuracy'])} "
                f"| {pct(r['macro_f1'])} "
                f"| {r['qwk']:.4f} "
                f"| {r['mae']:.4f} "
                f"| {pct(r['within_one'])} "
                f"| {r['ece']:.4f} "
                f"| {r['temperature']:.4f} |"
            )
    r = ens
    p(
        f"| ensemble_dn121 "
        f"| {pct(r['accuracy'])} "
        f"| {pct(r['macro_f1'])} "
        f"| {r['qwk']:.4f} "
        f"| {r['mae']:.4f} "
        f"| {pct(r['within_one'])} "
        f"| {r['ece']:.4f} "
        f"| {r['temperature']:.4f} |"
    )
    p("")

    # --- Bootstrap CIs ---
    p("## 3. Bootstrap 95% CIs (patient-level, 10 000 resamples)")
    p("")
    p("> CIs are read verbatim from `bootstrap_95ci` in each test JSON.")
    p("> Metric: [2.5th percentile, 97.5th percentile] (×100 for %).")
    p("")
    ci_metrics = ["accuracy", "macro_f1", "qwk", "mae", "within_one"]
    hdr3 = "| Tag | " + " | ".join(ci_metrics) + " |"
    sep3 = "|" + "|".join(["---"] * (len(ci_metrics) + 1)) + "|"
    p(hdr3)
    p(sep3)

    all_tags_ordered = (
        [t for tags in ARCH_SEEDS.values() for t in tags]
    )
    for tag in all_tags_ordered:
        r = load_single(tag)
        ci = r["bootstrap_95ci"]
        cells = []
        for m in ci_metrics:
            lo, hi = ci[m]
            if m in ("accuracy", "macro_f1", "within_one"):
                cells.append(fmt_ci(lo, hi))
            else:
                cells.append(f"[{lo:.4f}, {hi:.4f}]")
        p(f"| {tag} | " + " | ".join(cells) + " |")

    ci = ens["bootstrap_95ci"]
    cells = []
    for m in ci_metrics:
        lo, hi = ci[m]
        if m in ("accuracy", "macro_f1", "within_one"):
            cells.append(fmt_ci(lo, hi))
        else:
            cells.append(f"[{lo:.4f}, {hi:.4f}]")
    p(f"| ensemble_dn121 | " + " | ".join(cells) + " |")
    p("")

    # --- Early-OA metrics ---
    p("## 4. Early-OA metrics")
    p("")
    p("> KL0 vs KL1: restricted to images with true label in {0,1}; score = P(KL1)/(P(KL0)+P(KL1)).")
    p("> KL≤1 vs KL≥2: all images; score = P(KL2)+P(KL3)+P(KL4); threshold = 0.5.")
    p("> See docs/phase5_protocol.md §3 for exact definitions.")
    p("")
    p("### 4a. KL0 vs KL1 (two-class subset)")
    p("")
    hdr4a = "| Tag | n | Sens (KL1) | Spec (KL0) | AUC |"
    sep4a = "|" + "|".join(["---"] * 5) + "|"
    p(hdr4a)
    p(sep4a)
    for tag in all_tags_ordered:
        r = load_single(tag)
        m = r["early_oa"]["kl0_vs_kl1"]
        p(f"| {tag} | {m['n_samples']} | {m['sensitivity_kl1']:.4f} | {m['specificity_kl0']:.4f} | {m['auc']:.4f} |")
    m = ens["early_oa"]["kl0_vs_kl1"]
    p(f"| ensemble_dn121 | {m['n_samples']} | {m['sensitivity_kl1']:.4f} | {m['specificity_kl0']:.4f} | {m['auc']:.4f} |")
    p("")

    p("### 4b. KL≤1 vs KL≥2 (all samples)")
    p("")
    hdr4b = "| Tag | n | Sens (KL≥2) | Spec (KL≤1) | AUC |"
    sep4b = "|" + "|".join(["---"] * 5) + "|"
    p(hdr4b)
    p(sep4b)
    for tag in all_tags_ordered:
        r = load_single(tag)
        m = r["early_oa"]["kl_le1_vs_kl_ge2"]
        p(f"| {tag} | {m['n_samples']} | {m['sensitivity_kl_ge2']:.4f} | {m['specificity_kl_le1']:.4f} | {m['auc']:.4f} |")
    m = ens["early_oa"]["kl_le1_vs_kl_ge2"]
    p(f"| ensemble_dn121 | {m['n_samples']} | {m['sensitivity_kl_ge2']:.4f} | {m['specificity_kl_le1']:.4f} | {m['auc']:.4f} |")
    p("")

    # --- Per-class metrics ---
    p("## 5. Per-class metrics (from saved test JSONs)")
    p("")
    p("> Per-class precision, recall, F1 are stored in `per_class` in each test JSON.")
    p("> These are descriptive; they are not recomputed here.")
    p("")
    for arch, tags in ARCH_SEEDS.items():
        p(f"### {arch}")
        p("")
        for tag in tags:
            r = load_single(tag)
            p(f"**{tag}**")
            p("")
            p("| Grade | Precision | Recall | F1 | Support |")
            p("|-------|-----------|--------|----|---------|")
            for grade in GRADE_NAMES:
                pc = r["per_class"][grade]
                p(f"| {grade} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} | {pc['support']} |")
            p("")

    p(f"### Ensemble (DN121 s42+s43+s44)")
    p("")
    p("| Grade | Precision | Recall | F1 | Support |")
    p("|-------|-----------|--------|----|---------|")
    for grade in GRADE_NAMES:
        pc = ens["per_class"][grade]
        p(f"| {grade} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} | {pc['support']} |")
    p("")

    # --- Confusion matrices ---
    p("## 6. Confusion matrices (from saved test JSONs)")
    p("")
    p("> Rows = true KL grade, columns = predicted KL grade.")
    p("> Read verbatim from `confusion_matrix` in each test JSON; not recomputed.")
    p("")
    for arch, tags in ARCH_SEEDS.items():
        p(f"### {arch}")
        p("")
        for tag in tags:
            r = load_single(tag)
            p(f"**{tag}**")
            p("")
            p("| True↓ / Pred→ | KL0 | KL1 | KL2 | KL3 | KL4 |")
            p("|--------------|-----|-----|-----|-----|-----|")
            cm = r["confusion_matrix"]
            for i, row in enumerate(cm):
                p("| KL" + str(i) + " | " + " | ".join(str(v) for v in row) + " |")
            p("")

    p(f"### Ensemble (DN121 s42+s43+s44)")
    p("")
    p("| True↓ / Pred→ | KL0 | KL1 | KL2 | KL3 | KL4 |")
    p("|--------------|-----|-----|-----|-----|-----|")
    cm = ens["confusion_matrix"]
    for i, row in enumerate(cm):
        p("| KL" + str(i) + " | " + " | ".join(str(v) for v in row) + " |")
    p("")

    # --- Missing metrics note ---
    p("## 7. Metrics NOT available in the saved test JSONs")
    p("")
    p("The following metrics are **not** present in the test JSONs and are therefore")
    p("**not computed or reported** here:")
    p("")
    p("- **ECE before temperature scaling on the test set.** ECE before/after scaling")
    p("  was computed on the validation set (in-sample) and stored in `temperature.json`.")
    p("  After-scaling ECE on the test set (above) is out-of-sample.")
    p("- **One-vs-rest AUC CIs.** `ovr_auc` values are stored but no bootstrap CI")
    p("  was computed for them at evaluation time.")
    p("")
    p("If a single documented descriptive pass for these is later approved,")
    p("it must load the saved results (not re-run any model) and must not overwrite")
    p("any existing result file.")
    p("")

    # --- Metadata ---
    p("## 8. Metadata")
    p("")
    r0 = load_single("densenet121_base_s42")
    p(f"- Evaluation code commit: `{r0['git_commit']}`")
    p(f"- Evaluation timestamp: `{r0['timestamp']}`")
    p(f"- Bootstrap: {r0['n_bootstrap']} resamples, patient-level (filename[:7] = patient ID), seed {r0['bootstrap_seed']}")
    p(f"- Number of test samples: {r0['num_samples']} (per single-model eval)")
    p(f"- Number of unique patients in test set (s42): {r0['n_patients']}")
    p("")

    return "\n".join(lines)


def main():
    table_md = build_tables()
    print(table_md)
    out = RESULTS_DIR / "test_tables.md"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(table_md, encoding="utf-8")
    print(f"\n[make_test_tables] Written to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()

