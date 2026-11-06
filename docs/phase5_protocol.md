# Phase 5 Protocol — Test-Set Evaluation

> **This document is written and frozen before any test evaluation.**  
> The test set is evaluated **once per final model, never during development or tuning.**

---

## 1. Final candidates (frozen)

| # | Tag | Description |
|---|-----|-------------|
| 1a | `densenet121_base_s42` | DN121, plain CE, seed 42 |
| 1b | `densenet121_base_s43` | DN121, plain CE, seed 43 |
| 1c | `densenet121_base_s44` | DN121, plain CE, seed 44 |
| 2  | `ensemble_s42s43s44`   | Softmax-average of 1a+1b+1c, no training |
| S1 | `resnet50_base_s42/43/44`      | Secondary — Phase 3 comparison |
| S2 | `efficientnet_b0_base_s42/43/44` | Secondary — Phase 3 comparison |

Primary candidates are #1 and #2. Secondary (S1, S2) are evaluated for the Phase 3 comparison table only; no tuning decisions use their test results.

---

## 2. Temperature scaling

### Single models (1a–1c, S1, S2)
1. Load `best.pt` for the model.
2. Collect raw logits on the **validation set** (never the test set).
3. Find temperature T that minimises NLL on val logits: `softmax(logits / T)`.
4. Save T to `outputs/runs/<tag>/temperature.json`.
5. Apply T when computing calibrated probabilities for AUC and ECE.

### Ensemble (#2)
The ensemble averages **pre-softmax logits** (not softmax probabilities):
```
avg_logits(x) = (logits_s42(x) + logits_s43(x) + logits_s44(x)) / 3
```
Temperature scaling on the ensemble is fit on `avg_logits_val` jointly:
1. Stack per-model val logits, average them.
2. Find T minimising NLL of `softmax(avg_logits_val / T)` on val labels.
3. Save T to `outputs/results/ensemble_temperature.json`.

> **Note:** `scripts/ensemble_val.py` currently averages softmax (not logits).  
> `scripts/evaluate_test.py` corrects this by averaging raw logits.

---

## 3. Early-OA metrics — exact definitions

### KL0 vs KL1 (early OA detection)
- **Subset:** images where true label ∈ {0, 1} only. All other images excluded.
- **Task:** binary — negative = KL0, positive = KL1.
- **Score for AUC/sensitivity/specificity:**  
  `P(KL1 | x) / (P(KL0 | x) + P(KL1 | x))` — calibrated softmax probability renormalised to the two-class subset.
- **Threshold:** 0.5 on the renormalised score.
- **Reported:** sensitivity (recall for KL1 on this subset), specificity (recall for KL0 on this subset), AUC (AUROC).

### KL≤1 vs KL≥2 (early vs established OA)
- **Subset:** all images.
- **Task:** binary — negative = KL0 or KL1, positive = KL2, KL3, or KL4.
- **Score for AUC:**  
  `P(KL≥2 | x) = P(KL2) + P(KL3) + P(KL4)` — sum of calibrated softmax probabilities.
- **Threshold:** 0.5 on the score.
- **Reported:** sensitivity (recall for KL≥2), specificity (recall for KL≤1), AUC (AUROC).

---

## 4. Bootstrap confidence intervals

- **10,000 resamples** of the test set.
- **Patient-level resampling:** filenames follow the pattern `<7-char-patient-id><L|R>.png`.  
  Patient ID = `filename[:7]`. Both knees of a patient are always resampled together,  
  preventing information leakage between resampled sets.  
  If a patient has only one knee in the test set, it is resampled as a unit.
- Resample by patient, then flatten to images, then compute all metrics.
- 95% CI = 2.5th and 97.5th percentile of the 10,000 bootstrap values.
- Fix random seed (42) for reproducibility of CIs.

---

## 5. Full metric list

All metrics below are computed on the test set after temperature scaling.

| Metric | Type | Notes |
|--------|------|-------|
| Accuracy | primary | Top-1 |
| Macro-F1 | primary | Unweighted mean over 5 classes, zero_division=0 |
| QWK | primary | Quadratic weighted Cohen's kappa |
| MAE | primary | Mean absolute error in KL grades |
| ±1-grade accuracy | primary | Fraction with \|pred − true\| ≤ 1 |
| Per-class P/R/F1 | secondary | All 5 KL grades |
| KL0 vs KL1 sensitivity/specificity/AUC | secondary | Early-OA; subset only; see §3 |
| KL≤1 vs KL≥2 sensitivity/specificity/AUC | secondary | Full set; see §3 |
| One-vs-rest AUC (each class) | secondary | Uncalibrated and calibrated |
| ECE (before/after temperature scaling) | calibration | 15 bins |
| Bootstrap 95% CI for all primary metrics | uncertainty | Patient-level; see §4 |

---

## 6. Output files

| File | Contents |
|------|----------|
| `outputs/runs/<tag>/temperature.json` | Temperature T and val NLL |
| `outputs/runs/<tag>/metrics_test.json` | All test metrics + checkpoint hash + git commit |
| `outputs/results/ensemble_temperature.json` | Ensemble temperature T |
| `outputs/results/ensemble_test.json` | Ensemble test metrics |
| `docs/results.md` | Human-readable summary, tables, and error analysis |

---

## 7. What must NOT happen

- No hyperparameter change after looking at test results.
- No re-running eval on test to improve a number.
- Temperature T must be fit on val, applied once to test.
- `evaluate_test.py` refuses to overwrite existing `metrics_test.json` (use `--force` only if the checkpoint or commit hash changed, and document why).

