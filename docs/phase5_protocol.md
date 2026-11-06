# Phase 5 Protocol — Test-Set Evaluation

> **This document is written and committed before any test-set evaluation.**
> The test set is evaluated **once per final model, never during development or tuning.**
> `evaluate_test.py` refuses to run if the git working tree is dirty or if any
> checkpoint SHA-256 does not match the value recorded in `docs/final_candidates.md`.

---

## 1. Final candidates (frozen)

| # | Tag | Description |
|---|-----|-------------|
| 1a | `densenet121_base_s42` | DN121, plain CE, seed 42 |
| 1b | `densenet121_base_s43` | DN121, plain CE, seed 43 |
| 1c | `densenet121_base_s44` | DN121, plain CE, seed 44 |
| 2  | `ensemble_s42s43s44`   | Logit-average of 1a + 1b + 1c (no training) |
| S1 | `resnet50_base_s42/43/44`      | Secondary — Phase 3 comparison only |
| S2 | `efficientnet_b0_base_s42/43/44` | Secondary — Phase 3 comparison only |

Primary candidates: #1 (all three seeds, reported as mean ± std) and #2 (ensemble).
Secondary (S1, S2): evaluated for the Phase 3 comparison table; **no tuning decisions use their
test results.** No significance claims are made between closely ranked variants.

Each candidate is evaluated **exactly once** on the test set. Checkpoint SHA-256 hashes are
recorded in `docs/final_candidates.md` before any test run, and verified by `evaluate_test.py`
at runtime.

---

## 2. Temperature scaling

### Single models (1a–1c, S1, S2)

1. Load `best.pt` for the model.
2. Collect raw logits on the **validation set** (never the test set).
3. Find temperature T that minimises NLL of `softmax(logits / T)` on val logits.
   Temperature is fit using `scipy.optimize.minimize_scalar` on `log(T)` to keep T > 0.
4. Save T and val NLL before/after to `outputs/runs/<tag>/temperature.json`.
5. Apply T to all logits (val and test) when computing calibrated probabilities.

**ECE is reported both before and after temperature scaling.**
After-scaling ECE is *in-sample* for single models (T was fit on the same val set used to measure ECE). This is stated explicitly in the results. For the test set, after-scaling ECE is out-of-sample.

### Ensemble (#2)

The ensemble averages **pre-softmax logits** (raw outputs, before any softmax or temperature),
then applies a single ensemble temperature:

```
avg_logits(x) = (logits_s42(x) + logits_s43(x) + logits_s44(x)) / 3
T_ens = argmin_T  NLL(softmax(avg_logits_val / T),  val_labels)
```

1. Collect per-model val logits (3 × N × 5 array).
2. Average across models → (N × 5) `avg_val_logits`.
3. Fit T_ens on `avg_val_logits` using the same NLL minimiser.
4. Save T_ens to `outputs/results/ensemble_temperature.json`.
5. For test: average per-model test logits, apply T_ens.

After-scaling ECE for the ensemble (val) is in-sample. This is stated explicitly.

> **Note:** `scripts/ensemble_val.py` averages softmax probabilities (earlier script, not used for
> Phase 5). `scripts/evaluate_test.py` correctly averages raw logits before temperature scaling.

---

## 3. Early-OA metrics — exact definitions

### KL0 vs KL1 (early OA detection)

- **Task:** Distinguish Grade 0 (normal) from Grade 1 (doubtful/early OA).
- **Positive class:** KL1.
- **Subset:** images where the true label is **either 0 or 1** only. All KL2–4 images are
  excluded entirely from this sub-analysis.
- **Score for AUC, sensitivity and specificity:**
  `score(x) = P(KL1 | x) / (P(KL0 | x) + P(KL1 | x))` — the calibrated softmax probability
  for KL1 renormalised to sum to 1 within the two-class {KL0, KL1} distribution.
- **Decision threshold:** 0.5 on the renormalised score.
- **Reported:**
  - Sensitivity = recall for KL1 on this subset = TP / (TP + FN).
  - Specificity = recall for KL0 on this subset = TN / (TN + FP).
  - AUC = AUROC of the renormalised score against the binary label.
- **Why this sensitivity (≈0.63 on val) differs from five-class KL1 recall (≈0.39 on val):**
  The five-class KL1 recall denominates over all 153 KL1 val images and counts only those
  predicted as KL1 (not as KL0, 2, 3, or 4). The two-class KL0 vs KL1 sensitivity uses only
  the 481 val images that are KL0 or KL1, and uses the renormalised two-class score with
  threshold 0.5 — a much easier threshold to cross than argmax over five classes.
  **The two numbers measure different things and must never be mixed or compared.**

### KL≤1 vs KL≥2 (early vs established OA)

- **Task:** Separate pre-radiographic/early OA (KL0 and KL1) from established OA (KL2–4).
- **Positive class:** KL≥2.
- **Subset:** all images (the full val/test set, N = 826 val images).
- **Score for AUC:**
  `score(x) = P(KL≥2 | x) = P(KL2 | x) + P(KL3 | x) + P(KL4 | x)` — sum of calibrated
  softmax probabilities for grades 2, 3, 4.
- **Decision threshold:** 0.5 on the score.
- **Reported:**
  - Sensitivity = recall for KL≥2 = TP / (TP + FN).
  - Specificity = recall for KL≤1 = TN / (TN + FP).
  - AUC = AUROC of the score against the binary label (KL≥2 vs KL≤1).

---

## 4. Bootstrap confidence intervals

- **10,000 resamples** of the evaluation set, seed 42.
- **Patient-level resampling:** filenames follow the pattern `<7-char-patient-id><L|R>.png`
  (e.g. `9003658L.png`). Patient ID = `filename[:-5][:-1]` (stem without L/R suffix).
  Both knees of a patient are always resampled together, preventing information leakage.
  If a patient has only one knee in the set, it is resampled as a unit.
  Resample by patient → flatten to images → compute metrics.
- 95% CI = 2.5th and 97.5th percentile of the 10,000 bootstrap values.
- Bootstrap CIs are reported for: accuracy, macro-F1, QWK, MAE, ±1-grade accuracy.
- **No bootstrap CIs are reported for the external dataset** (patient IDs not available).

---

## 5. Full metric list

All metrics below are computed after temperature scaling on the requested split.

| Metric | Type | Notes |
|--------|------|-------|
| Accuracy | primary | Top-1 |
| Macro-F1 | primary | Unweighted mean over 5 classes, `zero_division=0` |
| QWK | primary | Quadratic weighted Cohen's kappa |
| MAE | primary | Mean absolute error in KL grades |
| ±1-grade accuracy | primary | Fraction with \|pred − true\| ≤ 1 |
| Per-class P/R/F1 | secondary | All 5 KL grades |
| KL0 vs KL1 sensitivity/specificity/AUC | secondary | Early-OA; subset only; see §3 |
| KL≤1 vs KL≥2 sensitivity/specificity/AUC | secondary | Full set; see §3 |
| One-vs-rest AUC (each class) | secondary | From calibrated probabilities |
| ECE (before temperature scaling) | calibration | 15 uniform bins |
| ECE (after temperature scaling) | calibration | 15 uniform bins; in-sample for val |
| Bootstrap 95% CI for all primary metrics | uncertainty | Patient-level; see §4 |

---

## 6. No significance claims between close variants

The ranking of closely ranked variants (within 1–2 pp macro-F1) is not supported by
hypothesis tests. With only 3 seeds and no held-out significance test budget, we report
mean ± std across seeds and note that differences within the seed-to-seed variance (~3 pp
observed) are not reliably ranked. No claim that one model is "significantly better" than
another is made.

---

## 7. Output files

| File | Contents |
|------|----------|
| `outputs/runs/<tag>/temperature.json` | Temperature T, val NLL before/after, fit split |
| `outputs/runs/<tag>/metrics_val.json` | Val dry-run metrics + checkpoint SHA-256 + git commit |
| `outputs/runs/<tag>/metrics_test.json` | Test metrics (written exactly once; refuse to overwrite) |
| `outputs/results/ensemble_temperature.json` | Ensemble temperature T |
| `outputs/results/ensemble_val.json` | Ensemble val dry-run metrics |
| `outputs/results/ensemble_test.json` | Ensemble test metrics |
| `docs/results.md` | Human-readable summary, tables, error analysis |

---

## 8. Guards in `evaluate_test.py`

The script enforces these guards before any evaluation:

1. **Working-tree clean:** `git status --porcelain` must return empty. If any file is modified,
   staged, or untracked (excluding the outputs/ directory), the script aborts.
2. **Checkpoint hash verification:** for each `--tag`, the SHA-256 of `best.pt` is computed at
   runtime and compared against the value recorded in `docs/final_candidates.md`. If they
   differ, the script aborts with an error naming the mismatched checkpoint.
3. **No overwrite:** if `metrics_test.json` already exists with the same checkpoint hash and
   git commit, the script skips and prints `[skip]`. Use `--force` only if checkpoint or commit
   changed, and document why.
4. **`--confirm-test` required:** without this flag, the script runs on the validation set only.

---

## 9. What must NOT happen

- No hyperparameter change after looking at test results.
- No re-running eval on the test set to improve a number.
- Temperature T must be fit on val, applied to test without modification.
- No preprocessing change decided by test-set accuracy.
- No comparison between primary and secondary results to retroactively prefer a model.
