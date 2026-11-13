# External Evaluation Protocol — Gornale & Patravali 2020

**Status:** DRAFT — awaiting user approval before any model evaluation.
**Date written:** 2026-11-13
**Prerequisites:** `docs/data_audit_external.md` (v2) must be accepted.
**Preprocessing method:** must be approved by user before evaluation.

---

## 1. Dataset summary

- **Dataset:** Gornale & Patravali 2020, CC BY 4.0, DOI 10.17632/t9ndx37v5h.1
- **Structure:** Two expert annotation sets (Expert-I and Expert-II), each with 1 650 images in 5 grade folders.
- **Distinct radiographs:** 1 542 (phash-matched across both experts).
- **Agreement subset:** 1 533 images where both experts assign the same grade.
- **Disagreements:** 9 images (Expert-I says G0; Expert-II says G1).
- **No patient IDs** in filenames; bootstrap CIs are image-level (see §6).

---

## 2. Label sets

### Primary evaluation labels
The **agreement subset** (n=1 533): images where both experts assign the same grade.
Rationale: reduces label uncertainty; this is the most defensible ground truth available.

Grade distribution (agreement subset):

| Grade | n |
|-------|---|
| 0 Normal | 457 |
| 1 Doubtful | 463 |
| 2 Mild | 214 |
| 3 Moderate | 194 |
| 4 Severe | 205 |
| **Total** | **1 533** |

### Secondary evaluation labels (reported separately, not for model selection)
- **Expert-I labels only** (n=1 650): use Expert-I grade for all images.
- **Expert-II labels only** (n=1 650): use Expert-II grade for all images.
- For the 108 images unique to only one expert, those images are excluded from the other expert's evaluation.

---

## 3. Preprocessing

> **AWAITING USER APPROVAL** — do not evaluate any model until the user approves the preprocessing method.

Proposed method (see `docs/data_audit_external.md` §C.5):
1. Pad image to square by adding black borders symmetrically on the shorter axis.
2. Resize to 224 × 224 using LANCZOS interpolation.
3. Convert to 3-channel RGB if grayscale.
4. Apply ImageNet normalisation (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).

**CLAHE is NOT applied** (models were trained with `clahe=False`).
**No data augmentation** during external evaluation (deterministic preprocessing only).
Preprocessing is chosen by visual inspection of the comparison grid — not by model accuracy.
**This method is fixed before any model run and cannot be changed after the first evaluation.**

---

## 4. Models to evaluate

### Primary candidates (3 seeds × 1 architecture + ensemble)
| Tag | Checkpoint SHA-256 |
|-----|--------------------|
| `densenet121_base_s42` | `c8e18a23ac13fe08cc3d1197bc382f6d7581f65cb90305cd6af49a754b458eb4` |
| `densenet121_base_s43` | `e60db608bc47d10163ee52ba53aab26bd3c30b0d6d8623b7271413b53bf43b30` |
| `densenet121_base_s44` | `982c64441f9663338469b175870477ecd55cd17663d58a9d114b3023919571a6` |
| Ensemble (DN121 s42+s43+s44) | — (logit average of above 3) |

### Secondary candidates (declared in `docs/final_candidates.md`)
| Tag | Checkpoint SHA-256 |
|-----|--------------------|
| `resnet50_base_s42` | `4a0c22ba5e04825a49669d4c7c9abf6ef2452ec6acd6993760960deddaddd0ea` |
| `resnet50_base_s43` | `185413d1bb5912f065a0e9d89c3b16fcd139e01254ce33a834d2217b32ba39d1` |
| `resnet50_base_s44` | `d7961572921d6e5aa577f8f36d01f3ee9ffac5d8311eef241013dd87db59aa7e` |
| `efficientnet_b0_base_s42` | `50260feee5c1b83389a9b22570d4fe8e5a71f23c76423bcbea5df3d7ab949021` |
| `efficientnet_b0_base_s43` | `1b438ebb6259a2fd2e23f10bc530b309b5cef70476b538f7d61620edb71f72f6` |
| `efficientnet_b0_base_s44` | `53b386f1d8d55dd14726cff832467a6412eb7d5fc16cd7a3a3adc46c6ce1d4a3` |

All 10 models are the same frozen checkpoints evaluated on the primary (OAI-derived) test set.

---

## 5. Temperature scaling

Each model's temperature T was fit on the OAI-derived validation set and stored in `temperature.json` / `outputs/results/ensemble_temperature.json`. **The same T values are reused for external evaluation without refitting.** No hyperparameter tuning is permitted on the external dataset.

---

## 6. Metrics

Same metric suite as Phase 5 (see `docs/phase5_protocol.md`):
- Accuracy, macro-F1, QWK (quadratic weighted kappa), MAE, within-one accuracy
- Per-class precision, recall, F1
- One-vs-rest AUC
- ECE (after temperature scaling)
- Early-OA metrics (KL0 vs KL1; KL≤1 vs KL≥2) — same definitions as Phase 5 §3

**Bootstrap CIs: image-level** (no patient IDs in the external dataset).
State explicitly in all reports that CIs are image-level, not patient-level.
10 000 resamples, seed 42.

No significance claims are made between close results.

---

## 7. Evaluation procedure

### Safety contract (same as `scripts/evaluate_test.py`)
- Requires an explicit `--confirm-external` flag.
- Verifies SHA-256 of each `best.pt` against the FROZEN_HASHES table before evaluation.
- Requires a clean git working tree (`assert_working_tree_clean()`).
- Refuses to overwrite existing external result files (hard guard, same as test-set guard).
- Results saved with git commit hash and checkpoint SHA-256.
- Reuses existing `temperature.json` without refitting.

### Evaluation is performed exactly once per model per label set
No re-evaluation, no model or threshold changes after seeing external results.

### Result file naming (proposed)
- `outputs/runs/<tag>/metrics_external_primary.json` — agreement subset labels
- `outputs/runs/<tag>/metrics_external_e1.json` — Expert-I labels
- `outputs/runs/<tag>/metrics_external_e2.json` — Expert-II labels
- `outputs/results/ensemble_external_primary.json` — ensemble, agreement subset

### Script
A new script `scripts/evaluate_external.py` (or add `--external` to `evaluate_test.py`)
will implement the above. It must be written and committed **before** any model run,
and the user must approve this protocol document first.

---

## 8. Reporting

External results are reported as:
- Supplementary comparison to primary test-set results (not a replacement).
- Domain gap is explicitly noted: external images are thin strips (≈ 300 × 162 px)
  pre-cropped from full radiographs; primary training images are full or near-full
  knee radiographs. This gap limits comparability.
- No claims of generalisability beyond these two datasets.
- Results are not used to select, modify, or retrain any model.

---

## 9. Prerequisites checklist (before any model run)

- [ ] User approves preprocessing method (pad-to-square, no CLAHE)
- [ ] User approves this protocol document
- [ ] `scripts/evaluate_external.py` written and committed
- [ ] Git working tree clean
- [ ] All 10 `best.pt` files present and SHA-256 verified

**Do not run any model on the external dataset until all five boxes are checked.**
