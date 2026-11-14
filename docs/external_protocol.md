# External Evaluation Protocol — Gornale & Patravali 2020

**Status:** DRAFT — awaiting user approval before any model evaluation.
**Date written:** 2026-11-14 (revised from v1)
**Prerequisite:** `docs/data_audit_external.md` (v3) must be accepted and preprocessing approved.

---

## 1. Dataset summary

- **Dataset:** Gornale & Patravali 2020, CC BY 4.0, DOI 10.17632/t9ndx37v5h.1
- **Structure:** Two annotation sets (Expert-I and Expert-II), each 1 650 images.
- **Pixel-verified one-to-one matched pairs:** 1 459
- **Agreement subset (primary labels):** 1 450 images (both experts agree, unambiguous match)
- **Disagreements:** 9 images (Expert-I G0 → Expert-II G1)
- **Ambiguous matches:** 191 (intra-expert duplicates; excluded from primary set)
- **No patient IDs** — bootstrap CIs are image-level (see §6)

### Class distribution (primary agreement subset, n=1 450)

| Grade | n | % |
|-------|---|---|
| 0 Normal | 420 | 29.0 |
| 1 Doubtful | 451 | 31.1 |
| 2 Mild | 201 | 13.9 |
| 3 Moderate | 174 | 12.0 |
| 4 Severe | 204 | 14.1 |

> [!IMPORTANT]
> Grade 4 is 14.1% here vs ≈ 3% in the primary OAI-derived training set. Grade 2–4 are
> over-represented relative to training. **Do not compare accuracy between this dataset and the
> primary test set** — accuracy depends on class mix. Use balanced accuracy (macro recall),
> macro-F1, QWK, and MAE instead.

---

## 2. Label sets

### Primary evaluation (used for all headline results)
**Agreement subset** (n=1 450): images where both experts assign the same grade via pixel-verified matching.

### Secondary evaluation (reported separately; not used for model comparison or selection)
- **Expert-I labels only** (n=1 650): use Expert-I grade for all images including ambiguous.
- **Expert-II labels only** (n=1 650): use Expert-II grade for all images.

For ambiguous images (191), use each expert's own label for that expert's secondary set.

---

## 3. Preprocessing

> [!WARNING]
> **Awaiting user approval.** See geometry grids in
> `outputs/figures/external_audit_v3/geometry_grade{0-4}.png`.
> Do NOT evaluate any model until the user selects a preprocessing option.

**CLAHE is NOT applied** (models were trained with `clahe=False`).

Options shown in geometry grids (each at 224×224):

| Option | Description | What it loses |
|--------|-------------|---------------|
| A. Pad black | Pad to square with black borders (symmetric), resize 224×224 | Black borders differ from training distribution |
| B. Pad edge | Pad with replicated edge pixels, resize 224×224 | Edge repetition creates unnatural frame |
| C. Centre crop | Crop central square, resize 224×224 | Loses left/right edges of joint space (images are wider than tall) |
| D. Stretch | Direct resize 224×224 | Distorts anatomy: horizontal compression ≈ 1.85× |

**16-bit (I;16) images:** clip to [p1, p99] per image (p99 ≈ 48 427), rescale to uint8 [0, 255].
Justification: chosen by histogram matching to training images, not model accuracy.
See `docs/data_audit_external.md §C.5` and `outputs/figures/external_audit_v3/intensity_histograms.png`.

**Normalisation:** ImageNet mean/std (same as training).

This preprocessing is fixed before any model run and cannot be changed after the first evaluation.

---

## 4. Models to evaluate

Same frozen candidates as the primary test set (see `docs/final_candidates.md`).

### Primary candidates
| Tag | Checkpoint SHA-256 |
|-----|--------------------|
| `densenet121_base_s42` | `c8e18a23ac13fe08cc3d1197bc382f6d7581f65cb90305cd6af49a754b458eb4` |
| `densenet121_base_s43` | `e60db608bc47d10163ee52ba53aab26bd3c30b0d6d8623b7271413b53bf43b30` |
| `densenet121_base_s44` | `982c64441f9663338469b175870477ecd55cd17663d58a9d114b3023919571a6` |
| Ensemble (DN121 s42+s43+s44) | — logit average |

### Secondary candidates
| Tag | Checkpoint SHA-256 |
|-----|--------------------|
| `resnet50_base_s42` | `4a0c22ba5e04825a49669d4c7c9abf6ef2452ec6acd6993760960deddaddd0ea` |
| `resnet50_base_s43` | `185413d1bb5912f065a0e9d89c3b16fcd139e01254ce33a834d2217b32ba39d1` |
| `resnet50_base_s44` | `d7961572921d6e5aa577f8f36d01f3ee9ffac5d8311eef241013dd87db59aa7e` |
| `efficientnet_b0_base_s42` | `50260feee5c1b83389a9b22570d4fe8e5a71f23c76423bcbea5df3d7ab949021` |
| `efficientnet_b0_base_s43` | `1b438ebb6259a2fd2e23f10bc530b309b5cef70476b538f7d61620edb71f72f6` |
| `efficientnet_b0_base_s44` | `53b386f1d8d55dd14726cff832467a6412eb7d5fc16cd7a3a3adc46c6ce1d4a3` |

---

## 5. Temperature scaling

Each model's temperature T was fit on the OAI-derived validation set (see `temperature.json` per model). **The same T values are reused for external evaluation without refitting.** No hyperparameter tuning is permitted on the external dataset.

---

## 6. Metrics

Report all of the following. **Do NOT report accuracy as the primary metric** (class mix differs from training).

### Primary metrics
| Metric | Why |
|--------|-----|
| **Balanced accuracy (macro recall)** | Accounts for class imbalance; directly comparable across datasets |
| **Macro-F1** | Same rationale |
| **QWK** (quadratic weighted kappa) | Ordinal agreement |
| **MAE** (mean absolute error in grades) | Ordinal error magnitude |
| **Within-one accuracy** | Clinical tolerance |

### Per-class metrics
Per-class precision, recall, F1, and support — required because the class mix differs substantially from training.

### Early-OA metrics (same definitions as `docs/phase5_protocol.md §3`)
- KL0 vs KL1: sensitivity (KL1), specificity (KL0), AUC — subset where true ∈ {0, 1}
- KL≤1 vs KL≥2: sensitivity (KL≥2), specificity (KL≤1), AUC — all images

### Calibration
- ECE (after temperature scaling, out-of-sample on this dataset)

### Bootstrap CIs
- **Image-level** (10 000 resamples, seed 42)
- **Explicit caveat in all reports:** "There are no patient IDs in this dataset. Images may be from the same patient in multiple views. Image-level bootstrap CIs may therefore be too narrow."

### What NOT to do
- Do not compare accuracy with the primary test set results.
- Do not make significance claims between close results.
- Do not use external results to select, modify, or retrain any model.

---

## 7. Evaluation procedure

### Safety contract
- Requires explicit `--confirm-external` flag.
- Verifies SHA-256 of each `best.pt` against `FROZEN_HASHES` before evaluation.
- Requires a clean git working tree (`assert_working_tree_clean()`).
- Refuses to overwrite existing external result files (hard guard).
- Results saved with git commit hash and checkpoint SHA-256.
- Reuses existing `temperature.json` without refitting.

### File naming (proposed)
```
outputs/runs/<tag>/metrics_external_primary.json   — agreement subset labels
outputs/runs/<tag>/metrics_external_e1.json        — Expert-I labels
outputs/runs/<tag>/metrics_external_e2.json        — Expert-II labels
outputs/results/ensemble_external_primary.json     — ensemble, agreement subset
```

### Script
`scripts/evaluate_external.py` — to be written and committed **before** any model run.

---

## 8. Reporting

External results are:
- Supplementary to primary (OAI-derived) test set results, not a replacement.
- Domain gap noted: external images are thin strips (≈ 300×162 px); training images are full/near-full knee radiographs.
- Not used to generalise beyond these two datasets.
- Not used to select, modify, or retrain any model.
- The annotation process (independent vs sequential) is unknown; agreement figures are descriptive only.

---

## 9. Prerequisites checklist

- [ ] User approves `data_audit_external.md` (v3)
- [ ] User selects preprocessing option from geometry grids
- [ ] User approves this protocol document
- [ ] `scripts/evaluate_external.py` written and committed
- [ ] Git working tree clean
- [ ] All 10 `best.pt` files present and SHA-256 verified

**Do not evaluate any model until all five boxes are checked.**
