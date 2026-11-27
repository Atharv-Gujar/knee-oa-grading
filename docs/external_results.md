# External Evaluation Results — Gornale & Patravali 2020

**Status:** Results obtained. Protocol was frozen at commit `4627160` before the
run; it was not changed after seeing results.
**Evaluation commit:** `99dab72` (HEAD at time of run; see `primary.json`).
**Run timestamp:** 2026-11-25T11:24:23 UTC (single run, not repeated).
**Disclaimer:** Research prototype. NOT a diagnostic tool. These numbers are from
a single external dataset with different geometry, preprocessing, class
distribution, and labelling conventions from the OAI-derived training set.
Do NOT compare them directly with main test-set results.

---

> [!IMPORTANT]
> **Deviation — results from a non-declared candidate.** The first external
> run (2026-11-25T11:24 UTC, commit `ee6fc66`) combined all 9 frozen tags
> (3×DenseNet-121 + 3×ResNet-50 + 3×EfficientNet-B0) into ONE logit average
> and applied the DenseNet-121 ensemble temperature T=1.3746 to the mixture —
> this is not a declared candidate and the temperature was not fitted for that
> model set. These results were seen before the corrected per-candidate run.
> See §0 and docs/experiment_log.md for the full deviation record.
> The corrected results (10 declared candidates × 6 sets) will be in
> `outputs/results/external/protocol_candidates/` after the next run.

## 0. Deviation record

**Date:** 2026-11-25. **First-run commit:** `ee6fc66`.

The `--all-candidates` flag had a bug: instead of evaluating each declared
candidate separately, it loaded all 9 model tags together and averaged their
logits into one combined prediction, then applied the DenseNet-121 ensemble
temperature T=1.3746 (which was fitted only for s42+s43+s44) to the mixture.

The declared candidates are:
1. `densenet121_base_s42` (single model, own T)
2. `densenet121_base_s43` (single model, own T)
3. `densenet121_base_s44` (single model, own T)
4. `densenet121_ensemble` (s42+s43+s44, `ensemble_temperature.json` T=1.3746)
5. `resnet50_base_s42` (single model, own T)
6. `resnet50_base_s43` (single model, own T)
7. `resnet50_base_s44` (single model, own T)
8. `efficientnet_b0_base_s42` (single model, own T)
9. `efficientnet_b0_base_s43` (single model, own T)
10. `efficientnet_b0_base_s44` (single model, own T)

The deviation-run JSON files in `outputs/results/external/all_candidates/`
are **retained unchanged** with a `DEVIATION_NOTE.txt`. They must not be
used as protocol results. The results in §§1–5 below are from this deviation
run and are marked as such; they will be superseded by the corrected run.

---

## 1. What the printed summary refers to

The summary line reported by the user:

> primary bal_acc 0.3637, macro-F1 0.3135, QWK 0.4581;
> SA-2 (centre crop) bal_acc 0.4032, macro-F1 0.3405, QWK 0.5964

Both figures are from the **deviation run** described in §0 — a 9-model mixture
(all 9 frozen tags combined, DenseNet-121 ensemble temperature T=1.3746 applied).
This is **not a declared candidate**. The numbers are reported here only as the
observed deviation-run output; they will be superseded by the corrected
per-candidate results.

> [!IMPORTANT]
> The JSON files in `outputs/results/external/all_candidates/` have
> `is_ensemble: true` and list all 9 `tags`. There are no per-declared-candidate
> result files there. The corrected results go to
> `outputs/results/external/protocol_candidates/<label>/`.

---

## 2. Results — primary set (n = 1 566, pad-black-to-square geometry)

All metrics are for the ensemble. Bootstrap 95% CI uses 2 000 radiograph-level
resamples (no patient IDs; CIs may be too narrow).

| Metric | Point | 95% CI lo | 95% CI hi |
|---|---|---|---|
| Balanced accuracy | 0.3637 | 0.338 | 0.388 |
| Macro-F1 | 0.3135 | 0.293 | 0.333 |
| QWK | 0.4581 | 0.427 | 0.486 |
| MAE (grades) | 1.105 | 1.066 | 1.148 |
| Within-one accuracy | 0.6341 | 0.610 | 0.656 |

### Per-class recall (primary)

| Grade | Recall |
|---|---|
| 0 Normal | 0.243 |
| 1 Doubtful | 0.011 |
| 2 Mild | 0.420 |
| 3 Moderate | 0.596 |
| 4 Severe | 0.549 |

> Grade 1 recall (0.011) is near-zero. The model predicts almost no images as
> KL1, pushing them to KL0 or KL2.

### Early-OA metrics (primary)

| Analysis | Sensitivity | Specificity | AUC |
|---|---|---|---|
| KL0 vs KL1 | 0.968 | 0.243 | 0.155 |
| KL0/1 vs KL2+ | 0.979 | 0.157 | 0.808 |

The KL0 vs KL1 AUC (0.155) means the score ranks KL1 images **below** KL0
images in this set — i.e. images the expert labelled KL1 receive lower
"probability of being KL1" scores than images labelled KL0. Untested
explanations: (a) the model's KL1 boundary was trained on OAI images where
KL1 is defined by subtle joint-space narrowing against a backdrop of normal
knees; in the external strip images, the visual cue at the KL0/KL1 boundary
may differ (different field of view, bilateral joint context, scanner contrast);
(b) the near-zero KL1 recall (0.011) means almost all images — including true
KL1 — receive high KL0 probability, making the KL0/KL1 score uninformative as
a ranking; (c) the external KL0/KL1 label assignments may use a different
radiographic convention than the OAI-derived training labels.
This metric is not meaningful for a model that predicts KL1 for only 1% of cases.

---

## 3. Results — SA-2 (centre-crop to square, n = 1 566)

| Metric | Point | 95% CI lo | 95% CI hi |
|---|---|---|---|
| Balanced accuracy | 0.4032 | 0.381 | 0.427 |
| Macro-F1 | 0.3405 | 0.319 | 0.363 |
| QWK | 0.5964 | 0.564 | 0.630 |
| MAE (grades) | 0.888 | 0.847 | 0.928 |
| Within-one accuracy | 0.7880 | 0.768 | 0.808 |

### Per-class recall (SA-2)

| Grade | Recall |
|---|---|
| 0 Normal | 0.525 |
| 1 Doubtful | 0.017 |
| 2 Mild | 0.425 |
| 3 Moderate | 0.749 |
| 4 Severe | 0.301 |

SA-2 shows higher balanced accuracy (+4.0 pp), QWK (+13.8 pp), and within-one
accuracy (+15.4 pp) relative to primary. Grade 1 recall remains near-zero.

### Early-OA metrics (SA-2)

| Analysis | Sensitivity | Specificity | AUC |
|---|---|---|---|
| KL0 vs KL1 | 0.821 | 0.525 | 0.264 |
| KL0/1 vs KL2+ | 0.927 | 0.400 | 0.883 |

---

## 4. Sensitivity analysis sets

| Set | n | Bal acc | Macro-F1 | QWK | MAE | Within-1 | Δ Bal acc vs primary |
|---|---|---|---|---|---|---|---|
| **Primary** | 1 566 | 0.3637 | 0.3135 | 0.4581 | 1.105 | 0.634 | — |
| SA-1 (no I;16) | 1 506 | 0.3647 | 0.3128 | 0.4618 | 1.103 | 0.637 | +0.001 |
| **SA-2 (centre crop)** | 1 566 | 0.4032 | 0.3405 | 0.5964 | 0.888 | 0.788 | +0.040 |
| SA-3 (deduplicated) | 1 233 | 0.3608 | 0.2971 | 0.4515 | 1.125 | 0.633 | −0.003 |
| E-I secondary | 1 576 | 0.3627 | 0.3118 | 0.4558 | 1.111 | 0.630 | −0.001 |
| E-II secondary | 1 577 | 0.3636 | 0.3128 | 0.4577 | 1.105 | 0.637 | −0.001 |

**Observations (no causal claims):**
- SA-1 (removing the 60 I;16-bit images from the primary) changes results by
  less than 0.2 pp across all metrics — the 16-bit subset does not drive
  performance in either direction.
- SA-2 (centre crop) consistently outperforms the primary on all headline
  metrics. The effect is largest for QWK (+13.8 pp) and within-one (+15.4 pp).
- SA-3 (deduplicated, n=1 233) is marginally lower than primary across the
  board; near-duplicate pairs do not appear to inflate primary metrics.
- E-I and E-II secondary sets (which include the 10–11 between-expert label
  differences) are within rounding of the primary on all metrics.

---

## 5. Drop relative to the main test set

> [!IMPORTANT]
> These datasets differ in geometry, source, preprocessing, class mix, and
> labelling conventions. The numbers below are for context only and must not be
> interpreted as measuring generalisation in a controlled sense.

| Metric | Main test set (OAI, n=1 656) | External primary (n=1 566) | Δ |
|---|---|---|---|
| Macro-F1 | 0.710 | 0.314 | −0.396 |
| QWK | 0.851 | 0.458 | −0.393 |
| Balanced accuracy | ≈ macro recall 0.715\* | 0.364 | ≈ −0.351 |
| MAE | 0.332 | 1.105 | +0.773 |
| Within-one accuracy | 0.957 | 0.634 | −0.323 |

\*Main test `ensemble_test.json` reports `accuracy` (0.711) and per-class
recall; balanced accuracy is approximated from the per-class recall values
(KL0=0.817, KL1=0.395, KL2=0.709, KL3=0.816, KL4=0.765 → mean ≈ 0.700).

The drops across all metrics are large. No causal explanation is offered here;
hypotheses are listed in §6.

---

## 6. Pre-declared analyses and hypotheses (untested)

The following hypotheses were listed in the protocol before evaluation and
remain untested. They are offered as potential explanations, not conclusions.

### 6.1 Domain shift (imaging pipeline and population)
The external dataset originates from a different imaging facility, scanner
make, and patient population. X-ray exposure, beam energy, and detector
characteristics all affect pixel intensity distributions. The per-channel mean
after normalisation for external images (R ≈ −1.04, G ≈ −0.93, B ≈ −0.70)
differs substantially from OAI val images (R ≈ +0.73, G ≈ +0.88, B ≈ +1.09),
which is consistent with a different global intensity range in the external
images. *Untested hypothesis: intensity domain shift depresses performance.*

### 6.2 Strip geometry vs cropped knee
External images are **162×300 px wide strips** (landscape), containing what
appears to be both knee condyles with surrounding tissue. OAI training images
are square crops of a single knee joint. The pad-black-to-square geometry
(primary) adds large black borders to fill the vertical dimension; the model
was not trained on images with black padding.

**Measured (read-only, 40 external images):**
- Black-padding fraction in the 224×224 primary input: **46.0%** of pixels are
  zero (black). The 162×300 image is resized to fit the 224-wide frame
  (new height ≈ 121 px), leaving 103 px of black padding top+bottom.
- Native mean pixel intensity before normalisation:
  external 122.2 ± 11.8 (0–255) vs OAI val 158.0 ± 26.4.
  This is a 36-count difference in absolute pixel brightness — a combination
  of scanner exposure and image content differences that is separate from the
  padding effect.

SA-2 (centre crop, which removes the borders) shows the largest improvement
(+13.8 pp QWK), suggesting geometry is a material factor. *Untested hypothesis:
the 46% black-pad area disrupts spatial features the model relies on.*

### 6.3 Intensity and contrast differences
External pixel maxima reach as low as 199 (G0, sample 1) while OAI images
span closer to 0–255 after CLAHE (not applied to external images). The
`load_as_uint8` P1–P99 rescaling maps the input dynamic range to 0–255 per
image, which may alter the relative contrast between bone and soft tissue
compared to training images. *Untested hypothesis: intensity rescaling
incompletely compensates for scanner-level contrast differences.*

### 6.4 Labelling conventions and KL1 ambiguity
Grade KL1 ("doubtful OA") is the most inter-rater variable KL grade in the
literature. The external dataset labels were assigned by two annotators; the
primary set uses the consensus label (Expert-I where both agree). The near-zero
KL1 recall (0.011) suggests the model's learned KL1 boundary does not
generalise. *Untested hypothesis: the KL1 decision boundary is dataset-specific
and does not transfer.*

### 6.5 Class distribution mismatch
The external primary set has 29.9% KL0 and 29.9% KL1 (combined 59.8% early
OA), while the OAI training set is dominated by KL0 (~40%) and has fewer KL3/4
cases. Grade 4 is 13.2% of the external set vs ~3% of the OAI test set.
*Untested hypothesis: the model is miscalibrated for the external class mix,
biasing predictions toward grades seen more frequently at training time.*

---

## 7. Pipeline sanity check (no model)

**Date:** 2026-11-25. No model was run; this check was read-only.

**External images:** 162×300 px, uint8, 1-channel grayscale (no 16-bit images
found in the sample). No RGB or RGBA images found in the 8 inspected samples.

**Pipeline trace (pad-black-to-square / primary):**
- `load_as_uint8`: returns (162, 300) uint8 — correct 2-D output.
- `pad_black_to_square(224)`: output (224, 224, 3) uint8 — pads the short
  vertical dimension with black and resizes; all 3 channels identical before
  normalisation.
- `to_tensor`: output (3, 224, 224) float32 — applies ImageNet normalise.
  After normalise, R/G/B differ because ImageNet mean and std are
  channel-specific; this is correct and expected.

**Pipeline trace (centre-crop / SA-2):**
- `centre_crop_to_square(224)`: output (224, 224, 3) uint8 — takes the central
  162×162 square and resizes to 224×224; no black padding.

**Per-channel mean/std after normalisation (8 external images, primary geometry):**

| Channel | Mean | Std |
|---|---|---|
| R | −1.036 | 1.320 |
| G | −0.930 | 1.349 |
| B | −0.703 | 1.343 |

Compare with OAI val images (same pipeline, 8 images):

| Channel | Mean | Std |
|---|---|---|
| R | +0.730 | 1.014 |
| G | +0.875 | 1.036 |
| B | +1.094 | 1.032 |

The external images are substantially darker (lower normalised values) than the
OAI training distribution. This intensity offset is a data property, not a
preprocessing bug.

**16-bit handling:** No 16-bit images found in the 8 inspected external samples
(all uint8). The `load_as_uint8` P1–P99 rescaling code path for uint16 was not
exercised on these images. SA-1 removes the 60 images flagged as I;16 in the
audit; their effect on primary metrics is <0.2 pp (see §4).

**Channel order:** OpenCV loads as BGR; `load_as_uint8` returns grayscale (2-D),
so channel order is not relevant for the external images.

**No bugs found.** Visual grid saved to
`outputs/figures/external_vs_oai_pipeline_grid.png`.

---

*Generated 2026-11-25. No model was retrained or retuned after seeing these results.*
