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

> [!WARNING]
> **Correction (2026-12-02):** the balanced-accuracy row and its footnote in this
> section contradicted each other (table: "≈ 0.715", Δ "≈ −0.351"; footnote: "≈ 0.700").
> Recomputed from `outputs/results/ensemble_test.json` (per-class recall is read from
> the file; balanced accuracy = mean of the five per-class recalls, so it is exact,
> not an approximation):
>
> `(0.816901 + 0.395270 + 0.709172 + 0.816143 + 0.764706) / 5 = 3.502193 / 5 = 0.7004`
>
> The correct main-test value is **0.7004** and the correct difference is
> 0.3637 − 0.7004 = **−0.337**. The value 0.715 has no source in any saved file.
> The other rows were checked against `ensemble_test.json` and are correct
> (macro-F1 0.7095, QWK 0.8514, MAE 0.3321, within-one 0.9571).
>
> **What this table actually compares:** the main-test column is the **DenseNet-121
> 3-seed ensemble** (`ensemble_test.json`). The external column is the **deviation-run
> 9-model mixture** (§0, `all_candidates/primary.json`), which is **not a declared
> candidate**. So this table compares two different models and is superseded by the
> per-candidate comparison in §2.5. It is kept only as a record of the first run.

> [!IMPORTANT]
> These datasets differ in geometry, source, preprocessing, class mix, and
> labelling conventions. The numbers below are for context only and must not be
> interpreted as measuring generalisation in a controlled sense.

| Metric | Main test set (OAI, n=1 656) | External primary (n=1 566) | Δ |
|---|---|---|---|
| Macro-F1 | 0.710 | 0.314 | −0.396 |
| QWK | 0.851 | 0.458 | −0.393 |
| Balanced accuracy | 0.7004\* | 0.3637 | −0.337 |
| MAE | 0.332 | 1.105 | +0.773 |
| Within-one accuracy | 0.957 | 0.634 | −0.323 |

\*Main test `ensemble_test.json` reports `accuracy` (0.711) and per-class
recall; balanced accuracy is the mean of the five per-class recall values
(KL0=0.8169, KL1=0.3953, KL2=0.7092, KL3=0.8161, KL4=0.7647 → mean = 0.7004; corrected 2026-12-02, see the Correction note above).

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
audit (60 radiographs with a 16-bit source file; see §2.6 correction); their
effect on primary metrics is <0.2 pp (see §4).

**Channel order:** OpenCV loads as BGR; `load_as_uint8` returns grayscale (2-D),
so channel order is not relevant for the external images.

**No bugs found.** Visual grid saved to
`outputs/figures/external_vs_oai_pipeline_grid.png`.

---

*Generated 2026-11-25. No model was retrained or retuned after seeing these results.*


---

## §2 — Corrected per-candidate results (protocol_candidates/, commit 6811504)

> [!IMPORTANT]
> The primary protocol was **not changed** after seeing any result. The sets,
> preprocessing, thresholds, temperature files and all candidate definitions
> are frozen at commit 4627160. These results were obtained after two startup
> crashes (deviation runs documented in §0); the evaluation code at the time
> of this run is commit 6143fab.

**What ran:** 10 declared candidates (9 single models + DenseNet-121 3-seed
ensemble) evaluated separately on all 6 protocol sets. Single models use their
own `temperature.json`; the ensemble uses `ensemble_temperature.json` (T=1.3746).
Atomic writes; skip-if-done. 60 JSON result files in
`outputs/results/external/protocol_candidates/`.

**Not saved in JSON files:** confusion matrices and predicted-class distributions
were not written by the evaluator. They cannot be reported without re-running,
which is not done here per instruction. Early-OA bootstrap CIs were also not
saved (only point estimates).

**Bootstrap CIs** (2000 samples, seed 42, stratified by content-SHA) cover
balanced accuracy, macro-F1, QWK, MAE and within-one accuracy only.

---

### §2.1 — Primary set (n=1566, pad-black 224×224)

#### Summary metrics with 95% bootstrap CIs

| Candidate | BalAcc | 95% CI | Macro-F1 | 95% CI | QWK | 95% CI | MAE | W1 |
|---|---|---|---|---|---|---|---|---|
| densenet121_base_s42 | 0.3329 | [0.3109, 0.3559] | 0.2955 | [0.2764, 0.3143] | 0.3997 | [0.3635, 0.4338] | 1.236 | 0.5932 |
| densenet121_base_s43 | 0.3342 | [0.3109, 0.3566] | 0.2914 | [0.2709, 0.3116] | 0.4107 | [0.3802, 0.4404] | 1.202 | 0.5996 |
| densenet121_base_s44 | 0.3138 | [0.2891, 0.3374] | 0.2826 | [0.2609, 0.3027] | 0.4360 | [0.4033, 0.4672] | 1.137 | 0.6411 |
| densenet121_ensemble | 0.3293 | [0.3055, 0.3533] | 0.2964 | [0.2758, 0.3156] | 0.4158 | [0.3815, 0.4495] | 1.193 | 0.6003 |
| resnet50_base_s42 | 0.3499 | [0.3251, 0.3740] | 0.2874 | [0.2667, 0.3056] | 0.3926 | [0.3628, 0.4230] | 1.215 | 0.5875 |
| resnet50_base_s43 | 0.3878 | [0.3631, 0.4119] | 0.3244 | [0.3029, 0.3442] | 0.4620 | [0.4309, 0.4912] | 1.073 | 0.6501 |
| resnet50_base_s44 | 0.3978 | [0.3738, 0.4223] | 0.3314 | [0.3093, 0.3524] | 0.4606 | [0.4295, 0.4910] | 1.077 | 0.6443 |
| efficientnet_b0_base_s42 | 0.3096 | [0.2841, 0.3339] | 0.2791 | [0.2536, 0.3013] | 0.4502 | [0.4148, 0.4825] | 1.066 | 0.7011 |
| efficientnet_b0_base_s43 | 0.3161 | [0.2920, 0.3411] | 0.2604 | [0.2402, 0.2799] | 0.3172 | [0.2830, 0.3510] | 1.356 | 0.5581 |
| efficientnet_b0_base_s44 | 0.3181 | [0.2927, 0.3419] | 0.2701 | [0.2465, 0.2917] | 0.4062 | [0.3712, 0.4389] | 1.107 | 0.6648 |

#### Per-class recall — primary set

| Candidate | KL0 | KL1 | KL2 | KL3 | KL4 |
|---|---|---|---|---|---|
| densenet121_base_s42 | 0.3006 | 0.0469 | 0.1644 | 0.4778 | 0.6748 |
| densenet121_base_s43 | 0.1791 | 0.0533 | 0.2603 | 0.5911 | 0.5874 |
| densenet121_base_s44 | 0.1706 | 0.0682 | 0.3470 | 0.5123 | 0.4709 |
| densenet121_ensemble | 0.2303 | 0.0554 | 0.2466 | 0.5222 | 0.5922 |
| resnet50_base_s42 | 0.2090 | 0.0043 | 0.3333 | 0.6059 | 0.5971 |
| resnet50_base_s43 | 0.2388 | 0.0064 | 0.5388 | 0.6256 | 0.5291 |
| resnet50_base_s44 | 0.2580 | 0.0064 | 0.5205 | 0.6650 | 0.5388 |
| efficientnet_b0_base_s42 | 0.2132 | 0.1173 | 0.4977 | 0.4384 | 0.2816 |
| efficientnet_b0_base_s43 | 0.2836 | 0.0192 | 0.2466 | 0.4877 | 0.5437 |
| efficientnet_b0_base_s44 | 0.1791 | 0.0235 | 0.6347 | 0.3842 | 0.3689 |

**Observation (no causal claim):** KL1 recall is near zero for most candidates.
On the main OAI test set KL1 recall ranges 0.18–0.40 (corrected; source: `metrics_test.json`); on this external set it
ranges 0.004–0.117. The class-distribution difference (primary set: 469/469/219/203/206
vs OAI test: 328/153/212/106/27) means balanced accuracy is computed over a
different grade mix and the figures are not directly comparable.

#### Early-OA metrics — primary set (point estimates only; no bootstrap CIs saved)

| Candidate | KL0v1 Sens | KL0v1 Spec | KL0v1 AUC | KL01v2+ Sens | KL01v2+ Spec | KL01v2+ AUC |
|---|---|---|---|---|---|---|
| densenet121_base_s42 | 0.8721 | 0.3006 | 0.2010 | 0.8519 | 0.3113 | 0.7314 |
| densenet121_base_s43 | 0.9531 | 0.1791 | 0.1844 | 0.9650 | 0.2228 | 0.7853 |
| densenet121_base_s44 | 0.9296 | 0.1706 | 0.1899 | 0.8949 | 0.2612 | 0.7075 |
| densenet121_ensemble | 0.9126 | 0.2303 | 0.1673 | 0.8806 | 0.2601 | 0.7620 |
| resnet50_base_s42 | 0.9701 | 0.2090 | 0.1938 | 0.9920 | 0.1247 | 0.7948 |
| resnet50_base_s43 | 0.9659 | 0.2388 | 0.1922 | 0.9729 | 0.1525 | 0.7761 |
| resnet50_base_s44 | 0.9680 | 0.2580 | 0.1919 | 0.9904 | 0.1535 | 0.7850 |
| efficientnet_b0_base_s42 | 0.8891 | 0.2132 | 0.2789 | 0.9045 | 0.3742 | 0.7963 |
| efficientnet_b0_base_s43 | 0.9126 | 0.2836 | 0.3159 | 0.9124 | 0.2271 | 0.7932 |
| efficientnet_b0_base_s44 | 0.9254 | 0.1791 | 0.2731 | 0.9506 | 0.1791 | 0.7513 |

**KL0v1 AUC note:** values in the range 0.17–0.32 indicate that KL1 images
tend to rank *below* KL0 images for the KL1 score, i.e. the models predominantly
predict KL0 for both groups. This reflects the near-zero KL1 recall seen above.
Untested explanations: labelling convention differences between OAI and this dataset;
class-distribution mismatch; domain shift in image characteristics.

---

### §2.2 — SA-2 set (n=1566, centre-crop 224×224, same radiographs as primary)

#### Summary metrics with 95% bootstrap CIs

| Candidate | BalAcc | 95% CI | Macro-F1 | 95% CI | QWK | 95% CI | MAE | W1 |
|---|---|---|---|---|---|---|---|---|
| densenet121_base_s42 | 0.3903 | [0.3662, 0.4147] | 0.3423 | [0.3189, 0.3654] | 0.5738 | [0.5418, 0.6043] | 0.914 | 0.7733 |
| densenet121_base_s43 | 0.4031 | [0.3786, 0.4274] | 0.3529 | [0.3293, 0.3749] | 0.6353 | [0.6067, 0.6634] | 0.857 | 0.7969 |
| densenet121_base_s44 | 0.3701 | [0.3482, 0.3923] | 0.3044 | [0.2824, 0.3266] | 0.6033 | [0.5720, 0.6335] | 0.887 | 0.7957 |
| densenet121_ensemble | 0.3988 | [0.3747, 0.4225] | 0.3363 | [0.3140, 0.3579] | 0.6114 | [0.5815, 0.6406] | 0.877 | 0.7874 |
| resnet50_base_s42 | 0.3613 | [0.3360, 0.3846] | 0.3005 | [0.2796, 0.3189] | 0.5051 | [0.4716, 0.5370] | 1.068 | 0.6986 |
| resnet50_base_s43 | 0.4078 | [0.3821, 0.4332] | 0.3518 | [0.3300, 0.3726] | 0.6001 | [0.5717, 0.6276] | 0.914 | 0.7612 |
| resnet50_base_s44 | 0.4029 | [0.3773, 0.4261] | 0.3403 | [0.3188, 0.3607] | 0.5648 | [0.5356, 0.5935] | 0.951 | 0.7356 |
| efficientnet_b0_base_s42 | 0.3252 | [0.3044, 0.3475] | 0.2819 | [0.2609, 0.3030] | 0.5533 | [0.5178, 0.5859] | 0.937 | 0.8014 |
| efficientnet_b0_base_s43 | 0.3781 | [0.3545, 0.4019] | 0.3444 | [0.3206, 0.3669] | 0.5425 | [0.5061, 0.5772] | 0.939 | 0.7861 |
| efficientnet_b0_base_s44 | 0.3753 | [0.3510, 0.3981] | 0.3318 | [0.3076, 0.3535] | 0.5642 | [0.5316, 0.5966] | 0.930 | 0.7797 |

#### Per-class recall — SA-2 set

| Candidate | KL0 | KL1 | KL2 | KL3 | KL4 |
|---|---|---|---|---|---|
| densenet121_base_s42 | 0.4136 | 0.0682 | 0.4840 | 0.6847 | 0.3010 |
| densenet121_base_s43 | 0.5501 | 0.0362 | 0.4247 | 0.6305 | 0.3738 |
| densenet121_base_s44 | 0.5608 | 0.0469 | 0.3927 | 0.7143 | 0.1359 |
| densenet121_ensemble | 0.5309 | 0.0213 | 0.4703 | 0.7044 | 0.2670 |
| resnet50_base_s42 | 0.3923 | 0.0021 | 0.4247 | 0.4828 | 0.5049 |
| resnet50_base_s43 | 0.4499 | 0.0171 | 0.5160 | 0.5172 | 0.5388 |
| resnet50_base_s44 | 0.4414 | 0.0043 | 0.5114 | 0.6059 | 0.4515 |
| efficientnet_b0_base_s42 | 0.4158 | 0.2132 | 0.2146 | 0.7094 | 0.0728 |
| efficientnet_b0_base_s43 | 0.4776 | 0.2026 | 0.2192 | 0.7143 | 0.2767 |
| efficientnet_b0_base_s44 | 0.4478 | 0.1450 | 0.2922 | 0.7488 | 0.2427 |

#### Early-OA metrics — SA-2 set

| Candidate | KL0v1 Sens | KL0v1 Spec | KL0v1 AUC | KL01v2+ Sens | KL01v2+ Spec | KL01v2+ AUC |
|---|---|---|---|---|---|---|
| densenet121_base_s42 | 0.8465 | 0.4136 | 0.2866 | 0.9045 | 0.4104 | 0.8236 |
| densenet121_base_s43 | 0.7612 | 0.5501 | 0.3300 | 0.9299 | 0.4542 | 0.8594 |
| densenet121_base_s44 | 0.7164 | 0.5608 | 0.3141 | 0.8917 | 0.5021 | 0.8348 |
| densenet121_ensemble | 0.7633 | 0.5309 | 0.2801 | 0.9045 | 0.4446 | 0.8539 |
| resnet50_base_s42 | 0.9424 | 0.3923 | 0.2185 | 0.9889 | 0.2313 | 0.8716 |
| resnet50_base_s43 | 0.8955 | 0.4499 | 0.2750 | 0.9841 | 0.3070 | 0.8683 |
| resnet50_base_s44 | 0.9126 | 0.4414 | 0.2669 | 0.9857 | 0.2740 | 0.8661 |
| efficientnet_b0_base_s42 | 0.7910 | 0.4158 | 0.3451 | 0.8917 | 0.6013 | 0.8676 |
| efficientnet_b0_base_s43 | 0.8060 | 0.4776 | 0.4480 | 0.8981 | 0.5448 | 0.8723 |
| efficientnet_b0_base_s44 | 0.7889 | 0.4478 | 0.3956 | 0.9427 | 0.4872 | 0.8661 |

---

### §2.3 — Architecture means (n=3 seeds, sample std)

#### Primary set

| Architecture | BalAcc | Macro-F1 | QWK | MAE | W1 |
|---|---|---|---|---|---|
| DenseNet-121 | 0.3270±0.0114 | 0.2899±0.0066 | 0.4155±0.0186 | 1.192±0.050 | 0.6113±0.0260 |
| ResNet-50 | 0.3785±0.0252 | 0.3144±0.0237 | 0.4384±0.0397 | 1.122±0.081 | 0.6273±0.0346 |
| EfficientNet-B0 | 0.3146±0.0044 | 0.2699±0.0093 | 0.3912±0.0677 | 1.176±0.157 | 0.6413±0.0743 |

Per-class recall — primary — mean±std:

| Architecture | KL0 | KL1 | KL2 | KL3 | KL4 |
|---|---|---|---|---|---|
| DenseNet-121 | 0.2168±0.0728 | 0.0561±0.0109 | 0.2572±0.0914 | 0.5271±0.0581 | 0.5777±0.1023 |
| ResNet-50 | 0.2353±0.0247 | 0.0057±0.0012 | 0.4642±0.1137 | 0.6322±0.0301 | 0.5550±0.0368 |
| EfficientNet-B0 | 0.2253±0.0533 | 0.0533±0.0554 | 0.4597±0.1968 | 0.4368±0.0517 | 0.3981±0.1335 |

#### SA-2 set

| Architecture | BalAcc | Macro-F1 | QWK | MAE | W1 |
|---|---|---|---|---|---|
| DenseNet-121 | 0.3878±0.0166 | 0.3332±0.0255 | 0.6041±0.0307 | 0.886±0.028 | 0.7886±0.0133 |
| ResNet-50 | 0.3907±0.0255 | 0.3309±0.0269 | 0.5566±0.0480 | 0.977±0.080 | 0.7318±0.0315 |
| EfficientNet-B0 | 0.3595±0.0298 | 0.3194±0.0330 | 0.5533±0.0109 | 0.935±0.005 | 0.7891±0.0112 |

---

### §2.4 — SA-1 and SA-3 results (BalAcc and QWK, primary protocol only)

> **Correction (2026-12-02):** the original text here said SA-1 "removes cross-expert exact
> duplicates". That was wrong. SA-1 removes the **60 primary-set radiographs whose source
> file is 16-bit** (builder: `sa1 = [i for i in primary if not i["is_i16"]]` in
> `scripts/evaluate_external.py`, where `is_i16` means OpenCV reads the file as uint16).
> See §2.6 for the exact breakdown. n = 1566 − 60 = 1506.

SA-1 removes the 60 primary-set radiographs with a 16-bit source file (n=1506).
SA-3 merges near-duplicate groups by pairwise correlation (1261 groups → 1233 kept).

| Candidate | SA-1 BalAcc | SA-1 QWK | SA-3 BalAcc | SA-3 QWK |
|---|---|---|---|---|
| densenet121_base_s42 | 0.3336 | 0.4001 | 0.3370 | 0.3941 |
| densenet121_base_s43 | 0.3338 | 0.4119 | 0.3307 | 0.4083 |
| densenet121_base_s44 | 0.3135 | 0.4404 | 0.3188 | 0.4455 |
| densenet121_ensemble | 0.3283 | 0.4213 | 0.3360 | 0.4265 |
| resnet50_base_s42 | 0.3507 | 0.3992 | 0.3409 | 0.3870 |
| resnet50_base_s43 | 0.3919 | 0.4664 | 0.3824 | 0.4589 |
| resnet50_base_s44 | 0.4004 | 0.4655 | 0.3850 | 0.4537 |
| efficientnet_b0_base_s42 | 0.3118 | 0.4505 | 0.3131 | 0.4398 |
| efficientnet_b0_base_s43 | 0.3174 | 0.3209 | 0.3181 | 0.3383 |
| efficientnet_b0_base_s44 | 0.3168 | 0.4093 | 0.3180 | 0.4146 |

SA-1 and primary figures are nearly identical for all candidates, consistent
with the 60 removed duplicates being a small fraction of n=1566.
SA-3 results are similarly close to primary, suggesting near-duplicate merging
has limited effect on aggregate metrics at this group size.

---

### §2.5 — Comparison with main test set

> [!WARNING]
> **Correction (2026-11-29):** The per-candidate table and architecture means in
> this section were rewritten after a data-source error was found.
> The original table (committed in `3c633d1`) read per-candidate metrics from
> `outputs/runs/*/metrics.json`, which is the **validation-set** metrics file
> written during training. The correct file is `outputs/runs/*/metrics_test.json`.
> The two files have different keys (`quadratic_weighted_kappa` vs `qwk`) and
> different numerical values; using the wrong file produced systematically lower
> Macro-F1 and QWK figures and incorrect per-class recalls.
> The KL1 recall range quoted in §2.3 as "0.21–0.33" was also derived from the
> wrong file; the correct range (all 9 models, `metrics_test.json`) is **0.18–0.40**.
> The table and all derived figures below have been replaced with values from
> `metrics_test.json`. No model was re-run. The external results (§2.1–§2.4) are
> unaffected.

> [!NOTE]
> The main test set is from the OAI-derived split (n=1 656, `data/raw/test/`). The
> external dataset is Gornale & Patravali 2020 (n=1 566 primary set). These differ
> in image source, preprocessing, class distribution and labelling conventions.
> Numbers are **not directly comparable**; this table is provided for context only.

**Main test-set metrics (OAI-derived, n=1 656, 9 single-model candidates, source: `metrics_test.json`):**

| Candidate | Macro-F1 | QWK | MAE | W1 | KL0 recall | KL1 recall | KL2 recall | KL3 recall | KL4 recall |
|---|---|---|---|---|---|---|---|---|---|
| densenet121_base_s42 | 0.6979 | 0.8423 | 0.3539 | 0.9583 | 0.7731 | 0.3818 | 0.7025 | 0.7982 | 0.7843 |
| densenet121_base_s43 | 0.6912 | 0.8415 | 0.3599 | 0.9541 | 0.7700 | 0.3615 | 0.6890 | 0.8386 | 0.8235 |
| densenet121_base_s44 | 0.6942 | 0.8321 | 0.3647 | 0.9499 | 0.7950 | 0.4020 | 0.6622 | 0.7848 | 0.7451 |
| resnet50_base_s42 | 0.6547 | 0.8247 | 0.3859 | 0.9372 | 0.8482 | 0.1757 | 0.7025 | 0.7668 | 0.8235 |
| resnet50_base_s43 | 0.6640 | 0.8140 | 0.3943 | 0.9275 | 0.8560 | 0.2466 | 0.6622 | 0.7399 | 0.8235 |
| resnet50_base_s44 | 0.6705 | 0.8293 | 0.3756 | 0.9402 | 0.8513 | 0.2432 | 0.6846 | 0.7578 | 0.8235 |
| efficientnet_b0_base_s42 | 0.6318 | 0.7768 | 0.4511 | 0.9149 | 0.8075 | 0.2534 | 0.5973 | 0.7220 | 0.6667 |
| efficientnet_b0_base_s43 | 0.6341 | 0.7747 | 0.4559 | 0.9088 | 0.8153 | 0.2703 | 0.5727 | 0.7265 | 0.7647 |
| efficientnet_b0_base_s44 | 0.6438 | 0.7830 | 0.4475 | 0.9149 | 0.7919 | 0.2568 | 0.5996 | 0.7489 | 0.7843 |

DenseNet-121 ensemble (3 seeds, `ensemble_test.json`, n=1 656): Macro-F1 0.7095, QWK 0.8514, KL1 recall 0.3953.

**Architecture means ± sample std (n=3 seeds) — main test set vs external primary set (Macro-F1 / QWK):**

| Architecture | Test Macro-F1 | Ext Primary Macro-F1 | Test QWK | Ext Primary QWK |
|---|---|---|---|---|
| DenseNet-121 | 0.6944±0.0033 | 0.2899±0.0066 | 0.8387±0.0057 | 0.4155±0.0186 |
| ResNet-50 | 0.6631±0.0080 | 0.3144±0.0237 | 0.8227±0.0079 | 0.4384±0.0397 |
| EfficientNet-B0 | 0.6366±0.0063 | 0.2699±0.0093 | 0.7781±0.0043 | 0.3912±0.0677 |

**Possible contributors to the gap** (untested hypotheses — no causal claim):
- Domain shift: OAI images are from a large US cohort with consistent acquisition;
  Gornale & Patravali images are from a different scanner and population.
- Intensity difference: external native pixel mean 122.2 ± 11.8 vs OAI validation
  mean 158.0 ± 26.4; black-pad fraction ~46% in the 224×224 primary input.
- Strip geometry: external images are 162×300 px; after pad-black the content
  occupies a 121×224 pixel strip inside the 224×224 frame. The models were
  trained on square 224×224 OAI crops with no large black borders.
- KL1 labelling convention: "doubtful" OA carries the highest inter-rater
  variability in the KL scale; labelling conventions may differ between OAI
  and the expert annotators of this dataset.
- Class distribution mismatch: external primary is 469/469/219/203/206 (balanced
  at the low end), vs OAI test 328/153/212/106/27 (skewed toward low grades).

**Comparison with deviation run (§0, all_candidates/, undeclared 9-model mixture):**

The deviation run reported: BalAcc 0.3637, macro-F1 0.3135, QWK 0.4581, MAE 1.105,
W1 0.634. The mixture used an uncalibrated temperature (DenseNet-121 ensemble
temperature T=1.3746 applied to a 9-architecture mix). These figures were seen
before the corrected run and cannot be used as a declared result.

---

### §2.6 — 16-bit file count reconciliation

> [!NOTE]
> This corrects two earlier inconsistent claims: (a) the audit log stated
> "80 uint16 per expert folder, all in grade 0"; (b) a later scan reported
> "162 uint16 files, all in Expert-II grade 0". Both were incorrect.

**Scan method:** PIL `Image.open()` mode check. Mode `'I'` indicates a 16-bit PNG
loaded into a 32-bit integer container by PIL. Mode `'L'` or `'RGB'` indicates 8-bit.
Total dataset: 3300 PNG files across both expert folders.

**Counts by expert and grade folder:**

| Expert | Grade folder | uint8 | uint16 | Total |
|---|---|---|---|---|
| MedicalExpert-I | 0Normal | 477 | 37 | 514 |
| MedicalExpert-I | 1Doubtful | 470 | 7 | 477 |
| MedicalExpert-I | 2Mild | 211 | 21 | 232 |
| MedicalExpert-I | 3Moderate | 206 | 15 | 221 |
| MedicalExpert-I | 4Severe | 206 | 0 | 206 |
| MedicalExpert-II | 0Normal | 467 | 36 | 503 |
| MedicalExpert-II | 1Doubtful | 480 | 8 | 488 |
| MedicalExpert-II | 2Mild | 211 | 21 | 232 |
| MedicalExpert-II | 3Moderate | 206 | 15 | 221 |
| MedicalExpert-II | 4Severe | 206 | 0 | 206 |
| **TOTAL** | | **3140** | **160** | **3300** |

**Key findings:**

- **160 uint16 files total** (not 80, not 162): 80 in Expert-I, 80 in Expert-II.
  The earlier "80 per folder, all grade 0" claim was partly correct in count but
  wrong about grade distribution.
- **uint16 files appear in KL0–KL3 only; KL4 (Severe) is entirely uint8** in
  both expert folders.
- **Grade 0 (Normal)** has the most uint16 files (37 + 36 = 73), but uint16
  images also appear in grades 1, 2 and 3.
- **Grades 2 and 3** have the same uint16 counts in Expert-I and Expert-II
  (21 and 15 respectively), and the filenames are identical, confirming
  these are the same underlying radiographs annotated by both experts.
- The earlier "162 files, all in Expert-II grade 0" figure arose from a
  scan that incorrectly counted the directory-level depth and attributed
  all Expert-II files to one folder.

> [!WARNING]
> **Correction (2026-12-02):** the paragraph that was here said SA-1 is a
> content-SHA de-duplication step that is "separate from the 16-bit count". That was
> wrong; it is the **16-bit** exclusion, as `docs/external_protocol.md` §4 and
> `docs/data_audit_external.md` §5 always said. Verified read-only on 2026-12-02 with
> the real set builder (`build_evaluation_sets`) and the manifest. Results:
>
> | Quantity | Value |
> |---|---|
> | File entries read by PIL as mode `I;16` | 160 (80 Expert-I + 80 Expert-II); matches the table above |
> | Distinct I;16 radiographs (content SHA) | **60** (the 160 entries are many-to-one: 80 entries per expert = 60 distinct radiographs, because of within-expert duplicate entries) |
> | Every I;16 radiograph is in both expert folders | yes (60 of 60) |
> | Distinct I;16 radiographs **in the primary set** | **59** |
> | I;16 radiograph NOT in the primary set | 1 (`…f364129c`: Expert-I G0 `NormalG0 (509)`, Expert-II G1 `DoubtfulG1 (484)`; one of the 10 between-expert label differences) |
> | Radiographs SA-1 removes from primary | **60** |
> | …of which PIL mode `I;16` | 59 |
> | …of which a 16-bit **RGB** PNG (`ModerateG3 (213).png`, both experts) | 1 |
> | Removed that are "cross-expert duplicates" | 60 of 60, but so are **all** 1566 primary radiographs (every primary item exists in both folders by construction), so this does not distinguish them |
> | Removed per grade (KL0/1/2/3/4) | 32 / 5 / 13 / 10 / 0 |
> | Primary per grade → SA-1 per grade | 469/469/219/203/206 → 437/464/206/193/206 |
>
> **Why 60 and not 59:** the builder flags a file as 16-bit when OpenCV reads it as
> `uint16`. This is true for the 160 I;16 entries **and** for `ModerateG3 (213).png`
> (a 16-bit-depth RGB file that PIL reports as `RGB`). So the 162 uint16 entries seen
> earlier = 160 PIL-`I;16` + 2 entries (E-I and E-II) of that one RGB radiograph.
> The earlier "162 files" figure was therefore not an error in counting; it counted the
> 16-bit RGB file as well.
>
> **Side effect to be aware of (not changed):** because `load_as_uint8` tests the
> *dtype*, the p1–p99 rescale (documented as I;16-only) was also applied to
> `ModerateG3 (213).png`, whereas the protocol says RGB images are converted by channel
> mean. This affects 1 of 1566 primary images. It is recorded here as a minor deviation;
> results were not re-run.
>
> **Do the documents contradict each other?** `external_protocol.md` §4 ("SA-1 excludes
> them") and `data_audit_external.md` §5 were consistent with the code. Only the two
> passages of this file (§2.4 and the §2.6 paragraph above) were wrong, and are now
> corrected. Minor wording note: the docstring at the top of `evaluate_external.py` says
> "minus the 80 I;16 images per expert"; the actual number removed from the primary
> set is 60 radiographs (code is frozen and was not edited).

**Grade 0 storage difference:** Grade 0 (Normal) has a higher proportion of
uint16 files than other grades (37/514 = 7.2% in Expert-I; 36/503 = 7.2%
in Expert-II). Grade 4 has no uint16 files at all. No claim is made about why
grade 0 and grade 4 differ in this respect; it may reflect the image acquisition
or export pipeline for different severity classes.

The `load_as_uint8()` function in the evaluator normalises all uint16 images to
uint8 via p1–p99 percentile clipping before entering the preprocessing pipeline.
This is documented in `docs/external_protocol.md` v6.

