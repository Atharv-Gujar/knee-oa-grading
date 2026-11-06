# External Dataset Evaluation Protocol

> **Written before any model run on the external dataset.**

## Dataset

Gornale & Patravali 2020 (CC BY 4.0, DOI 10.17632/t9ndx37v5h.1).
Two expert radiologists independently graded the same knee X-ray images KL 0–4.
See `docs/data_audit_external.md` for the full audit.

---

## Label strategy

**Primary (agreement subset, n=1639):** images where Expert-I and Expert-II
agree on the grade. This is the most conservative and reliable label set.

**Secondary — Expert-I only:** evaluate the model on Expert-I's labels for all images
Expert-I labelled. Report separately.

**Secondary — Expert-II only:** same as above for Expert-II.

> Reported separately; never merged or averaged. The agreement subset is the primary
> result cited in any report.

---

## Preprocessing

Same pipeline as the primary (OAI-derived) training data:
1. Convert to grayscale (if RGB, take mean of channels).
2. CLAHE: `clipLimit=2.0`, `tileGridSize=(8, 8)`.
3. Replicate single channel to 3 channels (for ImageNet-pretrained backbone).
4. Resize to 224×224.
5. ImageNet normalisation: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.

> **This preprocessing was chosen by visual inspection of images, not by measuring
> accuracy on this dataset.**

---

## Evaluation

1. Load the final primary-trained model checkpoint (DenseNet-121 ensemble).
2. Apply the temperature T fitted on the primary val set (not re-fitted here).
3. Evaluate on the agreement subset (primary result).
4. Evaluate on Expert-I and Expert-II separately (secondary).
5. Report: accuracy, macro-F1, QWK, MAE, ±1 accuracy, per-class recall, ECE.
6. No bootstrap CIs for external evaluation (patient IDs not available).

---

## What is NOT allowed

- No hyperparameter tuning on this dataset.
- No preprocessing changes after looking at model accuracy.
- No re-running to improve a number.
- No test-set comparisons before freezing the primary test results.