# Grad-CAM Notes

> [!IMPORTANT]
> **Heatmaps are supportive visualisations only. They do NOT constitute proof of
> diagnostic validity, clinical correctness, or model trustworthiness.**
> This disclaimer must accompany every display of Grad-CAM output from this project.

---

## 1. Purpose

Gradient-weighted Class Activation Maps (Grad-CAM) are generated to help
understand *which regions* of a knee X-ray most influenced the model's
prediction.  They are an interpretability aid for researchers, not a clinical
decision support tool.

---

## 2. Method

**Algorithm:** Grad-CAM (Selvaraju et al., ICCV 2017).  Implemented via the
`pytorch-grad-cam` library.

**Models:** The three frozen DenseNet-121 checkpoints trained during Phase 3
(seeds 42, 43, 44).  No model weights were modified.

**Target layer:** `features.denseblock4.denselayer16.conv2` — the final
convolutional layer of DenseNet-121 before the global average pooling.  This
layer is chosen because it carries the highest-level spatial features before
spatial information is collapsed.

**Target class:** The highest-scoring predicted class (argmax of logits), not
the true label.  This shows what the model is responding to, not what it
*should* respond to.

**Sampling (fixed seed=0):**
- Stratified by KL grade 0-4: up to 3 correctly classified + 3 incorrectly
  classified images per grade (majority vote across 3 seeds).
- Plus up to 6 extra KL0-vs-KL1 mistakes (true KL0 predicted as KL1, or vice
  versa), because this boundary has the lowest recall across all architectures.

**Sanity check:** Grad-CAM is also run on a randomly initialised DenseNet-121
(no pretrained weights, no fine-tuning) on 6 test images.  The resulting
heatmaps should show diffuse or arbitrary activation — if they resemble trained
heatmaps, it would indicate that Grad-CAM is not detecting meaningful learned
features.

---

## 3. Border and marker artefact check

For every heatmap two quality metrics are reported:

| Metric | Definition |
|---|---|
| Border mass fraction | Fraction of total CAM activation mass in the outer 10% border of the 224x224 image |
| Bright-pixel mass fraction | Fraction of CAM mass on pixels with intensity > 240/255 (potential metallic markers or burned-in text) |

A heatmap is classified as **border-dominated** if the border mass fraction
exceeds 0.50 (more than half the activation is in the border region).

Aggregate statistics (mean ± std across all scored heatmaps) and the count
of border-dominated heatmaps are reported in `outputs/figures/gradcam/summary_stats.json`
and reproduced in `docs/external_results.md` §7 (once written) and in this file
below once the run completes.

> [!NOTE]
> OAI images are already centre-cropped to 224x224 by the dataset provider.
> There is therefore relatively little black border in the training images.
> A moderate border mass fraction is expected and does not by itself indicate
> a problem.

---

## 4. What to look for

Heatmaps that *localise to the medial or lateral joint space*, the
*subchondral bone*, or the *osteophyte regions* are consistent with the KL
grading criteria (narrowing, osteophytes, sclerosis).  Heatmaps that activate
primarily on the image border, surrounding soft tissue, or on bright annotation
markers are more likely to reflect dataset artefacts than genuine anatomical
features.

No claim is made that localisation implies clinical validity.  The heatmaps
are reported as-is for transparency.

---

## 5. Limitations

- Grad-CAM highlights are sensitive to the choice of target layer.  The final
  dense layer is a standard choice for DenseNet, but activations at this layer
  are coarse (7x7 spatial resolution before interpolation to 224x224).
- Grad-CAM does not distinguish *correlation* from *causation*.  A highlighted
  region might be correlated with the grade label in the training set without
  reflecting true pathological structure.
- Results are from one dataset (OAI-derived test split).  Generalisation of
  the highlighted regions to other datasets is not established.
- KL grading itself has known inter-rater variability (especially KL 0/1),
  which limits how meaningful a "correct" or "incorrect" label is for the
  borderline cases.

---

## 6. Run statistics (populated after `scripts/make_gradcam.py` completes)

> [!NOTE]
> The numbers below will be filled in after the Grad-CAM run.

| Metric | Value |
|---|---|
| Total heatmaps scored | 108 |
| Border mass fraction (mean ± std) | 0.1906 ± 0.0908 |
| Bright-pixel mass fraction (mean ± std) | 0.0105 ± 0.0512 |
| Border-dominated heatmaps (> 50% mass in border) | 1 / 108 |

---

## 7. References

- Selvaraju R.R. et al. "Grad-CAM: Visual Explanations from Deep Networks via
  Gradient-based Localization." ICCV 2017.
- `pytorch-grad-cam` library: https://github.com/jacobgil/pytorch-grad-cam