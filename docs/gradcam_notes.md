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

**Target layer:** Two target layers are generated. 
- **PRIMARY:** `features.norm5` (the full 1,024-channel final feature map after BN+ReLU that feeds directly into the global average pooling and classifier).
- **SENSITIVITY:** `features.denseblock4.denselayer16.conv2` (the last convolutional layer, which only contains the 32 growth channels of the final block).

*Note (2026-12-02):* The earlier protocol wording "last convolutional layer" was ambiguous. The decision to use `norm5` as primary (capturing all 1,024 features) and `conv2` as a sensitivity variant was made and frozen before the new galleries were viewed.

**Target class:** The highest-scoring predicted class (argmax of logits), not
the true label.  This shows what the model is responding to, not what it
*should* respond to.

**Sampling (fixed seed=0):**
- Stratified by KL grade 0-4: up to 3 correctly classified + 3 incorrectly
  classified images per grade (majority vote across 3 seeds).
- Plus up to 6 extra KL0-vs-KL1 mistakes (true KL0 predicted as KL1, or vice
  versa), because this boundary has the lowest recall across all architectures.

**Sanity check:** Grad-CAM is also run on a randomly initialised DenseNet-121
(no pretrained weights, no fine-tuning) on 6 test images. This confirms that the trained heatmaps depend on learned weights rather than structural artefacts of the architecture. **This is a basic sanity check and explicitly does NOT show that the models look at clinically relevant structures.**

---

## 3. Border and marker artefact check

For every heatmap two quality metrics are reported:

| Metric | Definition |
|---|---|
| Border mass fraction | Fraction of total CAM activation mass in the outer 10% border of the 224x224 image. The area fraction of this 10% border region is 0.36, so a uniform-heatmap baseline would have a border mass of ~0.36. The observed mean border mass of ~0.1906 is lower than this uniform baseline, indicating that the models tend to be centre-weighted rather than being uniformly distributed. Additionally, computing a fixed centre-blob baseline (averaging 108 heatmaps into a single fixed mean blob) yields a border mass of ~0.1937, which is remarkably close to the empirical average. |
| Bright-pixel mass fraction | Fraction of CAM mass on pixels with intensity > 240/255. This serves as a crude proxy for the model focusing on potential metallic markers or burned-in text. |

A heatmap is classified as **border-dominated** if more than 50% of the activation mass falls in the border region (border mass fraction > 0.50).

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