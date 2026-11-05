# Data Audit: Knee Osteoarthritis Severity Grading Dataset

**Audit date:** 2026-10-29
**Audited by:** EDA script (`src/eda.py`)

## 1. Dataset source

| Field | Value |
|-------|-------|
| Name | Knee Osteoarthritis Severity Grading Dataset |
| Origin | OAI (Osteoarthritis Initiative), cropped and pre-split |
| Available at | Kaggle, Mendeley Data |
| License | CC BY 4.0 (Mendeley) / Kaggle dataset terms |
| Label scheme | Kellgren-Lawrence (KL) grades 0-4, encoded as folder names |
| De-identified | Yes (no patient names; numeric IDs only) |

## 2. Split structure

Images are organised into `data/raw/{train,val,test}/{0,1,2,3,4}/`.

| Split | KL 0 | KL 1 | KL 2 | KL 3 | KL 4 | Total |
|-------|------|------|------|------|------|-------|
| Train | 2,286 | 1,046 | 1,516 | 757 | 173 | **5,778** |
| Val | 328 | 153 | 212 | 106 | 27 | **826** |
| Test | 639 | 296 | 447 | 223 | 51 | **1,656** |
| **All** | **3,253** | **1,495** | **2,175** | **1,086** | **251** | **8,260** |

**Split ratio:** approximately 70% train / 10% val / 20% test.

## 3. Class imbalance

The dataset is **significantly imbalanced**:

- KL 0 (normal) is the **largest class** at 39.5% of all images.
- KL 4 (severe) is the **smallest class** at only 3.0% of all images.
- KL 1 (doubtful/early OA) has only 18.1% of images.
- The ratio of the largest to smallest class (KL 0 : KL 4) is about **13:1**.

**Impact on training:** A naive model could get decent overall accuracy just by predicting "KL 0" most of the time. We **must** use class-weighted loss or a weighted sampler, and we must track **per-class recall** and **macro-F1** — not just accuracy.

## 4. Image properties

| Property | Value |
|----------|-------|
| Format | PNG |
| Size | All images are exactly **224 x 224 pixels** (already resized) |
| Colour mode | **Grayscale (L)** — all sampled images are single-channel |
| Corrupted files | **0** out of 8,260 scanned |

Since images are already 224x224, no resizing is needed for models with that input size. For larger models (e.g., ViT at 384x384), we would need to upsample, which may not help quality.

## 5. Duplicate detection

| Check | Result |
|-------|--------|
| Exact duplicates (MD5 hash) | **0 groups found** |
| Within-split duplicates | **0** |
| Cross-split duplicates | **0** |

**Conclusion:** No identical images appear within or across splits. The dataset is clean of exact duplicates.

## 6. Patient-level leakage assessment

### Filename analysis

Filenames follow the pattern `{number}{L or R}.png`, for example:
- `9000099L.png` — likely patient 9000099, left knee
- `9000099R.png` — likely patient 9000099, right knee

The numeric prefix **appears to be a patient ID** from the OAI cohort, and `L`/`R` likely indicates left or right knee. However, **this is inferred from the filename pattern — it is not documented by the dataset authors.**

### Cross-split check using inferred IDs

We extracted the numeric prefix from every filename and checked for overlaps:

| Check | Result |
|-------|--------|
| Unique inferred patient IDs in train | 2,889 |
| Unique inferred patient IDs in val | 413 |
| Unique inferred patient IDs in test | 828 |
| Train-Val overlap | **0 IDs** |
| Train-Test overlap | **0 IDs** |
| Val-Test overlap | **0 IDs** |

**Conclusion:** Using inferred patient IDs (numeric filename prefix), **no overlap was found between any two splits**. This suggests patient-level splitting was done correctly, but we cannot fully verify this without the original OAI metadata.

### Caveat

The dataset does not include a metadata file or documentation that confirms these numeric prefixes are OAI participant IDs. The zero cross-split overlap is encouraging but not a guarantee against leakage. This limitation should be noted in the final report.

## 7. Visual inspection

Sample image grids for each KL grade are saved in `outputs/figures/sample_grid_grade_{0-4}.png`.

**Visual observations:**
- All images show cropped anteroposterior (AP) knee X-rays centred on the joint.
- KL 0 images show clear joint spaces with smooth bone surfaces.
- KL 1 images are very similar to KL 0 — subtle differences that are hard even for experts to distinguish.
- KL 2-3 images show increasing joint space narrowing and osteophyte formation.
- KL 4 images show severe narrowing, large osteophytes, and bone deformity.
- Some images contain minor artifacts (e.g., small bright dots from **metal markers** in image `9065272L.png`). **These markers must be monitored during Grad-CAM analysis (Phase 6)** to ensure the model attends to joint features, not artifacts.
- Image quality varies (some are brighter/darker, some have more contrast).

## 8. Summary of findings and risks

| Finding | Severity | Action needed |
|---------|----------|---------------|
| Heavy class imbalance (13:1 ratio) | **High** | Use weighted loss, track per-class recall |
| KL 0 vs KL 1 visual similarity | **High** | Expect low KL 1 recall; report early-OA metrics separately |
| All images pre-resized to 224x224 | Low | No extra resizing needed; limits benefit of larger input sizes |
| All grayscale | Low | Convert to 3-channel for pretrained models |
| No corrupted files | None | No action |
| No duplicates | None | No action |
| No overlap using inferred patient IDs | Low | Cannot fully verify without OAI metadata; document in report |
| Minor imaging artifacts (metal markers) | Low | Monitor Grad-CAM heatmaps in Phase 6 to check model attention |

## 9. Data plan for next phases

1. **Preprocessing:** Convert grayscale to 3-channel (repeat channel), apply ImageNet normalization. Keep image size at 224x224 (already at that size).
2. **CLAHE as ablation:** CLAHE contrast enhancement will be configurable (on/off). In Phase 3, we compare baselines with and without CLAHE to measure its effect.
3. **Augmentation (train only):** Rotation (+-10 degrees), small scale/translate, brightness/contrast jitter, horizontal flip. No vertical flip.
4. **Loss strategy:** Start with class-weighted cross-entropy; try focal loss and ordinal losses.
5. **Evaluation:** Always report macro-F1 and per-class recall alongside accuracy. Track KL 0 vs 1 and KL 0/1 vs 2+ separately.
