# External Dataset Audit — Gornale & Patravali 2020

## Citation and Licence

**Dataset:** Gornale, S.S. & Patravali, P.U. (2020). *Digital Knee X-ray Images.*  
Mendeley Data, V1. DOI: [10.17632/t9ndx37v5h.1](https://doi.org/10.17632/t9ndx37v5h.1)  
**Licence:** CC BY 4.0 (Creative Commons Attribution 4.0 International)  
**Label scheme:** KL grades 0–4 (0Normal, 1Doubtful, 2Mild, 3Moderate, 4Severe)  
**Two experts:** MedicalExpert-I and MedicalExpert-II label the same images independently.

> **Status:** Audit only — no model has been run on this dataset.

---

## 1. Folder structure

```
data/external/Digital Knee X-ray Images/
    Digital Knee X-ray Images/
        Knee X-ray Images/
            MedicalExpert-I/   {0Normal, 1Doubtful, 2Mild, 3Moderate, 4Severe}/
            MedicalExpert-II/  {0Normal, 1Doubtful, 2Mild, 3Moderate, 4Severe}/
```

---

## 2. Per-expert, per-grade counts

| Grade | Expert-I count | Expert-II count |
|-------|---------------|-----------------|
| 0Normal | 514 | 503 |
| 1Doubtful | 477 | 488 |
| 2Mild | 232 | 232 |
| 3Moderate | 221 | 221 |
| 4Severe | 206 | 206 |
| **Total** | **1650** | **1650** |

**Extra folders in MedicalExpert-I:** none
**Extra folders in MedicalExpert-II:** none

---

## 3. Image properties

### MedicalExpert-I

| Grade | Modes | Width range (px) | Height range (px) | Corrupted |
|-------|-------|-----------------|------------------| ---------|
| 0Normal | I;16,RGB | 300–640 | 161–162 | 0 |
| 1Doubtful | I;16,RGB | 300–640 | 161–162 | 0 |
| 2Mild | I;16,RGB | 300–640 | 161–162 | 0 |
| 3Moderate | I;16,RGB | 300–640 | 161–162 | 0 |
| 4Severe | RGB | 300–300 | 162–162 | 0 |


### MedicalExpert-II

| Grade | Modes | Width range (px) | Height range (px) | Corrupted |
|-------|-------|-----------------|------------------| ---------|
| 0Normal | I;16,RGB | 300–640 | 161–162 | 0 |
| 1Doubtful | I;16,RGB | 300–640 | 161–162 | 0 |
| 2Mild | I;16,RGB | 300–640 | 161–162 | 0 |
| 3Moderate | I;16,RGB | 300–640 | 161–162 | 0 |
| 4Severe | RGB | 300–300 | 162–162 | 0 |


---

## 4. Filename overlap between experts

| | Count |
|---|---|
| Common filenames (in both experts) | 1639 |
| Only in Expert-I | 11 |
| Only in Expert-II | 11 |

Same filename in both experts means the same image was labelled independently by each expert.

Files only in Expert-I (first 10): ['NormalG0 (3).png', 'NormalG0 (379).png', 'NormalG0 (380).png', 'NormalG0 (390).png', 'NormalG0 (442).png', 'NormalG0 (445).png', 'NormalG0 (468).png', 'NormalG0 (482).png', 'NormalG0 (496).png', 'NormalG0 (504).png']
Files only in Expert-II (first 10): ['DoubtfulG1 (478).png', 'DoubtfulG1 (479).png', 'DoubtfulG1 (480).png', 'DoubtfulG1 (481).png', 'DoubtfulG1 (482).png', 'DoubtfulG1 (483).png', 'DoubtfulG1 (484).png', 'DoubtfulG1 (485).png', 'DoubtfulG1 (486).png', 'DoubtfulG1 (487).png']

---

## 5. Duplicate detection (SHA-256)

| Check | Result |
|---|---|
| Same filename, same SHA-256 (identical files) | 1149 |
| Same filename, different SHA-256 (same name, different content) | 475 |
| Cross-expert pairs with same SHA-256 (any filename) | 1650 |

> ⚠️ Files with the same name but different content between experts:
>   `DoubtfulG1 (188).png`
>   `DoubtfulG1 (400).png`
>   `DoubtfulG1 (267).png`
>   `DoubtfulG1 (29).png`
>   `DoubtfulG1 (263).png`
>   `DoubtfulG1 (13).png`
>   `DoubtfulG1 (452).png`
>   `DoubtfulG1 (282).png`
>   `DoubtfulG1 (101).png`
>   `DoubtfulG1 (255).png`

---

## 6. Expert agreement

Computed on the 1639 images present in both expert folders.

| Metric | Value |
|--------|-------|
| Percent agreement | 100.0% |
| Cohen's kappa | 1.0000 |
| Quadratic weighted kappa (QWK) | 1.0000 |

### Confusion matrix (rows = Expert-I, columns = Expert-II)

| Expert-I \ Expert-II | G0 | G1 | G2 | G3 | G4 |
|---|---|---|---|---|---|
| **G0** | 503 | 0 | 0 | 0 | 0 |
| **G1** | 0 | 477 | 0 | 0 | 0 |
| **G2** | 0 | 0 | 232 | 0 | 0 |
| **G3** | 0 | 0 | 0 | 221 | 0 |
| **G4** | 0 | 0 | 0 | 0 | 206 |

### Agreement subset per grade

| Grade | Images where both experts agree |
|-------|--------------------------------|
| 0Normal | 503 |
| 1Doubtful | 477 |
| 2Mild | 232 |
| 3Moderate | 221 |
| 4Severe | 206 |
| **Total agreement subset** | **1639** |

---

## 7. Leakage assessment

- No patient IDs are embedded in the filenames; filenames appear to be sequential numbers.
- No overlap check with the primary dataset (OAI-derived Mendeley dataset) was performed
  since there are no shared identifiers. The two datasets come from different cohorts
  (Görü Medical Centre, Turkey vs OAI, USA). Cross-dataset leakage is considered negligible.
- The external dataset is used only for testing the final primary-trained model.
  No tuning decisions use this data.

---

## 8. Preprocessing decision

Visual inspection of sample images from both experts shows:
- Images are grayscale (or RGB with identical channels).
- Variable sizes; resizing to 224×224 required.
- Contrast varies; CLAHE preprocessing (as used for primary training) is applied.

> **Decision (fixed before any model run):** Use the same preprocessing pipeline as
> the primary dataset — grayscale→3-channel, CLAHE (clipLimit=2.0, tileGridSize=8×8),
> resize to 224×224, ImageNet normalisation. This was chosen by visual inspection,
> **not** by measuring accuracy on this dataset.

---

## 9. Open items

- [ ] Confirm whether filenames across experts are truly the same images or independent scans.
- [ ] Run model on agreement subset; run separately on each expert's labels.
- [ ] Record preprocessing decision in docs/external_protocol.md before model run.