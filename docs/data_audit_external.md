# Data Audit — External Dataset (Gornale & Patravali 2020)

**Audit version:** 2 (corrected; v1 used filename agreement — wrong)
**Script:** `scripts/audit_external_v2.py`
**Date:** 2026-11-13

---

## Citation and Licence

> Gornale, S. S., & Patravali, P. U. (2020).
> *Digital Knee X-ray Images* [Data set].
> Mendeley Data. https://doi.org/10.17632/t9ndx37v5h.1
>
> **Licence:** CC BY 4.0 — free to use with attribution.

---

## Dataset structure

```
data/external/Digital Knee X-ray Images/
  Digital Knee X-ray Images/
    Knee X-ray Images/
      MedicalExpert-I/
        MedicalExpert-I/        ← double-nested
          0Normal/
          1Doubtful/
          2Mild/
          3Moderate/
          4Severe/
      MedicalExpert-II/
        MedicalExpert-II/       ← double-nested
          0Normal/
          1Doubtful/
          2Mild/
          3Moderate/
          4Severe/
```

The double-nesting is a property of the downloaded archive — the script auto-detects it.

---

## Per-grade counts

| Grade | Expert-I | Expert-II |
|-------|----------|-----------|
| 0 Normal | 514 | 503 |
| 1 Doubtful | 477 | 488 |
| 2 Mild | 232 | 232 |
| 3 Moderate | 221 | 221 |
| 4 Severe | 206 | 206 |
| **Total** | **1 650** | **1 650** |

The counts differ in grades 0 and 1, which means the two experts do not label the same set of images for those grades.

---

## C.1 — Files unique to each expert (by filename)

| | n | Grade | Example filenames |
|-|---|-------|-------------------|
| Only in Expert-I | 11 | Grade 0 (all) | `NormalG0 (3).png`, `NormalG0 (379).png`, … |
| Only in Expert-II | 11 | Grade 1 (all) | `DoubtfulG1 (478).png`, … `DoubtfulG1 (488).png` |
| Common filenames | 1 639 | — | — |

**Filename pattern:** Filenames encode the grade (`NormalG0`, `DoubtfulG1`, `MildG2`, etc.). All 11 E-I-only files are labelled grade 0 by the filename; all 11 E-II-only files are labelled grade 1. The 11 images unique to E-I are absent from E-II, and 11 new grade-1 images appear only in E-II. This is consistent with 11 images reclassified from grade 0 → grade 1 between the two experts' annotations, numbered 478–488 in the grade-1 sequence (and E-I continued using the grade-0 slot numbers 3, 379–509).

---

## C.2 — Content matching via perceptual hash (phash)

Of the 1 639 common filenames:
- **1 164** have the same SHA-256 → identical files.
- **475** have the same filename but different SHA-256.

### Investigation of the 475 same-name/different-hash pairs

| Mode combination (E-I vs E-II) | Count |
|-------------------------------|-------|
| I;16 vs RGB | 6 |
| RGB vs I;16 | 6 |
| RGB vs RGB | 463 |

- **Pixel equality after grayscale conversion:** 0 / 475 — the 475 pairs are **not** pixel-equal even after converting both to uint8 grayscale.
- **Perceptual hash distance ≤ 4** (threshold for "same radiograph, different encoding"): **0 / 475**.
- Phash distance: min=6, median=30, max=44 — these are **different images**, not the same radiograph in a different mode.

**Conclusion:** The 475 same-name/different-hash pairs are distinct radiographs. They are not the same radiograph saved in different pixel modes.

### Phash-based content inventory

| | Count |
|-|-------|
| Expert-I unique phashes | 1 542 |
| Expert-II unique phashes | 1 542 |
| Shared phashes (E-I ∩ E-II) | 1 542 |
| Total distinct phashes (E-I ∪ E-II) | 1 542 |
| Total images across both experts | 3 300 |

Every image in Expert-I has an exact phash match in Expert-II and vice versa, and there are 1 542 shared content groups. The dataset therefore contains **1 542 distinct radiographs**, each labelled by both experts.

---

## C.3 — Expert agreement (content-matched pairs, n=1 542)

| Metric | Value |
|--------|-------|
| Percent agreement | 99.42 % |
| Cohen's κ | 0.9924 |
| Quadratic weighted κ | 0.9985 |

### Confusion matrix (rows = Expert-I grade, cols = Expert-II grade)

| E-I ↓ / E-II → | G0 | G1 | G2 | G3 | G4 |
|----------------|----|----|----|----|-----|
| G0 | 457 | 9 | 0 | 0 | 0 |
| G1 | 0 | 463 | 0 | 0 | 0 |
| G2 | 0 | 0 | 214 | 0 | 0 |
| G3 | 0 | 0 | 0 | 194 | 0 |
| G4 | 0 | 0 | 0 | 0 | 205 |

All disagreements are between E-I-grade-0 and E-II-grade-1 (9 images). No other cross-grade disagreements exist.

### Agreement subset per grade

| Grade | Agree | E-I total in matched set | E-II total in matched set |
|-------|-------|--------------------------|--------------------------|
| 0 | 457 | 466 | 466* |
| 1 | 463 | 463 | — |
| 2 | 214 | 214 | 214 |
| 3 | 194 | 194 | 194 |
| 4 | 205 | 205 | 205 |
| **Total agree** | **1 533** | 1 542 | 1 542 |

\* 9 images that E-I labels grade 0 are labelled grade 1 by E-II.

**Primary agreement subset (n=1 533):** images where both experts assign the same grade.

---

## C.4 — Image dimensions

| | Min | Median | Max |
|-|-----|--------|-----|
| Width (px) | 300 | 300 | 640 |
| Height (px) | 161 | 162 | 162 |
| Aspect ratio (w/h) | 1.85 | 1.85 | 3.98 |

The external images are **landscape strips** (≈ 300 × 162 px), very different from the primary training images (≈ 2 000 × 2 000 px cropped to 224 × 224). They appear to be pre-cropped narrow bands around the knee joint, not full radiographs.

A visual comparison grid is saved at:
`outputs/figures/external_audit_v2/comparison_grid.png`
(Left of separator: external Expert-I images; Right: primary training images at the same display height.)

---

## C.5 — Preprocessing proposal

**Models were trained with `clahe=False`. CLAHE must NOT be applied to external images.**

The external images are wide/short rectangles (≈ 1.85 : 1 aspect ratio). A plain resize to 224 × 224 would compress the width by roughly half and stretch the height, distorting the anatomy.

**Proposed method:** Pad to square (add black border symmetrically on the top and bottom), then resize to 224 × 224 with LANCZOS interpolation. Apply the same ImageNet mean/std normalisation as training.

Rationale:
- Padding preserves the full field of view without cropping.
- Black borders are neutral (match X-ray background).
- Chosen by visual inspection of the comparison grid — NOT by model accuracy.
- No hyperparameter tuning is permitted on this set.

Alternative considered: Crop the central square. Risk: may crop the joint space if images are landscape-oriented. Not recommended without further visual confirmation that the joint is vertically centred.

**This preprocessing method must be approved by the user before any model evaluation.**

---

## Errors in the previous audit (v1)

| Error | Cause | Correction |
|-------|-------|------------|
| "100% agreement, kappa 1.0" | Agreement computed on 1 639 filename-common set only, treating filenames as grade assignments | Now uses content-matching (phash); 9 genuine disagreements found |
| "1 650 same-content pairs" | Counted shared SHA-256 (which equals 1 164 same-file pairs, not all content pairs) | phash shows 1 542 content-matched pairs |
| "475 pairs are same radiograph in different modes" | Assumed without pixel-level check | Pixel equality: 0/475; phash distance > 4 for all 475 — they are distinct images |

---

## Limitations

- No patient IDs in filenames — bootstrap CIs for external evaluation must be image-level.
- The dataset images are thin strips, likely pre-cropped from full radiographs. The model was trained on full (or near-full) knee radiographs. This domain gap may reduce performance; it must be noted in results.
- KL grade labels come from two non-blinded experts. Ground truth uncertainty in the 9 disagreement cases (G0 vs G1) is unresolvable without additional annotation.
- No demographic or acquisition metadata is available.
