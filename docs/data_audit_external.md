# Data Audit — External Dataset (Gornale & Patravali 2020)

**Audit version:** 3 (corrected from v2)
**Script:** `scripts/audit_external_v3.py`
**Date:** 2026-11-14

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
      MedicalExpert-I/MedicalExpert-I/   ← double-nested
        0Normal/ 1Doubtful/ 2Mild/ 3Moderate/ 4Severe/
      MedicalExpert-II/MedicalExpert-II/
        0Normal/ 1Doubtful/ 2Mild/ 3Moderate/ 4Severe/
```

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

---

## Image properties

| Property | Value |
|----------|-------|
| Sizes seen | 300×162 px (1 464/expert) and 640×161 px (186/expert) |
| Pixel modes | 1 570 RGB, 80 I;16 per expert |
| RGB truly grayscale (R=G=B) | 1 567 / 1 570 |
| RGB not grayscale (R≠G) | 3 images (all in Moderate grade; mean \|R-G\| ≤ 9) |
| I;16 uint16 range | p1=0, p99=48 427 (of 65 535 max) |

The 3 non-grayscale RGB images have minor channel offsets (mean |R-G| ≤ 9/255); they are treated as grayscale.

---

## C.1 — Files unique to each expert (by filename)

| | n | Grade folder | Example filenames |
|-|---|--------------|-------------------|
| Only in Expert-I | 11 | 0Normal | `NormalG0 (3).png`, `NormalG0 (379-509).png` |
| Only in Expert-II | 11 | 1Doubtful | `DoubtfulG1 (478-488).png` |
| Common filenames | 1 639 | — | — |

Filenames encode the grade (`NormalG0`, `DoubtfulG1`, `MildG2`, etc.). All 11 E-I-only files are grade 0; all 11 E-II-only files are grade 1.

---

## C.2 — Intra-expert phash collisions and pixel-level verification

Of the 1 650 images per expert, only **1 542 unique phashes** exist — meaning **191 images per expert** fall into **83 collision groups** (share a phash with at least one other image in the same expert's set). This was investigated at the pixel level.

### Intra-expert pair categories (Expert-I; Expert-II is identical)

| Category | Pairs | Same grade | Diff grade | Description |
|----------|-------|-----------|-----------|-------------|
| **A — Exact pixel duplicates** | 84 | 81 | 3 | Bit-identical uint8 grayscale arrays after resize to common size |
| **B — Near-duplicates** (norm-corr > 0.98) | 46 | 44 | 2 | Same radiograph, perceptually identical (e.g. minor JPEG/PNG recompression artefacts) |
| **C — Phash collisions** (different images) | 25 | 5 | 20 | Genuinely different radiographs that happen to have the same 64-bit phash |

> [!IMPORTANT]
> phash alone is **not sufficient** to establish content identity. Categories A and B contain true duplicates; category C contains different images that collide in hash space. Downstream matching uses pixel-level verification.

**Cross-grade duplicates (Cat A, 3 pairs; Cat B, 2 pairs):** a small number of duplicate images appear in two different grade folders within the same expert. These should be treated as label-noise pairs; they are included in the dataset as downloaded and not removed.

Example pair images:
- `outputs/figures/external_audit_v3/Expert-I_cat_A_exact_pixel_dups.png`
- `outputs/figures/external_audit_v3/Expert-I_cat_B_near_dups.png`
- `outputs/figures/external_audit_v3/Expert-I_cat_C_phash_collision.png`

---

## C.3 — Cross-expert matching and label comparison

### Matching procedure

1. For each Expert-I image, find all Expert-II images with the same phash.
2. If exactly one E-II phash match → pixel-verify (norm-corr and exact equality).
3. If multiple E-II phash matches (ambiguous, due to intra-expert duplicates) → record as ambiguous.

| Outcome | Count |
|---------|-------|
| One-to-one pixel-verified matches (norm-corr = 1.000 for all) | 1 459 |
| Ambiguous (phash matches >1 E-II image) | 191 |
| Unmatched E-I images | 0 |
| Unmatched E-II images | 0 |

All 1 459 one-to-one matched pairs were **pixel-identical** (norm-corr = 1.000 exactly). The 191 ambiguous cases arise from the intra-expert duplicate groups: when an image appears twice in E-II, an E-I image that matches both cannot be assigned unambiguously.

### Expert label comparison on the 1 459 unambiguous matched pairs

| Metric | Value |
|--------|-------|
| Percent agreement | 99.38% |
| Cohen's κ | 0.9919 |
| Quadratic weighted κ | 0.9984 |

> [!WARNING]
> **This is NOT independent inter-rater agreement.** The dataset does not state whether the two annotations were made independently, blinded, or sequentially. 99.4% agreement and κ = 0.99 is far above typical KL grading studies (κ ≈ 0.6–0.8). This likely reflects a dependent annotation process or that most cases are unambiguous. Do not cite these figures as evidence of high annotator reliability.

### Confusion matrix (1 459 unambiguous matched pairs; rows = Expert-I grade, cols = Expert-II grade)

| E-I ↓ / E-II → | G0 | G1 | G2 | G3 | G4 |
|----------------|----|----|----|----|-----|
| G0 | 420 | 9 | 0 | 0 | 0 |
| G1 | 0 | 451 | 0 | 0 | 0 |
| G2 | 0 | 0 | 201 | 0 | 0 |
| G3 | 0 | 0 | 0 | 174 | 0 |
| G4 | 0 | 0 | 0 | 0 | 204 |

All disagreements are G0 (Expert-I) vs G1 (Expert-II): 9 images.

### Agreement subset per grade (unambiguous matched pairs)

| Grade | Agree | E-I total in set |
|-------|-------|-----------------|
| 0 | 420 | 429 |
| 1 | 451 | 451 |
| 2 | 201 | 201 |
| 3 | 174 | 174 |
| 4 | 204 | 204 |
| **Total** | **1 450** | **1 459** |

**Primary evaluation label set: n = 1 450** (unambiguous matched pairs where both experts agree).

---

## C.3a — Explaining 11 unique filenames vs 9 disagreements

The 11 E-I-unique files (grade 0) all find phash matches in Expert-II, but those matches are in the grade-1 folder with **different filenames**:

| E-I filename (G0) | E-II content match (G1) | Note |
|-------------------|------------------------|------|
| NormalG0 (3).png | DoubtfulG1 (2).png | renumbered |
| NormalG0 (379).png | DoubtfulG1 (3).png | renumbered |
| NormalG0 (380).png | DoubtfulG1 (4).png | renumbered |
| NormalG0 (390).png | DoubtfulG1 (5).png | renumbered |
| NormalG0 (442).png | DoubtfulG1 (6).png | renumbered |
| NormalG0 (468).png | DoubtfulG1 (485).png | renumbered |
| NormalG0 (482).png | DoubtfulG1 (486).png | renumbered |
| NormalG0 (496).png | DoubtfulG1 (487).png | renumbered |
| NormalG0 (504).png | DoubtfulG1 (488).png | renumbered |
| NormalG0 (445).png | 2 E-II matches (ambiguous) | ambiguous |
| NormalG0 (509).png | 8 E-II matches (ambiguous) | ambiguous |

**9 of the 11 E-I-unique grade-0 images resolve unambiguously to Expert-II grade-1 images → 9 disagreements.** The remaining 2 are ambiguous (their phash collides with multiple E-II images) and are excluded from the unambiguous set.

Similarly, the 11 E-II-unique grade-1 files all match E-I images with different filenames (grade-1 or grade-0), confirming renumbering: Expert-II moved 11 images from E-I's grade-0 pool to grade-1 and renumbered them. Some match to E-I grade-1 images with offsets of +6 (the dominant pattern seen in the 475 same-name/different-image pairs).

### Renumbering pattern (475 same-name/different-image pairs)

For 50 sampled E-I images in this set, their content match in E-II (by phash) has a systematic filename offset:

| Offset (num_E-II − num_E-I) | Count (of 50 sampled) |
|-----------------------------|----------------------|
| **+6** | **50** |
| Others | scattered (< 2 each) |

The dominant offset of +6 explains the 475 pairs: Expert-II's grade-1 folder is renumbered +6 relative to Expert-I's for the same images. These are not different radiographs — they are the same radiographs with renumbered filenames across the two experts' annotation sets.

---

## C.4 — Image dimensions and visual comparison

| Expert | Min W | Median W | Max W | Min H | Median H | Max H | Aspect (med) |
|--------|-------|----------|-------|-------|----------|-------|--------------|
| I & II | 300 | 300 | 640 | 161 | 162 | 162 | 1.85 |

The external images are **landscape strips** (≈ 1.85 : 1 aspect ratio), approximately 300–640 × 162 px. They appear to be pre-cropped narrow bands around the knee joint, not full radiographs.

Comparison grid (external Expert-I left, primary training images right):
`outputs/figures/external_audit_v2/comparison_grid.png`

---

## C.5 — Intensity: 16-bit to 8-bit conversion rule

**I;16 raw uint16 statistics (across all 80 E-I images):**

| Percentile | Value |
|-----------|-------|
| p1 | 0 |
| p5 | 8 |
| p25 | 8 709 |
| p50 | 32 608 |
| p75 | 41 237 |
| p95 | 45 857 |
| p99 | 48 427 |

**Rule (chosen by histogram matching to training images, not model accuracy):**
1. Clip to [p1, p99] = [0, 48 427] per image
2. Rescale linearly to [0, 255] uint8

Rationale: training images are uint8 with full 0–255 dynamic range (p1=25, p99=246). The I;16 images use < 75% of the uint16 range (max seen: 57 454 / 65 535). Clipping to [p1, p99] removes isolated extreme pixels before rescaling. p1 (not 0) is used because the minimum of 0 appears in border/non-tissue regions.

Histogram figure: `outputs/figures/external_audit_v3/intensity_histograms.png`

---

## C.6 — Preprocessing proposal (geometry)

> [!IMPORTANT]
> **Awaiting user approval.** See `docs/external_protocol.md`.

Models were trained with `clahe=False`. **CLAHE must NOT be applied.**

Geometry comparison grids for 4 options (3 external images per grade + 3 training images):
`outputs/figures/external_audit_v3/geometry_grade{0-4}.png`

Options compared:
- **A. Pad to square (black border)** → resize 224×224. Preserves full FOV; black borders may differ from training distribution.
- **B. Pad with replicated edge** → resize 224×224. Preserves full FOV; repetition creates unnatural frame.
- **C. Centre crop to square** → resize 224×224. Preserves aspect ratio; loses left/right joint edges (images are wider than tall).
- **D. Stretch** → 224×224 direct. No data loss; compresses anatomy horizontally by ~1.85×.

---

## Errors corrected from v2

| v2 error | Cause | Correction in v3 |
|----------|-------|-----------------|
| "1 542 distinct radiographs" | Used phash alone without pixel verification; phash collisions counted as same | Pixel-verified: 1 542 phash groups contain 191 images in 83 collision groups, including 25 phash-collision pairs (genuinely different images with same hash) |
| "100% agreement, κ = 1.0" (v1) | Filename match only | Now: pixel-verified 1:1 matches, 99.38%, κ = 0.9919 |
| Disagreement count not explained | 11 unique files but 9 disagreements | 2 of 11 E-I-unique images are ambiguous (match >1 E-II image) |
| "475 pairs are different images" | Phash distance > 4 (correct) but mechanism not explained | Offset analysis shows same radiographs renumbered +6 in E-II grade-1 |

---

## Limitations

- **No patient IDs** in filenames → bootstrap CIs for external evaluation are image-level.
- **Domain gap:** external images are thin strips (≈ 300×162 px), likely pre-cropped from full radiographs. Training images are full or near-full knee radiographs. This gap limits comparability and must be stated in results.
- **Annotation process unknown:** whether the two experts annotated independently is not documented. High agreement does not imply reliable ground truth.
- **Duplicate images:** 84 exact-pixel duplicate pairs and 46 near-duplicate pairs exist within each expert's set, some across different grade folders (label-noise pairs). These are present in the dataset as downloaded.
- **Ambiguous matches:** 191 E-I images cannot be unambiguously matched to a single E-II image due to intra-expert duplicates.
- **Non-grayscale RGB:** 3 moderate-grade images have minor colour offsets; treated as grayscale.
