# Data Audit — External Dataset (Gornale & Patravali 2020)

**Audit version:** 4 (corrected from v3)
**Scripts:** `scripts/audit_external_v3.py`, `scripts/audit_external_v4.py`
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

## Per-grade counts (raw, before deduplication)

| Grade | Expert-I | % of 1 650 | Expert-II | % of 1 650 |
|-------|----------|-----------|-----------|-----------|
| 0 Normal | 514 | 31.2 | 503 | 30.5 |
| 1 Doubtful | 477 | 28.9 | 488 | 29.6 |
| 2 Mild | 232 | 14.1 | 232 | 14.1 |
| 3 Moderate | 221 | 13.4 | 221 | 13.4 |
| 4 Severe | **206** | **12.5** | **206** | **12.5** |
| **Total** | **1 650** | | **1 650** | |

Grade 4 is 206/1 650 = **12.5%** of the full dataset per expert.
In the agreement subset (n = **1 325** after complete-linkage group-based deduplication and conflict exclusion; see §F and `docs/external_protocol.md §2`), grade 4 = 203/1 325 = **15.3%**. The earlier figure of n = 1 450 (audit v3/v4) used pairwise matching; the corrected figure of **1 325** comes from complete-linkage clustering of all 3 300 original-resolution images at corr ≥ 0.98, which drops 33 conflicting groups (vs the 14 pairs excluded previously).

---

## Image properties

| Property | Value |
|----------|-------|
| Sizes seen | 300×162 px (1 464 per expert) and 640×161 px (186 per expert) |
| Pixel modes | 1 570 RGB, **80 I;16** (16-bit grayscale) per expert |
| RGB truly grayscale (R=G=B) | 1 567 / 1 570 |
| RGB not grayscale | **3 images** (all Moderate grade; see §4) |

---

## 1. Intra-expert label inconsistencies (cross-grade duplicate pairs)

Duplicate and near-duplicate pairs within a single expert's folder that appear in **different grade folders** are label inconsistencies. All such pairs are excluded from the evaluation set (see §6, Deduplication groups).

### Expert-I — 5 label-inconsistent pairs

| Cat | File A | Grade A | File B | Grade B | corr |
|-----|--------|---------|--------|---------|------|
| A (exact) | `NormalG0 (291).png` | 0 | `DoubtfulG1 (330).png` | 1 | 1.000 |
| A (exact) | `NormalG0 (433).png` | 0 | `DoubtfulG1 (339).png` | 1 | 1.000 |
| A (exact) | `NormalG0 (445).png` | 0 | `DoubtfulG1 (335).png` | 1 | 1.000 |
| B (near) | `DoubtfulG1 (442).png` | 1 | `MildG2 (220).png` | 2 | 0.9999 |
| B (near) | `MildG2 (112).png` | 2 | `ModerateG3 (130).png` | 3 | 1.000 |

Image grid: `outputs/figures/external_audit_v4/Expert-I_cross_grade_dups.png`

### Expert-II — 4 label-inconsistent pairs

| Cat | File A | Grade A | File B | Grade B | corr |
|-----|--------|---------|--------|---------|------|
| A (exact) | `NormalG0 (291).png` | 0 | `DoubtfulG1 (336).png` | 1 | 1.000 |
| A (exact) | `NormalG0 (433).png` | 0 | `DoubtfulG1 (345).png` | 1 | 1.000 |
| B (near) | `DoubtfulG1 (448).png` | 1 | `MildG2 (220).png` | 2 | 0.9999 |
| B (near) | `MildG2 (112).png` | 2 | `ModerateG3 (130).png` | 3 | 1.000 |

Image grid: `outputs/figures/external_audit_v4/Expert-II_cross_grade_dups.png`

**All duplicate groups containing a cross-grade pair are excluded from the evaluation set regardless of which label is "correct".**

---

## 2. Phash collision analysis (within expert)

Of 1 650 images per expert, 1 542 unique phashes → 83 collision groups (191 images involved). Groups verified at pixel level:

| Category | Pairs | Same-grade | Cross-grade |
|----------|-------|-----------|------------|
| **A — exact pixel dups** | 84 | 81 | 3 (E-I) / 2 (E-II) |
| **B — near-dups** (corr > 0.98) | 46 | 44 | 2 (each expert) |
| **C — phash collisions** (different images) | 25 | ~5 | ~20 |

> [!IMPORTANT]
> phash alone is not sufficient to establish content identity.
> Category C pairs are genuinely different images with the same 64-bit hash.
> All downstream matching uses pixel-level verification (exact equality or norm-corr > 0.98).

---

## 3. Cross-expert matching and label comparison

### Matching procedure
1. For each Expert-I image, find all Expert-II images with the same phash.
2. If exactly one E-II phash match → pixel-verify (norm-corr and exact equality).
3. Multiple E-II matches (due to intra-expert dup groups) → ambiguous.

| Outcome | Count |
|---------|-------|
| One-to-one pixel-verified matches (all norm-corr = 1.000) | 1 459 |
| Ambiguous (phash matches >1 E-II image) | 191 |
| Unmatched | 0 |

### Expert label comparison on 1 459 unambiguous matched pairs

| Metric | Value |
|--------|-------|
| Percent agreement | 99.38 % |
| Cohen's κ | 0.9919 |
| Quadratic weighted κ | 0.9984 |

> [!WARNING]
> **This is NOT independent inter-rater agreement.** The dataset does not state whether the two
> annotations were made independently, blinded, or sequentially. 99.4% agreement and κ = 0.99
> is unusually high for KL grading. Published KL grading studies report a wide range of
> inter-rater agreement depending on rater experience, training, and case mix — the high figures
> here likely reflect a dependent annotation process, the removal of ambiguous cases, or a
> case mix dominated by unambiguous radiographs. Do not cite these figures as evidence of
> high annotator reliability.

### Confusion matrix (1 459 matched pairs; rows = Expert-I grade, cols = Expert-II grade)

| E-I ↓ / E-II → | G0 | G1 | G2 | G3 | G4 |
|----------------|----|----|----|----|-----|
| G0 | 420 | 9 | 0 | 0 | 0 |
| G1 | 0 | 451 | 0 | 0 | 0 |
| G2 | 0 | 0 | 201 | 0 | 0 |
| G3 | 0 | 0 | 0 | 174 | 0 |
| G4 | 0 | 0 | 0 | 0 | 204 |

9 disagreements: all Expert-I G0 → Expert-II G1.

---

## 4. Renumbering analysis (475 same-name/different-image pairs)

All 475 same-name/diff-SHA256 pairs are in the **grade-1 (1Doubtful) folder only**. Grades 0, 2, 3, 4 have zero such pairs.

For 450 of the 475 (25 ambiguous due to intra-expert dup groups), the content match in Expert-II has a uniform offset of **+6** (num_E-II − num_E-I = +6 for every resolved pair; no transitions):

| Offset | Count (of 450 resolved) |
|--------|------------------------|
| **+6** | **450** |

**Offset histogram:** `outputs/figures/external_audit_v4/offset_distribution.png`

### Interpretation: consistent with 6 grade-0 images inserted at the start of E-II grade-1

Expert-II's grade-1 folder (488 images) = Expert-I's grade-1 (477 images) with:
- 6 reclassified images **inserted at positions (1)–(6)** (the new grade-1 start), shifting the existing 477 images to positions (7)–(483). This creates offset +6 throughout.
- 5 more reclassified images **appended at positions (484)–(488)**.
- Total reclassified: 6 + 5 = **11**, consistent with the 11-file difference in grade-0 counts.

The 11 Expert-II-unique filenames `(478)`–`(488)` are at the **apparent end** of E-II's grade-1 sequence (E-I only has up to (477)), but positions (478)–(483) carry the content of E-I grade-1 images (472)–(477) (confirmed by phash match, offset +6), while (484)–(488) carry reclassified grade-0 content.

This is fully consistent with "+6 for all 475": it reflects a systematic insertion at the start of the grade-1 sequence, not an error in sampling.

---

## 5. Intensity analysis

### I;16 (16-bit grayscale) — 80 images per expert

**Rule (applied to these 80 images only; does NOT apply to RGB images):**
1. Load as uint16
2. Clip to `[p1_per_image, p99_per_image]` (removes extreme pixels at tails)
3. Rescale linearly to `[0, 255]` uint8

Global I;16 statistics across all 80 images (raw uint16):

| Percentile | Raw uint16 | After → uint8 |
|-----------|-----------|--------------|
| p1 | 0 | 0.0 |
| p5 | 8 | 0.0 |
| p25 | 8 709 | 40.3 |
| p50 | 32 608 | 172.4 |
| p75 | 41 237 | 219.1 |
| p95 | 45 857 | 243.6 |
| p99 | 48 427 | 255.0 |
| max | 57 454 | — |

The I;16 images use roughly 74% of the uint16 range (max 57 454 of 65 535). Clipping to [p1, p99] removes the low-intensity border/non-tissue pixels before rescaling.

**Comparison:** After conversion, I;16 median ≈ 172 vs RGB grayscale median ≈ 142 vs training image median ≈ 162. The converted I;16 images are somewhat brighter than the RGB images in this dataset, which may affect model outputs for those 80 images.

Histogram figure (before / after / RGB / training): `outputs/figures/external_audit_v4/intensity_before_after.png`

**Sensitivity analysis (pre-declared):** When external evaluation results are reported, a parallel evaluation excluding the 80 I;16 images will be run and reported. This is exploratory; it uses the same frozen models and preprocessing; no retraining.

### Non-grayscale RGB — 3 images flagged

| File | Grade | mean\|R-G\| | mean\|R-B\| |
|------|-------|------------|------------|
| ModerateG3 (19).png | 3 | 9.03 | 10.89 |
| ModerateG3 (68).png | 3 | 8.15 | 9.83 |
| ModerateG3 (213).png | 3 | 0.18 | 0.18 |

The first two have modest colour tints (< 11/255 mean channel difference); they will be treated as grayscale (converted with `.convert("L")`). The third is essentially grayscale. These 3 are retained but flagged.

---

## 6. Deduplication groups and final evaluation set

### Definition (see `docs/external_protocol.md` §2 for the full protocol)

All images across both experts are clustered into **duplicate groups** by pixel-verified content match using **complete linkage at normalised correlation ≥ 0.98**, computed on original 300 × 162 grayscale pixel content (not on thumbnails — resizing to 128 × 128 caused oversmoothing and spurious near-perfect correlations for unrelated images). See `scripts/audit_external_v5.py` for the implementation. Each group may contain images from Expert-I, Expert-II, or both.

- **Within-expert same-grade groups:** keep one representative.
- **Cross-expert same-grade groups:** grade agrees → include in agreement subset.
- **Any group with conflicting grades** (same image in two different grade folders, within or across experts): **excluded entirely**.
- **Unresolvable groups** (ambiguous phash matches, impossible to verify uniquely): **excluded**.

The 5 E-I cross-grade pairs and 4 E-II cross-grade pairs (some overlap the same radiograph) are excluded. The 9 expert disagreements (E-I G0 ↔ E-II G1) are also excluded from the primary set.

### Final evaluation set counts (complete-linkage groups, corrected; `scripts/audit_external_v5.py`)

> This supersedes the earlier n = 1 450 (audit v3/v4). The corrected figure uses
> complete-linkage clustering across all 3 300 original-resolution images.

| Grade | n (primary agreement subset) |
|-------|------------------------------|
| 0 | 368 |
| 1 | 426 |
| 2 | 175 |
| 3 | 153 |
| 4 | 203 |
| **Total** | **1 325** |

Groups of size > 1: **1 358** (all groups). Largest group: 18 (all G2). Conflicting groups dropped: **33**.

**Bootstrap unit:** duplicate group (not individual image). Images within the same group are resampled together. This is equivalent to image-level bootstrap when all groups have size 1, but correctly handles retained within-expert same-grade duplicates if any remain after exclusion. State explicitly: **there are no patient IDs; images from the same patient may appear as separate groups, so CIs may still be too narrow.**

---

## 7. Limitations

- **No patient IDs** — bootstrap CIs are group-level, not patient-level; CIs may be too narrow.
- **Domain gap** — external images are thin strips (≈ 300×162 px); training images are full/near-full knee radiographs.
- **Annotation process unknown** — whether annotations were independent is not documented.
- **Label noise** — 5 (E-I) / 4 (E-II) cross-grade duplicate pairs; excluded from evaluation.
- **I;16 intensity mismatch** — after conversion, median intensity differs from RGB; sensitivity analysis planned.
- **Non-grayscale RGB** — 3 images with minor colour offset; treated as grayscale.
