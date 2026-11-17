# External Evaluation Protocol — Gornale & Patravali 2020

**Status:** DRAFT — awaiting user approval before any model evaluation.
**Date written:** 2026-11-14 (v5 — revised per Step-C further review)
**Prerequisite:** `docs/data_audit_external.md` (v4) accepted and preprocessing option
(A/B/C/D) approved by user.

---

## 1. Dataset summary

- **Dataset:** Gornale & Patravali 2020, CC BY 4.0, DOI 10.17632/t9ndx37v5h.1
- **Structure:** Two annotation sets (Expert-I and Expert-II), each containing 1 650 images.
- **Pixel-verified one-to-one matched pairs (across experts):** 1 459
- **Agreement subset (primary labels):** 1 450 images where both experts assign the same
  grade and no within-expert label conflict exists.
- **Disagreements (cross-expert):** 9 images (Expert-I G0 → Expert-II G1).
- **No patient IDs** — bootstrap CIs are group-level (see §6).

### Class distribution — full dataset per expert (n = 1 650)

| Grade | Expert-I n | Expert-II n | % of 1 650 |
|-------|-----------|------------|------------|
| 0 Normal | 514 | 503 | ≈ 31.0 / 30.5 |
| 1 Doubtful | 477 | 488 | ≈ 28.9 / 29.6 |
| 2 Mild | 253 | 253 | 15.3 |
| 3 Moderate | 200 | 200 | 12.1 |
| 4 Severe | 206 | 206 | **12.5** |

> Grade 4 is **206/1 650 = 12.5%** of the full dataset per expert.

### Class distribution — primary agreement subset (n = 1 450)

| Grade | n | % |
|-------|---|---|
| 0 Normal | 420 | 29.0 |
| 1 Doubtful | 451 | 31.1 |
| 2 Mild | 201 | 13.9 |
| 3 Moderate | 174 | 12.0 |
| 4 Severe | 204 | **14.1** |

> [!IMPORTANT]
> Grade 4 is **14.1%** of the agreement subset vs **12.5%** of the full dataset.
> The increase arises because the 9 disagreements (and groups excluded for conflicting labels)
> are concentrated in grades 0/1, not grade 4.
> Grade 4 is also **≈ 3%** of the OAI-derived training/test set.
> **Do not compare accuracy between this dataset and the primary test set** — accuracy
> depends on class mix. Use balanced accuracy (macro recall), macro-F1, QWK, and MAE.

---

## 2. Duplicate-group definition and evaluation set construction

### Why groups, not individual images

The dataset contains exact pixel duplicates and near-duplicates both within each expert's
folder and across experts. Treating duplicates as independent images would inflate bootstrap
CIs and bias evaluation metrics. All clustering is based on pixel-level evidence (exact match
or normalised correlation ≥ 0.98 on 8-bit grayscale), never on filename or phash alone
(phash alone produced false collisions).

### Grouping procedure

1. **Pool all images** from Expert-I (1 650) and Expert-II (1 650) into a single collection
   of 3 300 images (each image tagged with its source folder and grade label).
2. **Build duplicate groups** by connected-component clustering using **complete linkage**:
   - Two images are linked if their pixel-level normalised correlation is ≥ 0.98 (computed
     on the original 300 × 162 grayscale pixel content, not on a resized thumbnail —
     thumbnails caused false near-identical correlations due to oversmoothing).
   - phash alone is not trusted: 25 Cat-C hash collisions were found on genuinely different
     images.
   - **Complete linkage** is used (not single linkage): two clusters merge only if every
     pair across them has correlation ≥ 0.98. Single linkage produces 31 groups where the
     minimum internal pair correlation is as low as 0.93, indicating chaining of unrelated
     images.
   - Each connected component under complete linkage = one **duplicate group**.
3. **Within each group**, collect all assigned grade labels (Expert-I and Expert-II):
   - If **all** members carry the same grade → **concordant group**: keep one
     representative image with that grade. The representative is the first Expert-I member
     if present, otherwise first Expert-II member.
   - If **any two** members carry different grades → **conflicting group**: exclude the
     entire group from all evaluation sets.
4. **Singleton groups** (no duplicate found): treated as concordant if the image has only
   one grade assignment.

### Evaluation sets derived from groups

| Set | Definition | Label used |
|-----|-----------|-----------|
| **Primary (agreement subset)** | Concordant groups containing ≥ 1 Expert-I and ≥ 1 Expert-II member | Consensus grade (identical across both experts) |
| **Expert-I secondary** | All concordant groups containing ≥ 1 Expert-I member | Expert-I grade |
| **Expert-II secondary** | All concordant groups containing ≥ 1 Expert-II member | Expert-II grade |

Conflicting groups are excluded from all sets and listed in `docs/data_audit_external.md`.

### Group counts (from `scripts/audit_external_v5.py`)

> These numbers come from running complete-linkage clustering on all 3 300 original-resolution
> pixel arrays (300 × 162 uint8 grayscale). No model was loaded.

| Quantity | Count |
|----------|-------|
| Total images pooled | 3 300 |
| Unique SHA256 (truly distinct images) | 1 633 |
| Complete-linkage groups at corr ≥ 0.98 | 1 358 |
| Groups of size > 1 | 1 358 (all groups contain ≥ 2 images) |
| Largest group size | 18 (all G2, concordant) |
| Conflicting groups (dropped) | 33 |
| Concordant groups with both E-I and E-II members | 1 325 |
| Final **primary** evaluation set n | **1 325** |
| Final **Expert-I secondary** n | 1 325 |
| Final **Expert-II secondary** n | 1 325 |

**Why 1 325, not 1 450?**  
The earlier n = 1 450 (audit\_v3/v4) counted pairwise-matched images across experts
after excluding a fixed list of "ambiguous" cases.  The group-based approach here pools
all 3 300 images, applies complete-linkage clustering, and drops 33 conflicting groups —
some of which previously escaped the pairwise check because they involved within-expert
near-duplicates with different grades that only became apparent in the full cluster.
The group-based definition is more conservative and is the correct one.

**Per-grade counts (primary set, n = 1 325):**

| Grade | n | % |
|-------|---|---|
| 0 Normal | 368 | 27.8 |
| 1 Doubtful | 426 | 32.1 |
| 2 Mild | 175 | 13.2 |
| 3 Moderate | 153 | 11.5 |
| 4 Severe | 203 | 15.3 |

### Bootstrap unit

**Bootstrap resampling is by duplicate group, not by individual image.** Images in the same
group are resampled together (kept or excluded as a unit). This prevents leakage of
near-duplicates across bootstrap folds.

> [!IMPORTANT]
> There are no patient IDs in this dataset. Images from the same patient may appear as
> separate groups (different views, different sessions). Group-level bootstrap CIs account
> for within-group correlation but cannot account for between-patient correlation across
> separate groups. CIs should be treated as potentially too narrow.

---

## 3. Preprocessing

> [!WARNING]
> **Awaiting user approval.** See geometry grids in
> `outputs/figures/external_audit_v3/geometry_grade{0-4}.png`.
> Do NOT evaluate any model until the user selects one option.

**CLAHE is NOT applied** (models were trained with `clahe=False`).

Options shown in geometry grids (each at 224 × 224):

| Option | Description | What it loses |
|--------|-------------|---------------|
| A — Pad black | Pad shorter dimension with black to square, then resize 224 × 224 | Black borders differ from training distribution |
| B — Pad edge | Pad with replicated edge pixels to square, then resize | Edge repetition creates unnatural frame |
| C — Centre crop | Crop central square, resize 224 × 224 | Loses left/right edges of joint space (images are wider than tall ≈ 1.85:1) |
| D — Stretch | Direct resize to 224 × 224 ignoring aspect ratio | Distorts anatomy: horizontal compression ≈ 1.85× |

**Selected option:** _PENDING USER SELECTION_

### 16-bit (I;16) images — conversion rule

- **Number of I;16 images:** exactly 80 per expert (confirmed by `scripts/audit_external_v4.py`).
- **Conversion rule (fixed, pre-declared):** for each I;16 image individually, compute p1
  and p99 of that image's raw uint16 pixel values; clip to [p1, p99]; rescale linearly to
  uint8 [0, 255]. This is a **per-image** operation.
- **Note on dataset-level values:** across the 80 I;16 images, p99 values range up to
  ≈ 48 427 (of a maximum possible 65 535), and p1 ≈ 0. The value 48 427 is a
  dataset-level observation used only for reference; the actual per-image p99 is used in
  the conversion.
- **Brightness caveat:** after conversion, the median pixel value of I;16 images is
  approximately 172, compared to ≈ 142 for the native RGB images and ≈ 162 for the
  OAI-derived training images. The I;16 images therefore appear slightly brighter than
  the RGB subset. This is a known, pre-declared limitation of the conversion rule.
- **This rule is fixed** before any model run and cannot be changed after the first evaluation.
  It applies only to the 80 I;16 images; RGB images are converted to grayscale by standard
  channel averaging (or direct L-mode use if already grayscale).
- 3 non-grayscale RGB images (Moderate grade; mean |R − G| ≤ 9) are flagged but included;
  they are converted to grayscale by channel averaging.

### Normalisation

ImageNet mean/std (same as training). No other preprocessing changes.

### Pre-declared sensitivity analysis

Before any model evaluation, the following sensitivity analysis is registered:

> **SA-1 (I;16 exclusion):** Re-evaluate all frozen candidates on the primary agreement
> subset after removing the 80 I;16 images. All other settings unchanged.
> This analysis is run in the same evaluation script pass, writing to separate result files.
> It is pre-declared here and may not be added after seeing model outputs.

> **SA-2 (alternative geometry):** Re-evaluate all frozen candidates using the geometry
> preprocessing option NOT chosen as primary (i.e., one of A/B/C/D as designated by the
> user, applied to the same primary agreement set). All other settings unchanged.
> This analysis is run in the same evaluation script pass, writing to separate result files
> (suffix `_geom_alt`). It is pre-declared here and may not be added after seeing model
> outputs. The alternative geometry option will be recorded in this document once the user
> sends their primary geometry choice.

---

## 4. Models to evaluate

Frozen candidates declared in `docs/final_candidates.md`. No new models, no retraining.
Each candidate is evaluated **exactly once** per evaluation set.

### Primary candidates

| Tag | Checkpoint SHA-256 |
|-----|-------------------|
| `densenet121_base_s42` | `c8e18a23ac13fe08cc3d1197bc382f6d7581f65cb90305cd6af49a754b458eb4` |
| `densenet121_base_s43` | `e60db608bc47d10163ee52ba53aab26bd3c30b0d6d8623b7271413b53bf43b30` |
| `densenet121_base_s44` | `982c64441f9663338469b175870477ecd55cd17663d58a9d114b3023919571a6` |
| **Ensemble** (DN121 s42+s43+s44) | — logit average |

### Secondary candidates

| Tag | Checkpoint SHA-256 |
|-----|-------------------|
| `resnet50_base_s42` | `4a0c22ba5e04825a49669d4c7c9abf6ef2452ec6acd6993760960deddaddd0ea` |
| `resnet50_base_s43` | `185413d1bb5912f065a0e9d89c3b16fcd139e01254ce33a834d2217b32ba39d1` |
| `resnet50_base_s44` | `d7961572921d6e5aa577f8f36d01f3ee9ffac5d8311eef241013dd87db59aa7e` |
| `efficientnet_b0_base_s42` | `50260feee5c1b83389a9b22570d4fe8e5a71f23c76423bcbea5df3d7ab949021` |
| `efficientnet_b0_base_s43` | `1b438ebb6259a2fd2e23f10bc530b309b5cef70476b538f7d61620edb71f72f6` |
| `efficientnet_b0_base_s44` | `53b386f1d8d55dd14726cff832467a6412eb7d5fc16cd7a3a3adc46c6ce1d4a3` |

---

## 5. Temperature scaling

Each model's calibration temperature T was fit on the **OAI-derived validation set** and
stored in:

```
outputs/runs/<tag>/temperature.json          # per model
outputs/results/ensemble_temperature.json   # ensemble
```

**The same T values are reused for external evaluation without refitting.**
Refitting temperature on the external dataset is prohibited — it would constitute
hyperparameter tuning on what is an out-of-distribution test set.

The ensemble is the **logit-average** of DN121 s42, s43, s44 with temperature from
`outputs/results/ensemble_temperature.json`.

---

## 6. Metrics

Report all of the following. **Do NOT use accuracy as a primary metric** (class mix
differs from training; direct comparison with the primary test set is invalid).

### Primary metrics

| Metric | Rationale |
|--------|-----------|
| **Balanced accuracy (macro recall)** | Class-mix invariant; directly comparable across datasets |
| **Macro-F1** | Same rationale |
| **QWK** (quadratic weighted kappa) | Ordinal agreement; penalises large grade errors more |
| **MAE** (mean absolute error in grades) | Ordinal error magnitude |
| **Within-one accuracy** | Clinical tolerance |

### Per-class metrics

Per-class precision, recall, F1, and support — required because the class mix differs
substantially from training (Grade 4: 14.1% here vs ≈ 3% training).

### Early-OA metrics (same definitions as `docs/phase5_protocol.md §3`)

- **KL0 vs KL1:** sensitivity (KL1 = positive), specificity (KL0 = negative), AUC.
  Subset restricted to images where true grade ∈ {0, 1}.
- **KL≤1 vs KL≥2:** sensitivity (KL≥2 = positive), specificity (KL≤1 = negative), AUC.
  All images.

### Calibration

ECE after temperature scaling, computed on the external data as an out-of-distribution
observation. (Temperature T was not fit here.)

### Bootstrap CIs

- **Unit:** duplicate group (see §2).
- **Resamples:** 10 000, seed 42.
- **Coverage:** balanced accuracy, macro-F1, QWK, MAE, within-one, early-OA sensitivity
  and specificity. AUC via DeLong or bootstrap (same method as primary test).
- **Caveat (required in all reports):**
  > "There are no patient IDs in this dataset. Images from the same patient may appear
  > as separate groups. Group-level bootstrap CIs may therefore be too narrow."

### What NOT to do

- Do not compare accuracy with primary test set results.
- Do not make significance claims between close results.
- Do not use external results to select, modify, or retrain any model.
- Do not add post-hoc analyses not listed here.

---

## 7. Evaluation procedure

### Safety contract (`scripts/evaluate_external.py`)

The script must enforce all of the following before loading any model:

1. **`--confirm-external` flag required** — script exits with an error if the flag is absent.
2. **SHA-256 checkpoint verification** — each `best.pt` hash must match `FROZEN_HASHES` in
   `docs/final_candidates.md`. Script exits on mismatch.
3. **Clean git working tree** — `assert_working_tree_clean()` check; exits on uncommitted
   changes.
4. **No overwriting** — if any target result file already exists, the script exits with an
   error. It never overwrites existing result files under any circumstances.
5. **Temperature reuse** — reads `temperature.json` per model and `ensemble_temperature.json`
   for the ensemble. Does not refit. Exits if the file is missing.
6. **One pass per candidate** — the script evaluates each candidate exactly once per
   evaluation set in a single run.

### Result file naming

```
outputs/runs/<tag>/metrics_external_primary.json      # agreement subset, primary labels
outputs/runs/<tag>/metrics_external_e1.json           # Expert-I labels (secondary)
outputs/runs/<tag>/metrics_external_e2.json           # Expert-II labels (secondary)
outputs/runs/<tag>/metrics_external_primary_no16.json # SA-1: primary set, I;16 excluded
outputs/results/ensemble_external_primary.json        # ensemble, agreement subset
outputs/results/ensemble_external_e1.json             # ensemble, Expert-I
outputs/results/ensemble_external_e2.json             # ensemble, Expert-II
outputs/results/ensemble_external_primary_no16.json   # ensemble SA-1
```

Each file records: evaluation date, git commit hash, checkpoint SHA-256, preprocessing
option used, group count, final n per set, and all metrics with bootstrap CIs.

### Script

`scripts/evaluate_external.py` — to be written and committed **before** any model run.
The script must be reviewed by the user before execution.

---

## 8. Reporting

External results are:

- Supplementary to the primary (OAI-derived) test set results, not a replacement.
- Domain gap noted: external images are thin strips (≈ 300 × 162 px); training images are
  full or near-full knee radiographs (cropped by the OAI pipeline). This difference is
  described in `docs/data_audit_external.md`.
- Not used to generalise beyond these two datasets.
- Not used to select, modify, or retrain any model.
- The annotation process (independent vs sequential) is unknown; agreement figures are
  descriptive only and do not constitute validated independent inter-rater agreement.

---

## 9. Prerequisites checklist

- [ ] `docs/data_audit_external.md` (v4) accepted by user
- [ ] User selects preprocessing option (A / B / C / D) from geometry grids
- [ ] User approves this protocol document (v5)
- [ ] SA-2 alternative geometry option recorded (after user sends primary choice)
- [ ] `scripts/evaluate_external.py` written, committed and reviewed by user
- [ ] Git working tree clean at time of evaluation
- [ ] All 10 `best.pt` files present and SHA-256 verified

**Do not evaluate any model until all seven boxes are checked.**
