# External Test Dataset Protocol

> Created: 2026-11-06. No external data has been downloaded or evaluated yet.

## Status: NOT YET DONE

The AGENTS.md Phase 5 specifies an external test set for out-of-distribution
generalisation testing. This document records what must be decided and done
before any external evaluation.

---

## 1. What AGENTS.md requires

> "External test set: a second public knee X-ray dataset with KL labels, used
> only for testing the primary-trained model. Verify license and label mapping
> first, then ask the human to confirm the choice."

---

## 2. Candidate external datasets

The following are public, de-identified knee X-ray datasets with KL grades.
**None have been downloaded or evaluated.** Human approval is required before
any download.

| Dataset | Source | License | KL grades | Approx. size | Notes |
|---------|--------|---------|-----------|--------------|-------|
| OAI full (public subset) | UCSF / NIH | OAI data agreement required | 0–4 | ~9,000 | Requires application; not suitable without approval |
| Mendeley Knee X-ray (Chen et al.) | Mendeley Data | CC BY 4.0 | 0–4 | ~1,650 | Different acquisition protocol; already used as primary |
| SKI10 | Grand Challenge | Research only | No KL grades | — | Not suitable |
| Chondromatosis dataset (Kaggle) | Kaggle | varies | No KL | — | Not suitable |
| MOST dataset | Public | MOST DUA required | 0–4 | ~3,000 | Requires data use agreement application |

> **Current recommendation (pending human approval):** The Mendeley dataset was
> already used as the primary dataset. No suitable fully-public, freely
> downloadable dataset with KL 0–4 labels has been identified that does not
> overlap or require a data-use agreement. Human should confirm:
> (a) whether the OAI or MOST application has been submitted,
> (b) whether a different dataset should be used, or
> (c) whether the external evaluation should be noted as future work.

---

## 3. Protocol (once dataset is approved)

1. **License check:** record license in this file and in `docs/data_audit.md`.
2. **Label mapping:** KL grades must map 1:1 to our 0–4 scheme. Document any discrepancies.
3. **Preprocessing:** apply the same pipeline as the primary dataset (grayscale→3-channel, CLAHE off, resize 224×224, ImageNet normalisation). No retraining.
4. **Model used:** DN121 base (all 3 seeds), ensemble. Same checkpoints as Phase 5.
5. **Metrics:** same as Phase 5 (§5 of `docs/phase5_protocol.md`), no bootstrap (smaller dataset).
6. **Leakage check:** verify no overlap with primary dataset by filename and hash.
7. **Output:** `outputs/results/external_test_<dataset_name>.json` and entry in `docs/results.md`.

---

## 4. Data audit entry (to be completed after approval)

```
Dataset:      <name>
Source URL:   <url>
License:      <license>
Label scheme: KL 0-4, <grader details>
Downloaded:   <date>
SHA-256:      <hash of archive>
Overlap check: <result>
```

---

> **Action required:** Ask the human which external dataset to use and whether
> any data-use agreement has been submitted. Do not download anything without
> approval.

