# Final Candidates for Phase 5 Test-Set Evaluation

> **This list is frozen before any test-set evaluation.**  
> Models are added here only after Phase 4 is complete and the list is approved.  
> The test set is evaluated **once per final model, never during development**.

---

## Candidate models

| # | Model | Variant | Seeds | Checkpoint | Notes |
|---|-------|---------|-------|------------|-------|
| 1 | densenet121 | base | 42, 43, 44 | `outputs/runs/densenet121_base_s4{2,3,4}/best.pt` | Phase 3 winner; plain CE |
| 2 | densenet121 | ensemble | 42+43+44 | averaged softmax of #1 checkpoints | No training; val results in `outputs/results/ensemble_val.json` |
| 3 | densenet121 | corn | 42, 43 | `outputs/runs/densenet121_corn_s4{2,3}/best.pt` | Only if CORN adoption rule passes on val |

> **CORN adoption rule (fixed):** mean val macro-F1 (s42+s43) ≥ densenet121 base mean (s42+s43) + 1 pp  
> **AND** not worse in either seed individually.  
> Base mean (s42+s43): 0.6947. Threshold: **0.7047**.  
> If CORN fails: candidate #3 is dropped from the list.

---

## Phase 5 Protocol

### What is evaluated
- Candidate #1 (DN121 base): all 3 seeds individually → mean ± std (ddof=1)
- Candidate #2 (ensemble): one evaluation (no seeds to aggregate)
- Candidate #3 (CORN): only if adopted; seeds 42+43 → mean ± std

### Metrics (all on the test set)
| Metric | Notes |
|--------|-------|
| Accuracy | Overall top-1 |
| Macro-F1 | Primary metric; unweighted mean over 5 classes |
| Quadratic Weighted Kappa (QWK) | Standard OA grading metric |
| Mean Absolute Error (MAE, grades) | Ordinal error |
| ±1-grade accuracy | Clinically relevant tolerance |
| Per-class precision, recall, F1 | All 5 KL grades |
| Sensitivity & specificity: KL0 vs KL1 | Early-OA detection |
| Sensitivity & specificity: KL0/1 vs KL2+ | Early vs established OA |
| One-vs-rest AUC (each class) | Discrimination per grade |
| Bootstrap 95% CI | 10,000 resamples on test predictions; fit once, never re-tuned |

### Calibration
- Temperature scaling: fit on the **validation set only** (never the test set)
- Report reliability curve and Expected Calibration Error (ECE) before and after scaling
- Apply calibrated probabilities to AUC and sensitivity/specificity

### Error analysis
- Confusion matrix heatmap
- Sample misclassified KL0/KL1 images (worst errors by confidence)
- Written up in `docs/results.md` with figures

### Ordering
1. Temperature scaling (fit on val) → save T parameter
2. Apply to val logits → check calibration on val
3. Evaluate each final model on test once → save `outputs/runs/<tag>/metrics_test.json`
4. Run bootstrap CIs on saved predictions
5. Write `docs/results.md`

---

## What is NOT evaluated on the test set
- Any model that was not approved at this checkpoint
- Any hyperparameter search using test results
- CLAHE variants, ResNet-50, EfficientNet-B0, WCE, focal, wsampler variants

---

> **Reminder:** This is a research prototype. Results on this cohort do not constitute
> clinical validation. See `docs/limitations.md`.
