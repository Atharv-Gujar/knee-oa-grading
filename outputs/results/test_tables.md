# Phase 5 Test-Set Results

> **Note:** These tables are built from saved JSON files only.
> No model is loaded; no metric is recomputed.
> ECE values are **after temperature scaling** (ECE before scaling is not
> stored in the test JSONs — see `temperature.json` for val-set ECE before/after).
> Bootstrap 95% CIs are patient-level (10 000 resamples, seed 42), computed
> at evaluation time and read verbatim from the saved files.
> Mean and std are over 3 seeds (sample std, ddof=1).
> No significance claims are made between close results.

## 1. Summary table

| Model | Acc % | Macro-F1 % | QWK | MAE | ±1 Acc % | ECE (after T) | T (mean) |
|---|---|---|---|---|---|---|---|
| DenseNet-121 (3 seeds) | 68.66 ± 0.10 | 69.44 ± 0.33 | 0.8387 ± 0.0057 | 0.3595 ± 0.0054 | 95.41 ± 0.42 | 0.0257 ± 0.0092 | 1.5377 |
| ResNet-50 (3 seeds) | 67.98 ± 0.39 | 66.31 ± 0.80 | 0.8227 ± 0.0079 | 0.3853 ± 0.0094 | 93.50 ± 0.66 | 0.0270 ± 0.0043 | 1.3821 |
| EfficientNet-B0 (3 seeds) | 63.77 ± 0.16 | 63.66 ± 0.63 | 0.7781 ± 0.0043 | 0.4515 ± 0.0042 | 91.28 ± 0.35 | 0.0252 ± 0.0031 | 2.1177 |
| Ensemble (DN121 s42+s43+s44) | 71.07 | 70.95 | 0.8514 | 0.3321 | 95.71 | 0.0232 | 1.3746 |

## 2. Per-seed detail

| Tag | Acc % | Macro-F1 % | QWK | MAE | ±1 Acc % | ECE (after T) | T |
|---|---|---|---|---|---|---|---|
| densenet121_base_s42 | 68.78 | 69.79 | 0.8423 | 0.3539 | 95.83 | 0.0307 | 1.4786 |
| densenet121_base_s43 | 68.60 | 69.12 | 0.8415 | 0.3599 | 95.41 | 0.0312 | 1.2381 |
| densenet121_base_s44 | 68.60 | 69.42 | 0.8321 | 0.3647 | 94.99 | 0.0151 | 1.8964 |
| resnet50_base_s42 | 67.69 | 65.47 | 0.8247 | 0.3859 | 93.72 | 0.0268 | 1.3240 |
| resnet50_base_s43 | 67.81 | 66.40 | 0.8140 | 0.3943 | 92.75 | 0.0313 | 1.4567 |
| resnet50_base_s44 | 68.42 | 67.05 | 0.8293 | 0.3756 | 94.02 | 0.0228 | 1.3656 |
| efficientnet_b0_base_s42 | 63.59 | 63.18 | 0.7768 | 0.4511 | 91.49 | 0.0268 | 1.8995 |
| efficientnet_b0_base_s43 | 63.89 | 63.41 | 0.7747 | 0.4559 | 90.88 | 0.0217 | 2.1601 |
| efficientnet_b0_base_s44 | 63.83 | 64.38 | 0.7830 | 0.4475 | 91.49 | 0.0271 | 2.2934 |
| ensemble_dn121 | 71.07 | 70.95 | 0.8514 | 0.3321 | 95.71 | 0.0232 | 1.3746 |

## 3. Bootstrap 95% CIs (patient-level, 10 000 resamples)

> CIs are read verbatim from `bootstrap_95ci` in each test JSON.
> Metric: [2.5th percentile, 97.5th percentile] (×100 for %).

| Tag | accuracy | macro_f1 | qwk | mae | within_one |
|---|---|---|---|---|---|
| densenet121_base_s42 | [66.30, 71.20] | [67.00, 72.23] | [0.8219, 0.8606] | [0.3255, 0.3835] | [94.75, 96.80] |
| densenet121_base_s43 | [66.24, 71.01] | [66.33, 71.70] | [0.8218, 0.8598] | [0.3309, 0.3889] | [94.32, 96.44] |
| densenet121_base_s44 | [66.24, 70.95] | [66.68, 71.89] | [0.8107, 0.8516] | [0.3351, 0.3943] | [93.84, 96.07] |
| resnet50_base_s42 | [65.40, 70.05] | [62.64, 68.04] | [0.8023, 0.8448] | [0.3545, 0.4167] | [92.39, 94.99] |
| resnet50_base_s43 | [65.40, 70.23] | [63.52, 68.98] | [0.7901, 0.8356] | [0.3623, 0.4269] | [91.36, 94.08] |
| resnet50_base_s44 | [66.00, 70.83] | [64.33, 69.60] | [0.8079, 0.8492] | [0.3442, 0.4076] | [92.81, 95.17] |
| efficientnet_b0_base_s42 | [61.05, 66.06] | [60.06, 65.89] | [0.7502, 0.8009] | [0.4179, 0.4855] | [90.04, 92.87] |
| efficientnet_b0_base_s43 | [61.41, 66.30] | [60.43, 66.12] | [0.7476, 0.7990] | [0.4215, 0.4909] | [89.37, 92.33] |
| efficientnet_b0_base_s44 | [61.29, 66.25] | [61.62, 66.94] | [0.7569, 0.8062] | [0.4143, 0.4819] | [90.04, 92.87] |
| ensemble_dn121 | [68.78, 73.37] | [68.11, 73.50] | [0.8321, 0.8692] | [0.3037, 0.3605] | [94.63, 96.68] |

## 4. Early-OA metrics

> KL0 vs KL1: restricted to images with true label in {0,1}; score = P(KL1)/(P(KL0)+P(KL1)).
> KL≤1 vs KL≥2: all images; score = P(KL2)+P(KL3)+P(KL4); threshold = 0.5.
> See docs/phase5_protocol.md §3 for exact definitions.

### 4a. KL0 vs KL1 (two-class subset)

| Tag | n | Sens (KL1) | Spec (KL0) | AUC |
|---|---|---|---|---|
| densenet121_base_s42 | 935 | 0.6520 | 0.7809 | 0.7785 |
| densenet121_base_s43 | 935 | 0.6486 | 0.7746 | 0.7913 |
| densenet121_base_s44 | 935 | 0.5372 | 0.8044 | 0.7576 |
| resnet50_base_s42 | 935 | 0.5135 | 0.8545 | 0.7873 |
| resnet50_base_s43 | 935 | 0.5270 | 0.8685 | 0.7949 |
| resnet50_base_s44 | 935 | 0.5372 | 0.8607 | 0.7988 |
| efficientnet_b0_base_s42 | 935 | 0.3986 | 0.8451 | 0.6880 |
| efficientnet_b0_base_s43 | 935 | 0.4020 | 0.8419 | 0.6793 |
| efficientnet_b0_base_s44 | 935 | 0.4088 | 0.8294 | 0.6810 |
| ensemble_dn121 | 935 | 0.6250 | 0.8232 | 0.8004 |

### 4b. KL≤1 vs KL≥2 (all samples)

| Tag | n | Sens (KL≥2) | Spec (KL≤1) | AUC |
|---|---|---|---|---|
| densenet121_base_s42 | 1656 | 0.8197 | 0.9123 | 0.9462 |
| densenet121_base_s43 | 1656 | 0.8363 | 0.8973 | 0.9418 |
| densenet121_base_s44 | 1656 | 0.8003 | 0.9251 | 0.9377 |
| resnet50_base_s42 | 1656 | 0.8197 | 0.8888 | 0.9375 |
| resnet50_base_s43 | 1656 | 0.7753 | 0.9080 | 0.9345 |
| resnet50_base_s44 | 1656 | 0.7933 | 0.9091 | 0.9358 |
| efficientnet_b0_base_s42 | 1656 | 0.7282 | 0.9219 | 0.9178 |
| efficientnet_b0_base_s43 | 1656 | 0.7420 | 0.8973 | 0.9094 |
| efficientnet_b0_base_s44 | 1656 | 0.7545 | 0.9027 | 0.9163 |
| ensemble_dn121 | 1656 | 0.8197 | 0.9155 | 0.9490 |

## 5. Per-class metrics (from saved test JSONs)

> Per-class precision, recall, F1 are stored in `per_class` in each test JSON.
> These are descriptive; they are not recomputed here.

### DenseNet-121

**densenet121_base_s42**

| Grade | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| KL0 | 0.7955 | 0.7731 | 0.7841 | 639 |
| KL1 | 0.3587 | 0.3818 | 0.3699 | 296 |
| KL2 | 0.6871 | 0.7025 | 0.6947 | 447 |
| KL3 | 0.8165 | 0.7982 | 0.8073 | 223 |
| KL4 | 0.8889 | 0.7843 | 0.8333 | 51 |

**densenet121_base_s43**

| Grade | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| KL0 | 0.7885 | 0.7700 | 0.7791 | 639 |
| KL1 | 0.3768 | 0.3615 | 0.3690 | 296 |
| KL2 | 0.6814 | 0.6890 | 0.6852 | 447 |
| KL3 | 0.7633 | 0.8386 | 0.7991 | 223 |
| KL4 | 0.8235 | 0.8235 | 0.8235 | 51 |

**densenet121_base_s44**

| Grade | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| KL0 | 0.7571 | 0.7950 | 0.7756 | 639 |
| KL1 | 0.3864 | 0.4020 | 0.3940 | 296 |
| KL2 | 0.7014 | 0.6622 | 0.6812 | 447 |
| KL3 | 0.8216 | 0.7848 | 0.8028 | 223 |
| KL4 | 0.9048 | 0.7451 | 0.8172 | 51 |

### ResNet-50

**resnet50_base_s42**

| Grade | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| KL0 | 0.7374 | 0.8482 | 0.7889 | 639 |
| KL1 | 0.3270 | 0.1757 | 0.2286 | 296 |
| KL2 | 0.6356 | 0.7025 | 0.6674 | 447 |
| KL3 | 0.7953 | 0.7668 | 0.7808 | 223 |
| KL4 | 0.7925 | 0.8235 | 0.8077 | 51 |

**resnet50_base_s43**

| Grade | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| KL0 | 0.7284 | 0.8560 | 0.7871 | 639 |
| KL1 | 0.3802 | 0.2466 | 0.2992 | 296 |
| KL2 | 0.6449 | 0.6622 | 0.6534 | 447 |
| KL3 | 0.8250 | 0.7399 | 0.7801 | 223 |
| KL4 | 0.7778 | 0.8235 | 0.8000 | 51 |

**resnet50_base_s44**

| Grade | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| KL0 | 0.7422 | 0.8513 | 0.7930 | 639 |
| KL1 | 0.3711 | 0.2432 | 0.2939 | 296 |
| KL2 | 0.6638 | 0.6846 | 0.6740 | 447 |
| KL3 | 0.7788 | 0.7578 | 0.7682 | 223 |
| KL4 | 0.8235 | 0.8235 | 0.8235 | 51 |

### EfficientNet-B0

**efficientnet_b0_base_s42**

| Grade | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| KL0 | 0.6862 | 0.8075 | 0.7419 | 639 |
| KL1 | 0.3099 | 0.2534 | 0.2788 | 296 |
| KL2 | 0.6297 | 0.5973 | 0.6131 | 447 |
| KL3 | 0.8050 | 0.7220 | 0.7612 | 223 |
| KL4 | 0.8947 | 0.6667 | 0.7640 | 51 |

**efficientnet_b0_base_s43**

| Grade | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| KL0 | 0.6919 | 0.8153 | 0.7486 | 639 |
| KL1 | 0.3433 | 0.2703 | 0.3025 | 296 |
| KL2 | 0.6416 | 0.5727 | 0.6052 | 447 |
| KL3 | 0.7265 | 0.7265 | 0.7265 | 223 |
| KL4 | 0.8125 | 0.7647 | 0.7879 | 51 |

**efficientnet_b0_base_s44**

| Grade | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| KL0 | 0.6979 | 0.7919 | 0.7419 | 639 |
| KL1 | 0.3065 | 0.2568 | 0.2794 | 296 |
| KL2 | 0.6351 | 0.5996 | 0.6168 | 447 |
| KL3 | 0.7804 | 0.7489 | 0.7643 | 223 |
| KL4 | 0.8511 | 0.7843 | 0.8163 | 51 |

### Ensemble (DN121 s42+s43+s44)

| Grade | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| KL0 | 0.7909 | 0.8169 | 0.8037 | 639 |
| KL1 | 0.4091 | 0.3953 | 0.4021 | 296 |
| KL2 | 0.7172 | 0.7092 | 0.7132 | 447 |
| KL3 | 0.8161 | 0.8161 | 0.8161 | 223 |
| KL4 | 0.8667 | 0.7647 | 0.8125 | 51 |

## 6. Confusion matrices (from saved test JSONs)

> Rows = true KL grade, columns = predicted KL grade.
> Read verbatim from `confusion_matrix` in each test JSON; not recomputed.

### DenseNet-121

**densenet121_base_s42**

| True↓ / Pred→ | KL0 | KL1 | KL2 | KL3 | KL4 |
|--------------|-----|-----|-----|-----|-----|
| KL0 | 494 | 118 | 27 | 0 | 0 |
| KL1 | 96 | 113 | 81 | 6 | 0 |
| KL2 | 31 | 79 | 314 | 23 | 0 |
| KL3 | 0 | 5 | 35 | 178 | 5 |
| KL4 | 0 | 0 | 0 | 11 | 40 |

**densenet121_base_s43**

| True↓ / Pred→ | KL0 | KL1 | KL2 | KL3 | KL4 |
|--------------|-----|-----|-----|-----|-----|
| KL0 | 492 | 114 | 33 | 0 | 0 |
| KL1 | 97 | 107 | 87 | 5 | 0 |
| KL2 | 35 | 60 | 308 | 44 | 0 |
| KL3 | 0 | 3 | 24 | 187 | 9 |
| KL4 | 0 | 0 | 0 | 9 | 42 |

**densenet121_base_s44**

| True↓ / Pred→ | KL0 | KL1 | KL2 | KL3 | KL4 |
|--------------|-----|-----|-----|-----|-----|
| KL0 | 508 | 102 | 29 | 0 | 0 |
| KL1 | 116 | 119 | 60 | 1 | 0 |
| KL2 | 46 | 81 | 296 | 24 | 0 |
| KL3 | 1 | 6 | 37 | 175 | 4 |
| KL4 | 0 | 0 | 0 | 13 | 38 |

### ResNet-50

**resnet50_base_s42**

| True↓ / Pred→ | KL0 | KL1 | KL2 | KL3 | KL4 |
|--------------|-----|-----|-----|-----|-----|
| KL0 | 542 | 57 | 40 | 0 | 0 |
| KL1 | 137 | 52 | 102 | 5 | 0 |
| KL2 | 56 | 47 | 314 | 30 | 0 |
| KL3 | 0 | 3 | 38 | 171 | 11 |
| KL4 | 0 | 0 | 0 | 9 | 42 |

**resnet50_base_s43**

| True↓ / Pred→ | KL0 | KL1 | KL2 | KL3 | KL4 |
|--------------|-----|-----|-----|-----|-----|
| KL0 | 547 | 51 | 41 | 0 | 0 |
| KL1 | 137 | 73 | 82 | 4 | 0 |
| KL2 | 67 | 61 | 296 | 23 | 0 |
| KL3 | 0 | 7 | 39 | 165 | 12 |
| KL4 | 0 | 0 | 1 | 8 | 42 |

**resnet50_base_s44**

| True↓ / Pred→ | KL0 | KL1 | KL2 | KL3 | KL4 |
|--------------|-----|-----|-----|-----|-----|
| KL0 | 544 | 61 | 34 | 0 | 0 |
| KL1 | 136 | 72 | 81 | 7 | 0 |
| KL2 | 53 | 56 | 306 | 32 | 0 |
| KL3 | 0 | 5 | 40 | 169 | 9 |
| KL4 | 0 | 0 | 0 | 9 | 42 |

### EfficientNet-B0

**efficientnet_b0_base_s42**

| True↓ / Pred→ | KL0 | KL1 | KL2 | KL3 | KL4 |
|--------------|-----|-----|-----|-----|-----|
| KL0 | 516 | 79 | 44 | 0 | 0 |
| KL1 | 155 | 75 | 62 | 4 | 0 |
| KL2 | 78 | 80 | 267 | 22 | 0 |
| KL3 | 3 | 8 | 47 | 161 | 4 |
| KL4 | 0 | 0 | 4 | 13 | 34 |

**efficientnet_b0_base_s43**

| True↓ / Pred→ | KL0 | KL1 | KL2 | KL3 | KL4 |
|--------------|-----|-----|-----|-----|-----|
| KL0 | 521 | 76 | 40 | 2 | 0 |
| KL1 | 142 | 80 | 64 | 10 | 0 |
| KL2 | 86 | 68 | 256 | 37 | 0 |
| KL3 | 4 | 9 | 39 | 162 | 9 |
| KL4 | 0 | 0 | 0 | 12 | 39 |

**efficientnet_b0_base_s44**

| True↓ / Pred→ | KL0 | KL1 | KL2 | KL3 | KL4 |
|--------------|-----|-----|-----|-----|-----|
| KL0 | 506 | 82 | 51 | 0 | 0 |
| KL1 | 149 | 76 | 65 | 6 | 0 |
| KL2 | 69 | 78 | 268 | 32 | 0 |
| KL3 | 1 | 12 | 36 | 167 | 7 |
| KL4 | 0 | 0 | 2 | 9 | 40 |

### Ensemble (DN121 s42+s43+s44)

| True↓ / Pred→ | KL0 | KL1 | KL2 | KL3 | KL4 |
|--------------|-----|-----|-----|-----|-----|
| KL0 | 522 | 92 | 25 | 0 | 0 |
| KL1 | 103 | 117 | 72 | 4 | 0 |
| KL2 | 35 | 70 | 317 | 25 | 0 |
| KL3 | 0 | 7 | 28 | 182 | 6 |
| KL4 | 0 | 0 | 0 | 12 | 39 |

## 7. Metrics NOT available in the saved test JSONs

The following metrics are **not** present in the test JSONs and are therefore
**not computed or reported** here:

- **ECE before temperature scaling on the test set.** ECE before/after scaling
  was computed on the validation set (in-sample) and stored in `temperature.json`.
  After-scaling ECE on the test set (above) is out-of-sample.
- **One-vs-rest AUC CIs.** `ovr_auc` values are stored but no bootstrap CI
  was computed for them at evaluation time.

If a single documented descriptive pass for these is later approved,
it must load the saved results (not re-run any model) and must not overwrite
any existing result file.

## 8. Metadata

- Evaluation code commit: `0122e8d`
- Evaluation timestamp: `2026-11-13T14:51:07.168346`
- Bootstrap: 10000 resamples, patient-level (filename[:7] = patient ID), seed 42
- Number of test samples: 1656 (per single-model eval)
- Number of unique patients in test set (s42): 828
