# Task Definition: AI-Driven Knee Osteoarthritis Detection

## Target

Classify knee X-ray images into **Kellgren-Lawrence (KL) grades 0–4**, which indicate
the severity of osteoarthritis (OA) in the knee joint:

| Grade | Meaning |
|-------|---------|
| 0 | Normal — no signs of OA |
| 1 | Doubtful — possible minor bone changes |
| 2 | Mild — definite small bone spurs, possible joint-space narrowing |
| 3 | Moderate — multiple bone spurs, definite joint-space narrowing |
| 4 | Severe — large bone spurs, significant joint-space narrowing, bone deformity |

## Labels

- 5 classes: 0, 1, 2, 3, 4 (ordinal but treated as classification).
- Labels are derived from the folder names in the dataset.

## Metrics

| Metric | Why it matters |
|--------|----------------|
| Accuracy | Overall correctness |
| Macro-F1 | Balances performance across all grades (important because classes are imbalanced) |
| Per-class precision & recall | Shows whether the model ignores rare grades (especially KL 1) |
| Confusion matrix | Shows which grades get confused with each other |
| Quadratic weighted kappa | Measures agreement, penalizing large grading errors more |
| MAE (mean absolute error in grades) | Average distance between predicted and true grade |
| ±1-grade accuracy | Percentage of predictions within one grade of the truth |
| One-vs-rest AUC | Per-class discrimination ability |
| KL 0 vs 1 sensitivity/specificity | Early OA detection ability |
| KL 0-1 vs 2+ sensitivity/specificity | Clinical threshold (normal vs definite OA) |

## Intended Role

**Research prototype / decision-support aid.**

This system is **NOT** a diagnostic tool. It is a proof-of-concept built for a
B.Tech final-year project. Every user-facing output must carry the disclaimer:

> "This is a research prototype and is not intended for clinical diagnosis."

## Out of Scope

- MRI analysis
- Histopathology
- Proteomics / biomarker analysis
- TMJ (temporomandibular joint) — we focus only on knee joints
- Clinical deployment or regulatory approval
