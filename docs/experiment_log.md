# Experiment Log

One row per completed run. Numbers come from saved `metrics.json` files only — never fabricated.

## Code change note

The two base runs (`resnet50_base_s42`, `resnet50_base_s43`) were executed at commit **66fcb58**.
The two CLAHE runs (`resnet50_clahe_s42`, `resnet50_clahe_s43`) will be executed at the next
commit (after this fix). The **only code change between the two commits** is the CLAHE pickling
fix in `src/datasets.py`: the `cv2.CLAHE` object is no longer stored on the dataset instance;
it is created lazily inside `__getitem__` and discarded immediately. The CLAHE-off path
(all base runs) is bit-for-bit identical before and after the fix (verified by
`TestCLAHEPickling::test_clahe_off_tensor_unchanged_by_fix`).

## Git commits per run

| Commit | Runs | Code changes vs previous commit |
|--------|------|---------------------------------|
| `66fcb58` | resnet50_base_s42, resnet50_base_s43 | Initial training code (no CLAHE fix, no persistent_workers) |
| `d34e207` | resnet50_clahe_s42, resnet50_clahe_s43 | CLAHE pickling fix only: `cv2.CLAHE` created lazily in `__getitem__`; CLAHE-off path bit-identical |
| `6ce570b` | resnet50_base_s44, densenet121_base_s42/s43/s44, efficientnet_b0_base_s42/s43/s44 | persistent_workers support + `cv2.__version__` fix; no hyperparameter changes |

Note: `metrics_best.json` files (written by `scripts/eval_best.py`) do not store `git_commit`; that field is in `metrics.json` (written by `src/train.py`).

## persistent_workers change (adopted after first 4 runs)

A loader benchmark showed that `persistent_workers=True` saves **~14 s/epoch** on the RTX 3050 Ti
with `num_workers=2` (data time: 9.9 s → 0.25 s/epoch; total: 55 s → 41 s). This is a
system-level optimisation — it does **not** change model weights, gradients, or any metric.
Adopted in `src/datasets.py` for all runs from the 7-run full baseline onwards.
The first 4 runs (`resnet50_base/clahe_s42/s43`) were trained without it.

| Date | Run Tag | Config | Git Commit | Status |
|------|---------|--------|------------|--------|

| 2026-11-05 15:48 | resnet50_base_s42_smoke | resnet50_base_s42.yaml | n/a | completed |
| 2026-11-05 16:31 | resnet50_base_s42 | resnet50_base_s42.yaml | 66fcb58 | completed |
| 2026-11-05 17:08 | resnet50_base_s43 | resnet50_base_s43.yaml | 66fcb58 | completed |
| 2026-11-05 17:58 | resnet50_clahe_s42 | resnet50_clahe_s42.yaml | d34e207 | completed |
| 2026-11-05 18:41 | resnet50_clahe_s43 | resnet50_clahe_s43.yaml | d34e207 | completed |
| 2026-11-05 19:20 | resnet50_base_s44 | resnet50_base_s44.yaml | 6ce570b | completed |
| 2026-11-05 19:39 | densenet121_base_s42 | densenet121_base_s42.yaml | 6ce570b | completed |
| 2026-11-05 19:49 | densenet121_base_s43 | densenet121_base_s43.yaml | 6ce570b | completed |
| 2026-11-05 20:05 | densenet121_base_s44 | densenet121_base_s44.yaml | 6ce570b | completed |
| 2026-11-05 20:12 | efficientnet_b0_base_s42 | efficientnet_b0_base_s42.yaml | 6ce570b | completed |
| 2026-11-05 20:20 | efficientnet_b0_base_s43 | efficientnet_b0_base_s43.yaml | 6ce570b | completed |
| 2026-11-05 20:30 | efficientnet_b0_base_s44 | efficientnet_b0_base_s44.yaml | 6ce570b | completed |
| 2026-11-05 21:20 | densenet121_wce_s42_smoke | densenet121_wce_s42.yaml | 4038044 | completed |
