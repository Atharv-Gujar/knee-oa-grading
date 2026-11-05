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

| Date | Run Tag | Config | Git Commit | Status |
|------|---------|--------|------------|--------|

| 2026-11-05 15:48 | resnet50_base_s42_smoke | resnet50_base_s42.yaml | n/a | completed |
| 2026-11-05 16:31 | resnet50_base_s42 | resnet50_base_s42.yaml | 66fcb58 | completed |
| 2026-11-05 17:08 | resnet50_base_s43 | resnet50_base_s43.yaml | 66fcb58 | completed |
