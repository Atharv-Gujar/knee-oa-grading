# Final Candidates — Frozen Before Test Evaluation

> **Freeze timestamp:** 2026-11-06T16:53 IST  
> **Freeze commit:** `0cdc0dd` (phase4-complete: CORN verdict)  
> **Evaluation code commit:** `11a9683` (phase5prep: val dry-run, gitignore fixes)  
> **This file is committed before any test evaluation.**

The SHA-256 hashes below are the values computed at freeze time and hard-coded into
`scripts/evaluate_test.py`. The script verifies them at runtime and aborts if any differ.

---

## Primary candidates

### DenseNet-121 base (3 seeds) — Phase 5 primary

| Tag | Checkpoint path | SHA-256 (best.pt) | Training commit |
|-----|-----------------|-------------------|-----------------|
| `densenet121_base_s42` | `outputs/runs/densenet121_base_s42/best.pt` | `c8e18a23ac13fe08cc3d1197bc382f6d7581f65cb90305cd6af49a754b458eb4` | `6ce570b` |
| `densenet121_base_s43` | `outputs/runs/densenet121_base_s43/best.pt` | `e60db608bc47d10163ee52ba53aab26bd3c30b0d6d8623b7271413b53bf43b30` | `6ce570b` |
| `densenet121_base_s44` | `outputs/runs/densenet121_base_s44/best.pt` | `982c64441f9663338469b175870477ecd55cd17663d58a9d114b3023919571a6` | `6ce570b` |

**Ensemble:** logit-average of all three seeds above. No separate checkpoint — computed at runtime.  
Temperature T is fit on the averaged val logits (see `docs/phase5_protocol.md §2`).

---

## Secondary candidates (Phase 3 comparison only)

> Secondary results are for the Phase 3 model comparison table only.
> No hyperparameter or model selection decisions use these test results.

### ResNet-50 base (3 seeds)

| Tag | Checkpoint path | SHA-256 (best.pt) | Training commit |
|-----|-----------------|-------------------|-----------------|
| `resnet50_base_s42` | `outputs/runs/resnet50_base_s42/best.pt` | `4a0c22ba5e04825a49669d4c7c9abf6ef2452ec6acd6993760960deddaddd0ea` | `6ce570b` |
| `resnet50_base_s43` | `outputs/runs/resnet50_base_s43/best.pt` | `185413d1bb5912f065a0e9d89c3b16fcd139e01254ce33a834d2217b32ba39d1` | `6ce570b` |
| `resnet50_base_s44` | `outputs/runs/resnet50_base_s44/best.pt` | `d7961572921d6e5aa577f8f36d01f3ee9ffac5d8311eef241013dd87db59aa7e` | `6ce570b` |

### EfficientNet-B0 base (3 seeds)

| Tag | Checkpoint path | SHA-256 (best.pt) | Training commit |
|-----|-----------------|-------------------|-----------------|
| `efficientnet_b0_base_s42` | `outputs/runs/efficientnet_b0_base_s42/best.pt` | `50260feee5c1b83389a9b22570d4fe8e5a71f23c76423bcbea5df3d7ab949021` | `6ce570b` |
| `efficientnet_b0_base_s43` | `outputs/runs/efficientnet_b0_base_s43/best.pt` | `1b438ebb6259a2fd2e23f10bc530b309b5cef70476b538f7d61620edb71f72f6` | `6ce570b` |
| `efficientnet_b0_base_s44` | `outputs/runs/efficientnet_b0_base_s44/best.pt` | `53b386f1d8d55dd14726cff832467a6412eb7d5fc16cd7a3a3adc46c6ce1d4a3` | `6ce570b` |

---

## Dropped candidates (Phase 4 — not evaluated on test set)

| Tag | Reason |
|-----|--------|
| `densenet121_wce_s42/s43` | Mean F1=0.7021 < threshold 0.7047; s42 worse than base |
| `densenet121_focal_s42/s43` | Both seeds worse than base |
| `densenet121_wsampler_s42/s43` | Mean F1=0.6913 < threshold; s42 worse than base |
| `densenet121_corn_s42/s43` | Mean F1=0.7012 < threshold 0.7047 (corrected decoding); missed by 0.35 pp |

CORN notes: `corn_predict` was originally decoded with plain sigmoid (wrong); fixed to use
`torch.cumprod(sigmoid)` (cumulative product, per Shi et al. 2021) before the checkpoint was
used in any test evaluation. The checkpoints were selected by early stopping using the original
(wrong) decoder; they are therefore sub-optimally selected relative to the corrected decoder.
Given that the corrected mean F1 (0.7012) still falls below the adoption threshold, the CORN
variant is not retrained — this is documented as a limitation.

---

## Verification

`scripts/evaluate_test.py` hardcodes these hashes in `FROZEN_HASHES` and calls
`verify_checkpoint_hashes()` before any evaluation. It also calls `assert_working_tree_clean()`
before any test-set run to ensure the evaluation code is committed.


## Test evaluation record

- **Evaluated at commit:** `0122e8d` (phase5prep3)
- **Evaluation date/time:** 2026-11-13T14:51:07 IST
- **Script:** `python scripts/evaluate_test.py --all-primary --confirm-test`
- **Result files committed in:** `1807f23`
  - `outputs/runs/densenet121_base_s42/metrics_test.json`
  - `outputs/runs/densenet121_base_s43/metrics_test.json`
  - `outputs/runs/densenet121_base_s44/metrics_test.json`
  - `outputs/runs/resnet50_base_s42/metrics_test.json`
  - `outputs/runs/resnet50_base_s43/metrics_test.json`
  - `outputs/runs/resnet50_base_s44/metrics_test.json`
  - `outputs/runs/efficientnet_b0_base_s42/metrics_test.json`
  - `outputs/runs/efficientnet_b0_base_s43/metrics_test.json`
  - `outputs/runs/efficientnet_b0_base_s44/metrics_test.json`
  - `outputs/results/ensemble_test.json`
- **Deviation — temperature.json overwrite incident:**
  The test run unconditionally refitted and overwrote all 9 `temperature.json` files,
  dropping the `ece_before_temperature`, `ece_after_temperature`, and `ece_in_sample_note`
  fields. User restored the files from git. T values were unchanged (verified numerically
  to 1e-10 for all 9 models). Fix: `evaluate_tag()` now reuses an existing `temperature.json`
  instead of always refitting. Applied in the commit following `1807f23`.
- **Test set evaluated exactly once. No re-runs permitted.**

