# Final Candidates for Phase 5 Test-Set Evaluation

> **Frozen at commit `0cdc0dd` on 2026-11-06T16:53 IST.**  
> This list must not change after any test-set evaluation has begun.  
> The test set is evaluated **once per final model, never during development.**

---

## Primary candidates

| # | Run tag(s) | Checkpoint path(s) | Git commit trained | Description |
|---|------------|--------------------|--------------------|-------------|
| 1a | `densenet121_base_s42` | `outputs/runs/densenet121_base_s42/best.pt` | `6ce570b` | DN121, plain CE, seed 42; best epoch 14 |
| 1b | `densenet121_base_s43` | `outputs/runs/densenet121_base_s43/best.pt` | `6ce570b` | DN121, plain CE, seed 43; best epoch 12 |
| 1c | `densenet121_base_s44` | `outputs/runs/densenet121_base_s44/best.pt` | `6ce570b` | DN121, plain CE, seed 44; best epoch 19 |
| 2  | `ensemble_s42s43s44`  | Average of 1a + 1b + 1c logits (no separate checkpoint) | `6ce570b` | Softmax-avg ensemble; val macro-F1=0.6966, val QWK=0.8109 |

**Primary reporting:** mean ± std (ddof=1) over seeds 42+43+44 for candidate #1; single evaluation for candidate #2.

---

## Secondary candidates (Phase 3 comparison only)

> Evaluated for the model comparison table in `docs/results.md`.  
> No tuning decisions use their test results.

| # | Run tag(s) | Checkpoint path(s) | Git commit | Description |
|---|------------|--------------------|--------------------|-------------|
| S1a–c | `resnet50_base_s42/43/44` | `outputs/runs/resnet50_base_s4{2,3,4}/best.pt` | `6ce570b` | ResNet-50 baseline, 3 seeds |
| S2a–c | `efficientnet_b0_base_s42/43/44` | `outputs/runs/efficientnet_b0_base_s4{2,3,4}/best.pt` | `6ce570b` | EfficientNet-B0 baseline, 3 seeds |

---

## Dropped candidates

| Candidate | Reason |
|-----------|--------|
| CORN (s42+s43) | Not adopted: mean val macro-F1=0.7001 < threshold 0.7047; s43 marginally worse (−0.0008 pp) |
| WCE, focal, wsampler | Not adopted: all failed Phase 4 decision rule |
| CLAHE | Not adopted: hurt both seeds (Phase 1 check) |

---

## Checkpoint integrity

Before test evaluation, `evaluate_test.py` records SHA-256 hashes of each
`best.pt` file and the current git commit. These are saved in
`outputs/runs/<tag>/metrics_test.json` and cannot be overwritten without `--force`.

---

## Phase 5 protocol

See [`docs/phase5_protocol.md`](phase5_protocol.md) for the full protocol including:
- Temperature scaling procedure (val-only, single models and ensemble)
- Early-OA metric definitions (KL0 vs KL1; KL≤1 vs KL≥2)
- Bootstrap CI method (patient-level resampling, 10,000 resamples, seed 42)
- Full metric list and output file layout

---

> **Reminder:** This is a research prototype. Results on this cohort do not
> constitute clinical validation. See `docs/limitations.md`.
