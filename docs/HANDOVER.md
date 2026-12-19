# Knee osteoarthritis grading handover

**Research prototype, not a diagnostic tool.** The demo expects a cropped X-ray of one knee. A heatmap cannot establish diagnostic validity.

## Current implementation

FastAPI serves static HTML and JavaScript. The PyTorch and timm service averages logits from the frozen DenseNet-121 models for seeds 42, 43 and 44. It applies the validation temperature in `outputs/results/ensemble_temperature.json`. The Grad-CAM overlay comes from seed 42 at `features.norm5`. The displayed grade comes from the ensemble.

Use the startup instructions in [README.md](../README.md). The local demo checks the API key outside development mode, limits requests and validates image uploads. See [API_CONTRACT.md](API_CONTRACT.md) for response fields.

## Verification and corrections on 2026-12-19

- **Local tests.** At `bdb2e07`, `python -m pytest -p no:cacheprovider` reported 121 passed and 4 warnings with the local data and checkpoints. The DenseNet-121 seed 42 validation regression passed. The warnings concern FastAPI startup events and a single-label metric test.
- **Fresh clone.** The earlier claim about the pass count in a fresh clone was stale. At `bdb2e07`, `python -m pytest -p no:cacheprovider -rs` with the original project virtual environment reported 91 passed, 30 skipped and 4 warnings. No tests failed or errored. Data and checkpoints were absent, so the dependent tests skipped, including the validation regression. This checked the checkout with existing dependencies. A fresh dependency installation was not tested.
- **Startup without checkpoints.** Uvicorn exited with code 3 and included `SystemExit: model checkpoints missing, see README section Not Included` in a traceback.
- **Live API.** On loopback, `GET /` returned HTTP 200 with `Cache-Control: no-store, max-age=0`, `img-src 'self' data: blob:` and `script-src 'self'`. Inline styles remain allowed. An authenticated `POST /predict` on one validation image returned HTTP 200. Its keys matched the API contract. Pillow verified and decoded the PNG. These checks do not cover browser rendering.
- **Model factory.** Commit `e33818c` moved the class definition but left executable code before the function docstring. Commit `bdb2e07` restored `create_model.__doc__` without changing the model selection logic.

### Scratch CNN recipe

Compared `outputs/runs/scratch_cnn_nofreeze_s42/` and `outputs/runs/densenet121_base_s42/` using their saved `config.yaml`, `log.txt` and `metrics.json`, plus the training code at the recorded commits `221e39e` and `6ce570b`.

Both used plain cross-entropy, no weighted sampler, batch size 32, AdamW with initial learning rate 0.0001 and weight decay 0.01, cosine scheduling, a 30-epoch limit and AMP. Both logs record early stopping after 7 epochs without improvement in validation macro-F1.

The scratch configuration supplied `training.patience: 10`, `training.use_amp` and `training.loss`. The code reads `training.early_stopping_patience`, `training.amp` and `loss.name`. Their defaults explain the observed settings. The scratch network trained all layers from the start. DenseNet froze its backbone for 3 epochs, then restarted the optimizer and cosine scheduler at unfreezing. The learning-rate schedules therefore differed.

**Correction.** The earlier wording implied that the scratch CNN predicted only the majority class. In `outputs/runs/scratch_cnn_nofreeze_s42/metrics.json`, validation recall was positive for KL 0, 2 and 3 and zero for KL 1 and 4. The cause of the limited performance is undetermined.

## Frozen evidence and remaining limitations

- Keep [candidate hashes](final_candidates.md), [main evaluation](phase5_protocol.md), [external protocol](external_protocol.md) and saved outputs unchanged. Do not rerun evaluations. For corrected external results use `outputs/results/external/protocol_candidates/`. The earlier mixture in `all_candidates/` is a documented deviation.
- Offline robustness results are in `outputs/results/robustness/`. Interpret them within the validation subset and attack settings described in [security_report.md](security_report.md).
- The team handles clinician review. Keep completed rating sheets out of Git. The demo has no automatic knee cropping. Docker and automated browser rendering were not verified in this check.
