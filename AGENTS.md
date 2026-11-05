# AGENTS.md: AI-Driven Knee Osteoarthritis Detection

You are a coding agent helping a final-year B.Tech CSE team build a knee X-ray osteoarthritis (OA) grading system. Read this whole file before doing anything. Work phase by phase and follow the rules in section 2.

## 1. Project goal

Build a research prototype that:
1. Classifies knee X-rays into Kellgren-Lawrence (KL) grades 0-4.
2. Reports early-OA performance separately: KL 0 vs 1, and KL 0/1 vs 2+.
3. Explains predictions with Grad-CAM (CNNs) or attention rollout (ViTs).
4. Is served through a FastAPI backend and a simple web demo.

**Intended role:** research prototype / decision-support aid. It is NOT a diagnostic tool. Every user-facing output must carry that disclaimer.

**Out of scope:** MRI, histopathology, proteomics, TMJ. Do not implement them.

**Stretch (only after the core is finished and the human approves):** ViT/Swin comparison, fusion with clinical variables (age, sex, BMI) if the dataset provides them.

## 2. Rules (non-negotiable)

1. **Never fabricate results.** Every number in a report or README must come from a logged run. If something wasn't run, say so.
2. **Never tune on the test set.** Hyperparameters and early stopping use the validation set only. The test set is evaluated once per final model.
3. **Check for patient-level leakage** before training. If patient IDs are not available, document that clearly in `docs/data_audit.md` and the final report.
4. **Reproducibility:** fix seeds, log configs, package versions, git commit hash and the best checkpoint for every run.
5. **No claims of clinical readiness.** Literature figures (DenseNet-121 AUC 85.67%, EfficientNetB5 about 78.18%, ViT about 88% KL accuracy) come from different datasets and tasks. Never present our results as directly comparable or "better".
6. **Data and licensing:** use only public, de-identified datasets. Record each dataset's source, license and label scheme in `docs/data_audit.md`. Do not commit raw data or credentials.
7. **Ask before:** downloading anything large, installing system-level packages, spending paid compute, or changing the scope.
8. **Be economical with agent usage.** The team's Antigravity plan has usage quotas that terminal and browser activity consume quickly. Do not poll logs in tight loops, do not re-run commands without a reason, do not open the browser unless needed, and batch related work into single steps. Prefer one well-planned command over many small ones.
9. **Stop at each checkpoint** (marked CHECKPOINT) and summarize what you did, what you found and what you propose next. Wait for human approval.

## 3. Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.10+ |
| Deep learning | PyTorch, `timm` |
| Preprocessing / augmentation | OpenCV (CLAHE), Albumentations |
| Data / metrics | NumPy, pandas, scikit-learn |
| Explainability | `pytorch-grad-cam` |
| Tracking | Weights & Biases (free academic plan; logs survive Colab disconnects) |
| Backend | FastAPI, model exported to ONNX or TorchScript |
| Frontend | Gradio, mounted on the FastAPI app (`gr.mount_gradio_app`); no React unless the human asks |
| Packaging | Docker; deploy to Hugging Face Spaces |
| Tooling | Git, `ruff`, `pytest`, `pre-commit` |

Pin dependencies in `requirements.txt` (or `pyproject.toml`).

## 4. Repository structure

```
oa-detection/
├── AGENTS.md
├── configs/              # YAML experiment configs (one per experiment)
├── data/                 # raw/, processed/ (gitignored)
├── docs/                 # task_definition.md, data_audit.md, results.md, limitations.md
├── notebooks/            # EDA, error analysis
├── src/
│   ├── datasets.py       # Dataset + transforms
│   ├── models.py         # timm model factory
│   ├── losses.py         # weighted CE, focal, ordinal (CORAL/CORN)
│   ├── train.py
│   ├── evaluate.py
│   ├── calibrate.py      # temperature scaling, ECE
│   └── explain.py        # Grad-CAM, attention rollout
├── app/                  # FastAPI backend + frontend
├── tests/
├── outputs/              # checkpoints, metrics JSON, figures (gitignored except small figures)
├── Dockerfile
└── README.md
```

## 5. Datasets

- **Primary:** Knee Osteoarthritis Severity Grading dataset (OAI-derived, about 9,800 cropped images, KL 0-4, pre-split train/val/test). Available on Kaggle and Mendeley Data. The human must supply Kaggle credentials (`~/.kaggle/kaggle.json`) or download it manually into `data/raw/`.
- **External test set:** a second public knee X-ray dataset with KL labels, used only for testing the primary-trained model. Verify license and label mapping first, then ask the human to confirm the choice.
- **Full OAI** (patient IDs, metadata, longitudinal) requires an access application. Do not attempt to obtain it. Note it in future work.

## 6. Phases

### Phase 0: Setup
- Create the repo structure, virtual environment, `requirements.txt`, `.gitignore`, pre-commit and a seed-setting utility.
- Write `docs/task_definition.md` (one page): target, labels, metrics, intended role, out-of-scope items.
- Create a base YAML config schema (model, lr, epochs, batch size, seed, image size, loss, augmentation).

**Done when:** `pytest` runs, the environment installs from scratch, and the task definition exists.

### Phase 1: Data audit and EDA
- Load the dataset and verify the split structure.
- Class distribution per split (plot saved to `outputs/figures/`), image size stats, grayscale/RGB check, duplicate detection (hash-based), corrupted files, and sample grids per grade.
- Check for cross-split duplicates and near-duplicates. Check whether patient IDs exist.
- Write `docs/data_audit.md` with findings and the leakage risk assessment.

**CHECKPOINT 1:** present the audit and ask the human to approve the data plan.

### Phase 2: Preprocessing and augmentation
- Pipeline: grayscale to 3-channel, CLAHE, resize (224×224; 384 for larger models), ImageNet normalization.
- Training augmentation only: rotation ±10°, small scale/translate, brightness/contrast jitter, horizontal flip. **No vertical flips, no heavy distortions.**
- Validation/test: deterministic preprocessing only.
- Add unit tests: output shapes, no augmentation on val/test, label integrity.
- Save a grid of augmented samples for visual inspection.

### Phase 3: Baselines
- Models via `timm` (pretrained): ResNet-50, DenseNet-121, EfficientNet-B0 (B3/B5 if compute allows).
- Setup: AdamW, lr 1e-4 with cosine decay, AMP, batch size 32, early stopping on validation **macro-F1**.
- Two-stage training: frozen backbone for a few epochs, then unfreeze.
- 3 seeds per model; report mean ± std. Save per-run metrics JSON and the best checkpoint.
- Plain cross-entropy first to establish the baseline.

**CHECKPOINT 2:** present the baseline table (accuracy, macro-F1, per-class recall) and the observed KL 0/1 behavior.

### Phase 4: Improvements
Run one change at a time and keep each as a separate config so results are ablations:
1. Class imbalance: weighted CE, focal loss, weighted sampler.
2. Ordinal modeling: CORAL/CORN or regression with thresholds (KL errors are not equally bad: 4 predicted as 1 is worse than 2 predicted as 3).
3. Modern architectures: ConvNeXt-Tiny, ViT-B/16 or Swin-T (stronger augmentation, longer training for ViTs).
4. Ensemble: average the logits of the top 2-3 models.
5. Optional: two-stage pipeline (OA vs normal, then grader).
6. Stretch (needs approval): fuse CNN embeddings with clinical features via a small MLP.

### Phase 5: Evaluation (test set, final models only)
- Accuracy, macro-F1, per-class precision/recall, confusion matrix, quadratic weighted kappa, MAE in grades, ±1-grade accuracy.
- One-vs-rest AUC; sensitivity and specificity for KL 0 vs 1 and KL 0/1 vs 2+.
- Bootstrap 95% confidence intervals.
- Calibration: reliability curve, ECE, temperature scaling (fit on validation only).
- External-dataset test with the final model.
- Error analysis: misclassified KL 0/1 images, written up in `docs/results.md` with figures.

**CHECKPOINT 3:** present the full results with caveats.

### Phase 6: Explainability
- Grad-CAM / Grad-CAM++ for CNNs, attention rollout for ViTs.
- Generate heatmaps for correct and incorrect cases per grade.
- Check whether attention falls on the joint space/osteophytes or on artifacts (borders, markers, text). Document findings.
- State clearly: heatmaps are supportive, not proof of diagnostic validity.

### Phase 7: Application
- FastAPI `POST /predict`: accepts an image, returns grade, class probabilities (calibrated), and a Grad-CAM overlay (base64 PNG). Add `GET /health`.
- Validate uploads (file type, size limit, decodable image). Do not store uploaded images.
- Frontend: upload, grade, probability bar chart, heatmap, and a prominent disclaimer ("Research prototype, not a diagnostic tool").
- Export the model to ONNX or TorchScript, check output parity against PyTorch, and measure CPU latency.
- Dockerfile and a Hugging Face Spaces deployment guide.
- Tests for the API (valid image, invalid file, oversized file).

### Phase 8: Clinician feedback (human-led, you prepare materials)
- Generate a review pack: 50-100 sampled model outputs (stratified by grade, including errors) with the image, prediction, heatmap and a rating sheet (CSV/Google-Form-ready).
- Draft the rubric: agreement with grade, heatmap clinical sensibility, usefulness (1-5 Likert scales plus comments).
- Write the analysis script: number of reviewers/cases, inter-rater agreement (Cohen's/Fleiss' kappa), summary statistics.
- Remind the human to check whether their institution needs ethics sign-off. Clinician ratings complement, and do not replace, the quantitative evaluation.

### Phase 9: Documentation
- `README.md`: setup, training, evaluation, running the app, results summary, limitations.
- `docs/limitations.md`: class imbalance, KL 0/1 ambiguity, single-cohort bias, KL as a ground-truth limit, no clinical validation.
- Draft report sections (methodology, results tables, ablations, limitations, future work) using only logged numbers.
- Optional: a short script for a demo video fallback.

## 7. Engineering conventions

- Type hints and docstrings on public functions. Format and lint with `ruff`.
- Config-driven: no hardcoded hyperparameters in scripts. `python -m src.train --config configs/<name>.yaml`.
- Small, focused commits with clear messages. Do not commit data, checkpoints or secrets.
- Write tests for dataset loading, transforms, metrics and the API.
- Prefer simple, readable code over clever abstractions. The students must be able to understand and explain every file.
- When something fails, report the real error and what you tried. Don't silently change the task.

## 8. Common pitfalls to guard against

- **Data leakage:** split by patient where IDs exist. Check for duplicates across splits.
- **Accuracy trap:** a model that ignores KL 1 can still score well. Always check per-class recall and macro-F1.
- **Overstating results:** high accuracy on one cohort is not clinical readiness.
- **Scope creep:** a rigorous knee X-ray pipeline beats a shallow attempt at every modality.
- **ViT on small data:** needs stronger augmentation and more epochs, and may still underperform CNNs.

## 9. Minimum viable outcome (fallback if time runs short)

ResNet-50 / DenseNet-121 / EfficientNet comparison with class-weighted loss, full per-class evaluation, Grad-CAM, a simple Gradio/Streamlit demo and an honest limitations section.

## 10. Decisions already made by the team

- **Dataset access:** the team will provide Kaggle credentials. Never ask for them in chat and never write them to a file in the repo. Read them from environment variables (`KAGGLE_USERNAME`, `KAGGLE_KEY`) and ask the human how they will be supplied on the Colab VM.
- **Compute:** Google Colab free tier (T4 only, zero compute units), driven from Antigravity through the Colab CLI. See section 11.
- **Tracker:** Weights & Biases. Read the key from the `WANDB_API_KEY` environment variable. Never hardcode it.
- **Frontend:** Gradio mounted on FastAPI, deployed to Hugging Face Spaces.
- **Clinician review (Phase 8):** run by the team, with 1-3 doctors, using the review pack you generate.
- **Still needs human approval:** each CHECKPOINT, the external test dataset choice, and any stretch goal.

## 11. Colab workflow (Google Colab CLI, used from Antigravity)

The team runs Antigravity and uses the **Google Colab CLI** so you can run training on a Colab GPU directly from the terminal.

**First step:** check that the CLI is installed (`colab --help`). If it is not, tell the human and propose the install command from the official repo (https://github.com/googlecolab/google-colab-cli). Read the repo README and its `COLAB_SKILL.md` for the current commands before using it. Do not rely on memory, because the commands may change. The human must complete `colab auth` in the browser once.

**Typical flow** (confirm exact syntax from the README):
1. Develop and smoke-test locally (CPU, a few batches on a tiny subset).
2. Provision a GPU session: `colab new -s oa --gpu T4`. The team has **zero Colab compute units** (free tier only), so use the free T4 and nothing else. Do not request L4, A100, H100 or G4. This project (about 10k images, ResNet/DenseNet/EfficientNet) does not need them. If the T4 is unavailable, report it and wait or retry later rather than looping.
3. Install dependencies on the VM: `colab install -s oa -r requirements.txt`.
4. Get the dataset onto the VM (Kaggle API on the VM, or upload a small subset). Never write credentials into repo files. Check the skill file for how to pass environment variables securely, and ask the human if unclear.
5. Run training: `colab exec` / `colab run` with the training script and a config.
6. Download results (`colab download`): checkpoints, metrics JSON, logs, and the replayable notebook log into `outputs/`.
7. Stop the session (`colab stop`) when finished so no quota is wasted.

**Constraints (free tier):**
- A T4 is available only when Colab has capacity, and sessions can disconnect or time out. Support `--resume`, save a checkpoint every epoch, and **download artifacts after every run**. Do not assume the VM's disk persists.
- Keep each run to roughly 1-2 hours and split longer experiments into resumable runs.
- Use AMP and a modest batch size to fit T4 memory.
- Free-tier GPU time is limited and not guaranteed. Always run `colab stop` after a run, never leave sessions idle, and run the smoke test before every full run.
- Add a `--smoke-test` flag to `train.py` (2 batches, 1 epoch) and run it on the VM before any full run.
- If `colab new --gpu T4` fails (no capacity or entitlement), report it, do not retry in a loop, and fall back to the browser notebook workflow: create `notebooks/colab_train.ipynb` that clones the repo, installs requirements, and runs `python -m src.train --config ...`.
- Log runs to Weights & Biases so results survive session loss.
- Never invent numbers. Report only logged results from completed runs.
