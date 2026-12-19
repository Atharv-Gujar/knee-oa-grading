# Knee Osteoarthritis Detection

**Research prototype for grading Knee X-Rays (Kellgren-Lawrence grades 0-4). NOT a diagnostic tool.**

**Team Project**
Team members: [paste names]

**Licence:** not yet decided; all rights reserved until a licence file is added.

This repository contains the backend API and simple web frontend for evaluating knee X-ray images for Osteoarthritis (OA) severity. 
It utilizes a 3-seed logit ensemble of `DenseNet-121` models, providing calibrated class probabilities and explanatory Grad-CAM visualizations.

## Headline Results
Based on the saved evaluation reports:
- **Primary Test Set:** Single `DenseNet-121` Macro-F1 mean of 3 seeds: **0.6944** (from `metrics_test.json`). 3-seed `DenseNet-121` Ensemble Macro-F1: **0.7095** (from `ensemble_test.json`).
- **External Dataset (Gornale & Patravali 2020):** Range across the 10 declared candidates (from `outputs/results/external/protocol_candidates/`):
    - **PRIMARY set (pad-black):** Macro-F1 **0.2604 - 0.3314**, QWK **0.3172 - 0.4620**
    - **SA-2 set (centre crop):** Macro-F1 **0.2819 - 0.3529**, QWK **0.5051 - 0.6353**

*See `outputs/results/test_tables.md` and `docs/external_results.md` for full evaluation tables and methodology.*

## Known Limitations
- **Flawed Scratch CNN Baseline:** The initial from-scratch CNN baseline was flawed because reeze_epochs was accidentally applied to the randomly initialized network. This has been corrected in a subsequent run. However, even the corrected baseline (this small CNN with this recipe) did not learn beyond the majority class; the cause was not diagnosed (capacity, optimisation recipe, early stopping on a flat macro-F1 plateau, or lack of pretraining).
- **Single-Knee Crops:** The model strictly expects square-cropped, single-knee X-rays (like the OAI dataset). It is not validated on full bilateral radiographs or wide-strip geometries.
- **External Generalization:** Performance dropped substantially on an independent dataset (macro-F1 ~0.31 vs ~0.71 on the native test set), largely due to domain shift and image geometry.
- **Adversarial Vulnerability:** The CNN models (both single and ensemble) are highly vulnerable to adversarial noise. Offline testing demonstrated accuracy dropping to `0.0%` within 10 PGD steps using a virtually imperceptible tensor `eps=1/255` (approx 0.22/255 grey levels). See `docs/security_report.md`.
- **Docker Deployment:** Dockerfile provided, not built or tested (Docker not installed).

## Not Included in this Repository
- **Datasets:** This repo does not contain the raw OAI or Gornale & Patravali images. No dataset images are redistributed except figures and sample grids with attribution.
    - *OAI dataset:* Chen dataset. Available on Kaggle ("Knee Osteoarthritis Severity Grading dataset") and Mendeley Data (DOI 10.17632/56rmx5bjcr.1).
    - *External dataset:* Gornale and Patravali 2020, CC BY 4.0, DOI 10.17632/t9ndx37v5h.1.
- **Model Checkpoints:** The final `.pt` weights for the `DenseNet-121` checkpoints are excluded due to size constraints. The application **cannot run** without these checkpoints placed in `outputs/runs/<tag>/best.pt`. You can verify their integrity against the SHA-256 hashes listed in `docs/final_candidates.md`.
- **Clinician Ratings:** Completed doctor rating sheets from the review pack are strictly ignored by git to protect privacy.

## Project Structure
- `app/`: FastAPI backend (`api.py`) and prediction inference logic (`predict_service.py`).
- `configs/`: YAML experiment configurations.
- `docs/`: Technical reports, API contracts, audits, and handover logs.
- `scripts/`: Tools for making review packs, generating gradcams, and evaluating robustness.
- `src/`: Core PyTorch logic (`datasets.py`, `models.py`, `losses.py`, `explain.py`).
- `static/`: HTML and Javascript frontend.

## Installation & Running

1. Initialize your environment:
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2. Set your API Key (required placeholder to access endpoints):
```bash
$env:OA_API_KEY="<placeholder>"
```

3. Run the local backend server:
```bash
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```
Access the frontend page at `http://127.0.0.1:8000/`.

## Docker Deployment
```bash
docker build -t oa-detection .
docker run -p 8000:8000 -e OA_API_KEY="<placeholder>" oa-detection
```
