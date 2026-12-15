# Knee Osteoarthritis Detection

**Research prototype for grading Knee X-Rays (Kellgren-Lawrence grades 0-4). NOT a diagnostic tool.**

**Team Project**
Team members: [Names]

This repository contains the backend API and simple web frontend for evaluating knee X-ray images for Osteoarthritis (OA) severity. 
It utilizes a 3-seed logit ensemble of `DenseNet-121` models, providing calibrated class probabilities and explanatory Grad-CAM visualizations.

## Headline Results
Based on the `metrics_test.json` and `ensemble_test.json` evaluation reports:
- **Primary Test Set:** `Macro-F1 ~0.71`, `Quadratic Weighted Kappa (QWK) ~0.85`
- **External Dataset (Gornale & Patravali 2020):** `Macro-F1 ~0.29-0.34`, `QWK ~0.41-0.60`

*See `docs/results.md` and `docs/external_results.md` for full evaluation tables and methodology.*

## Known Limitations
- **Single-Knee Crops:** The model strictly expects square-cropped, single-knee X-rays (like the OAI dataset). It is not validated on full bilateral radiographs or wide-strip geometries.
- **External Generalization:** Performance dropped substantially on an independent dataset (macro-F1 ~0.31 vs ~0.71 on the native test set), largely due to domain shift and image geometry.
- **Adversarial Vulnerability:** The CNN ensemble is highly vulnerable to adversarial noise. Offline testing demonstrated accuracy dropping to `0.0%` within 10 PGD steps (`eps=1/255`), as documented in `docs/security_report.md`.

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
