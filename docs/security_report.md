@
# Security Report

This document outlines the security measures implemented in the app/api.py FastAPI backend.

## Measures Implemented

1.  **API Key Authentication:**
    -   API Key is expected in the X-API-Key HTTP header.
    -   Read from the OA_API_KEY environment variable.
    -   Compared using hmac.compare_digest to prevent timing attacks.
    -   Refuses to start if the key is not set, unless the --dev mode flag (via OA_DEV=1) is active.

2.  **Rate Limiting:**
    -   Custom in-memory sliding window rate limiter implemented (10 requests per minute per IP address).
    -   **Limitation:** This is prototype-grade and in-memory only. It will reset if the server restarts and will not work correctly across multiple workers/load balancers without a centralized store (like Redis).

3.  **Upload Protection (Decompression Bomb & Corrupt Files):**
    -   Limits uploaded file chunks to a maximum total size of 5 MB. Enforced *during* reading (throws HTTP 413 Payload Too Large).
    -   File format is validated strictly by attempting to decode it using PIL.Image.open(). Simply renaming a .txt to .png will be rejected (HTTP 415).
    -   Permitted formats are explicitly constrained to PNG and JPEG.
    -   Images exceeding 4000x4000 pixels are rejected to protect against decompression bombs.
    -   Multi-frame animated files are explicitly rejected.
    -   pil_img.verify() is run to ensure file structural integrity before actual decoding takes place.

4.  **Privacy & Anonymity:**
    -   Uploaded bytes are loaded entirely into memory and then discarded immediately after prediction. Nothing is saved to disk.
    -   Internal stack traces and path names are explicitly caught and hidden from the client; generic 500 Internal Server Error strings are returned instead.

5.  **Security Headers & CORS:**
    -   CORS is restricted strictly to http://127.0.0.1:8000 and http://localhost:8000.
    -   A middleware injects:
        -   Content-Security-Policy: default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline';        -   X-Content-Type-Options: nosniff        -   X-Frame-Options: DENY
## Known Limitations & Accepted Risks
-   **No User Accounts:** There is no concept of users or roles. Anyone with the API key has full access.
-   **Local HTTP Only:** Built to be served locally. Should be placed behind an HTTPS reverse proxy (like NGINX/Caddy) if deployed remotely.
-   **Rate Limiter:** In-memory sliding window only; drops state on restart.
-   **Adversarial Vulnerability (Demonstrated Offline):**
    The models are highly vulnerable to adversarial noise. Offline tests using Fast Gradient Sign Method (FGSM) and Projected Gradient Descent (PGD) were performed end-to-end on both a single model (`DenseNet-121` seed 42) and the averaged-logit 3-seed ensemble.
    -   **Threat Model:** White-box attack directly on the normalized input tensor before it enters the network.
    -   **Epsilon Units Correction:** The attack `eps` (e.g., 1/255 = 0.0039) operates in the normalized tensor space. Because the ImageNet standard deviation used for normalization is ~0.226, an `eps` of 0.0039 in the tensor translates to roughly `0.0039 * 0.226 = 0.0009` in 0-1 pixel intensity, which is only about `0.22` out of 255 grey levels.
    -   **Sampling Rule:** The test uses a fixed subset of 200 images from the validation set (sampled via `numpy.random.default_rng(42).choice(200)`). The clean accuracy differs (60.5% for single vs 63.5% for ensemble) simply because the ensemble correctly predicted 127 of these 200 specific images, while the single model correctly predicted 121.
    -   **Results:** Even a nearly imperceptible perturbation (`eps=1/255` tensor = 0.22 grey levels) reduces both the single model and the ensemble's accuracy down to `0.0%` under PGD. The ensemble provides no defensive smoothing.

## Test/Attack Table

| Model | Attack | Eps (tensor) | Eps (pixel) | Approx. Grey Levels | Clean Acc | Adv Acc | Adv Macro-F1 | Changed Preds |
|---|---|---|---|---|---|---|---|---|
| DenseNet-121 (s42) | FGSM (1 step) | 0.0039 | 0.0009 | ~0.22/255 | 60.5% | 5.5% | 0.0468 | 67.5% |
| DenseNet-121 (s42) | PGD (10 steps, alpha=eps/2) | 0.0039 | 0.0009 | ~0.22/255 | 60.5% | 0.0% | 0.0000 | 76.5% |
| 3-Seed Ensemble | FGSM (1 step) | 0.0039 | 0.0009 | ~0.22/255 | 63.5% | 6.0% | 0.1272 | 66.5% |
| 3-Seed Ensemble | PGD (10 steps, alpha=eps/2) | 0.0039 | 0.0009 | ~0.22/255 | 63.5% | 0.0% | 0.0000 | 73.0% |
| DenseNet-121 (s42) | FGSM (1 step) | 0.0078 | 0.0018 | ~0.45/255 | 60.5% | 3.5% | 0.0328 | 73.0% |
| DenseNet-121 (s42) | PGD (10 steps, alpha=eps/2) | 0.0078 | 0.0018 | ~0.45/255 | 60.5% | 0.0% | 0.0000 | 77.5% |
| 3-Seed Ensemble | FGSM (1 step) | 0.0078 | 0.0018 | ~0.45/255 | 63.5% | 3.5% | 0.0719 | 71.5% |
| 3-Seed Ensemble | PGD (10 steps, alpha=eps/2) | 0.0078 | 0.0018 | ~0.45/255 | 63.5% | 0.0% | 0.0000 | 75.5% |
| DenseNet-121 (s42) | FGSM (1 step) | 0.0157 | 0.0035 | ~0.90/255 | 60.5% | 4.0% | 0.0638 | 74.0% |
| DenseNet-121 (s42) | PGD (10 steps, alpha=eps/2) | 0.0157 | 0.0035 | ~0.90/255 | 60.5% | 0.0% | 0.0000 | 79.0% |
| 3-Seed Ensemble | FGSM (1 step) | 0.0157 | 0.0035 | ~0.90/255 | 63.5% | 2.5% | 0.0229 | 73.5% |
| 3-Seed Ensemble | PGD (10 steps, alpha=eps/2) | 0.0157 | 0.0035 | ~0.90/255 | 63.5% | 0.0% | 0.0000 | 76.5% |
| DenseNet-121 (s42) | FGSM (1 step) | 0.0314 | 0.0071 | ~1.81/255 | 60.5% | 6.5% | 0.1007 | 73.5% |
| DenseNet-121 (s42) | PGD (10 steps, alpha=eps/2) | 0.0314 | 0.0071 | ~1.81/255 | 60.5% | 0.0% | 0.0000 | 80.0% |
| 3-Seed Ensemble | FGSM (1 step) | 0.0314 | 0.0071 | ~1.81/255 | 63.5% | 4.0% | 0.0326 | 73.0% |
| 3-Seed Ensemble | PGD (10 steps, alpha=eps/2) | 0.0314 | 0.0071 | ~1.81/255 | 63.5% | 0.0% | 0.0000 | 76.5% |
