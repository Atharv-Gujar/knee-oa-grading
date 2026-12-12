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
-   **Adversarial Vulnerability:** CNNs are generally vulnerable to adversarial perturbations (e.g. FGSM/PGD). A deliberate adversarial noise attack on the image payload can shift the predicted grade.
@
