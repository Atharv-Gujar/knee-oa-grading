# Project Handover Document

## Final State
- The Knee OA Detection API is fully functional, using FastAPI and serving a fixed HTML/JS frontend.
- The machine learning prototype uses a frozen DenseNet-121 3-seed logit ensemble.
- A from-scratch CNN baseline was evaluated (without layer freezing) but failed to learn beyond the majority class.
- The pipeline was verified entirely offline with respect to adversarial robustness, confirming a 0.0% accuracy under a standard PGD attack.
- The git history is clean of large matrix files, generated Grad-CAM images, and review pack PDFs.

## What is Done
- **Backend/Frontend**: FastAPI secured with API key and rate limits, coupled with a lightweight vanilla JS frontend.
- **Model Evaluation**: Ensemble metrics (macro-F1 ~0.709) and from-scratch CNN baseline properly recorded. 
- **Security Audit**: PGD and FGSM robustness metrics computed on the ensemble and fully documented.
- **Tests**: 117 tests passing cleanly in a fresh clone (skipping gracefully if checkpoints/data are missing).
- **Packaging**: Dockerfile provided for streamlined deployment.

## What is Open
- **Doctor Review**: The review pack is generated but has not yet been reviewed by clinical experts.
- **Knee Detection**: Automated bounding box cropping (knee detection) is not built; the pipeline currently expects pre-cropped inputs.
- **Docker**: The Dockerfile is untested since Docker was not installed on the local host machine.
- **Web UI Test**: The web page itself is not covered by an automated browser test (e.g., Selenium/Playwright).
- **From-Scratch Baseline**: The specific cause of the from-scratch baseline failure was undiagnosed (whether due to capacity, optimization recipe, early stopping, or lack of pretraining).
