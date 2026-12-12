# Handover Notesnn## Staten- Final evaluations frozen. Commit 77daa48 is HEAD.n- PENDING items 1 and 2 (footnote fixes, SA-1 I;16 reconciliation) were already completed by prior agents.n- PENDING item 3 (Grad-CAM) is uncommitted and waiting. Modified src/explain.py; untracked scripts/make_gradcam.py, tests/test_explain.py, docs/gradcam_notes.md.n- PENDING item 4 (Demo App) is untouched.n- Stray files: install-v2.sh (scratch_layer.py was not found).nn## Decisions & Open Itemsn- Proceed with Grad-CAM review and run as per PENDING item 3 next (awaiting user approval).n- Do not run Demo app setup until Grad-CAM is finished and explicitly approved.n
n## Architecture Deviation (Part 1)n- The original synopsis mentioned Flask and Flutter for the backend and frontend.n- **Deviation:** The project is now entirely web-based using FastAPI as the backend and a plain HTML/CSS/JS page served by FastAPI as the frontend. No Flutter or Flask will be used.n
n## Part 3 Completedn- Offline Adversarial robustness tested. Results saved to outputs/results/robustness/robustness.json. Model is highly vulnerable to PGD/FGSM.n- Security report finalized.n- Dockerfile and README setup complete.n

## Part 1 Review Pack Ratings
- Ratings returned by doctors may contain names. To maintain privacy, DO NOT commit them to git.
- Store the completed CSVs in outputs/review_pack/completed/ which is gitignored via the !outputs/review_pack/*.csv tracking rule exception (all *.csv are kept out of git unless explicitly added).
- Verify tracking status using git check-ignore -v <path> before copying files.
