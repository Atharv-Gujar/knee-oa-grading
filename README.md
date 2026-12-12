@
# Knee Osteoarthritis Detection

Research prototype for grading Knee X-Rays (Kellgren-Lawrence grades 0-4).

## Web App (FastAPI)

To run the local FastAPI backend and web frontend:

\\\bash
# 1. Set your secret API key (required to access the /predict endpoint)
$env:OA_API_KEY=mysecretkey

# 2. Run the server (bound to 127.0.0.1 by default)
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
\\\
Access the frontend via http://127.0.0.1:8000/
@
n## Docker Deploymentnn\\\bashndocker build -t oa-detection .ndocker run -p 8000:8000 -e OA_API_KEY="mysecretkey" oa-detectionn\\\`n
