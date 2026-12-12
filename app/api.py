import os
import time
import base64
from fastapi import FastAPI, HTTPException, UploadFile, File, Header, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from collections import defaultdict
from PIL import Image
import io

from app.predict_service import predict

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Custom middleware for security headers
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline';"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response

# Rate limiting: 10 requests per minute per IP
class RateLimiter:
    def __init__(self, limit=10, window=60):
        self.limit = limit
        self.window = window
        self.requests = defaultdict(list)
        
    def check(self, ip: str) -> bool:
        now = time.time()
        # Clean up old requests
        self.requests[ip] = [t for t in self.requests[ip] if now - t < self.window]
        if len(self.requests[ip]) >= self.limit:
            return False
        self.requests[ip].append(now)
        return True

rate_limiter = RateLimiter(limit=10, window=60)

API_KEY = os.environ.get("OA_API_KEY", "")
IS_DEV = os.environ.get("OA_DEV", "0") == "1"

# In production we might raise, but during import for testing we defer this check
# Or we just let the API run in disabled mode if neither is present (handled at verify step)

def verify_api_key(x_api_key: str):
    if IS_DEV:
        return
    if not API_KEY:
        raise HTTPException(status_code=500, detail="Server misconfiguration: OA_API_KEY is missing")
    if not x_api_key:
        raise HTTPException(status_code=401, detail="Missing API Key")
    # Constant time compare
    import hmac
    if not hmac.compare_digest(x_api_key.encode("utf-8"), API_KEY.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid API Key")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict_endpoint(request: Request, file: UploadFile = File(...), x_api_key: str = Header(None)):
    verify_api_key(x_api_key)
    
    # Rate limit check
    client_ip = request.client.host if request.client else "unknown"
    if not rate_limiter.check(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Prototype limit is 10 req/min.")
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Unsupported Media Type: Must be an image")
        
    # Read chunk by chunk up to 5 MB
    MAX_SIZE = 5 * 1024 * 1024
    content = b""
    while chunk := await file.read(8192):
        content += chunk
        if len(content) > MAX_SIZE:
            raise HTTPException(status_code=413, detail="Payload Too Large: Exceeds 5 MB limit")
            
    if not content:
        raise HTTPException(status_code=400, detail="Bad Request: Empty file")
        
    # Decode checks
    try:
        pil_img = Image.open(io.BytesIO(content))
        if pil_img.format not in ("PNG", "JPEG"):
            raise HTTPException(status_code=415, detail="Unsupported Media Type: Only PNG and JPEG are allowed")
            
        # Decompression bomb protection (e.g., 4000x4000 limit)
        if pil_img.width > 4000 or pil_img.height > 4000:
            raise HTTPException(status_code=400, detail="Bad Request: Image dimensions too large")
            
        if getattr(pil_img, "is_animated", False):
            raise HTTPException(status_code=400, detail="Bad Request: Multi-frame images not allowed")
            
        pil_img.verify()  # verify integrity
        # Reset and load actual data
        pil_img = Image.open(io.BytesIO(content))
        pil_img.load()
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Bad Request: Invalid or corrupt image format")
        
    try:
        result = predict(content)
        return result
    except Exception as e:
        print(f"Internal error processing request: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error: Generic processing error")

@app.get("/")
def index():
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Knee OA Detection</title>
        <style>
            body { font-family: sans-serif; margin: 20px auto; max-width: 800px; line-height: 1.6; }
            .banner { background-color: #ffcc00; color: #000; padding: 10px; font-weight: bold; text-align: center; border-radius: 4px; margin-bottom: 20px; }
            .disclaimer { font-size: 0.9em; color: #555; background: #eee; padding: 10px; border-left: 4px solid #ccc; margin-bottom: 20px;}
            .card { border: 1px solid #ddd; padding: 20px; border-radius: 4px; margin-bottom: 20px; }
            #preview { max-width: 100%; max-height: 300px; display: none; margin-top: 10px;}
            #heatmap { max-width: 100%; max-height: 300px; margin-top: 10px;}
            #loading { display: none; color: #0066cc; font-weight: bold; }
            #error { display: none; color: red; font-weight: bold; }
            #result { display: none; }
            .bar-container { background: #eee; border-radius: 3px; margin: 5px 0; width: 100%; }
            .bar { background: #0066cc; height: 20px; border-radius: 3px; color: white; text-align: right; padding-right: 5px; font-size: 0.8em; line-height: 20px; white-space: nowrap; overflow: hidden; }
        </style>
    </head>
    <body>
        <div class="banner">Research prototype, not a diagnostic tool</div>
        <div class="disclaimer">
            The model expects a cropped single-knee X-ray. It is not validated on full radiographs or wide strips. Performance dropped substantially on an independent dataset (macro-F1 ~0.27-0.31 vs ~0.64-0.69 on test). Heatmaps are supportive, not proof.
        </div>
        
        <div class="card">
            <h3>Upload Image (PNG/JPG, Max 5MB)</h3>
            <input type="file" id="fileInput" accept="image/png, image/jpeg" />
            <br/>
            <label>API Key (if required): <input type="password" id="apiKey" /></label>
            <br/><br/>
            <button id="submitBtn">Analyze</button>
            <br/>
            <img id="preview" />
        </div>
        
        <div id="loading">Processing... This may take up to 25 seconds on CPU.</div>
        <div id="error"></div>
        
        <div class="card" id="result">
            <h3 id="predGrade"></h3>
            <div id="warnings" style="color: darkorange; font-weight: bold;"></div>
            <h4>Probabilities</h4>
            <div id="probBars"></div>
            <h4>Grad-CAM (PRIMARY features.norm5, seed 42)</h4>
            <img id="heatmap" />
        </div>

        <script>
            const fileInput = document.getElementById('fileInput');
            const submitBtn = document.getElementById('submitBtn');
            const apiKeyInput = document.getElementById('apiKey');
            const preview = document.getElementById('preview');
            const loading = document.getElementById('loading');
            const errorDiv = document.getElementById('error');
            const resultDiv = document.getElementById('result');
            const predGrade = document.getElementById('predGrade');
            const warnings = document.getElementById('warnings');
            const probBars = document.getElementById('probBars');
            const heatmap = document.getElementById('heatmap');

            fileInput.addEventListener('change', () => {
                const file = fileInput.files[0];
                if (file) {
                    preview.src = URL.createObjectURL(file);
                    preview.style.display = 'block';
                }
            });

            submitBtn.addEventListener('click', async () => {
                const file = fileInput.files[0];
                if (!file) {
                    showError("Please select a file.");
                    return;
                }
                
                errorDiv.style.display = 'none';
                resultDiv.style.display = 'none';
                loading.style.display = 'block';
                submitBtn.disabled = true;

                const formData = new FormData();
                formData.append("file", file);

                try {
                    const response = await fetch("/predict", {
                        method: "POST",
                        headers: {
                            "X-API-Key": apiKeyInput.value
                        },
                        body: formData
                    });

                    if (!response.ok) {
                        const err = await response.json();
                        throw new Error(err.detail || HTTP Error );
                    }

                    const data = await response.json();
                    
                    predGrade.innerText = data.label;
                    
                    warnings.innerText = "";
                    if (data.warnings && data.warnings.length > 0) {
                        warnings.innerText = data.warnings.join("\\n");
                    }
                    
                    probBars.innerHTML = "";
                    for (let i=0; i<5; i++) {
                        const key = KL;
                        const val = data.probabilities[key];
                        const pct = Math.round(val * 100);
                        
                        const row = document.createElement("div");
                        row.innerText = ${key}: ;
                        const container = document.createElement("div");
                        container.className = "bar-container";
                        const bar = document.createElement("div");
                        bar.className = "bar";
                        bar.style.width = Math.max(pct, 1) + "%";
                        bar.innerText = pct + "%";
                        container.appendChild(bar);
                        row.appendChild(container);
                        probBars.appendChild(row);
                    }
                    
                    heatmap.src = "data:image/png;base64," + data.gradcam_base64;
                    resultDiv.style.display = 'block';
                    
                } catch (e) {
                    showError(e.message);
                } finally {
                    loading.style.display = 'none';
                    submitBtn.disabled = false;
                }
            });

            function showError(msg) {
                errorDiv.innerText = msg;
                errorDiv.style.display = 'block';
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)
