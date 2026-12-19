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

@app.on_event("startup")
def startup_event():
    import sys
    from app.predict_service import RUNS_DIR, FROZEN_HASHES
    for tag in FROZEN_HASHES.keys():
        if not (RUNS_DIR / tag / "best.pt").exists():
            sys.exit("model checkpoints missing, see README section Not Included")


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
    response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self';"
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

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
# Subclass StaticFiles to set headers
class NoCacheStaticFiles(StaticFiles):
    def is_not_modified(self, response_headers, request_headers) -> bool:
        return False
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store, max-age=0"
        return response

app.mount("/static", NoCacheStaticFiles(directory="static"), name="static")

@app.get("/")
def index():
    return FileResponse("static/index.html", headers={"Cache-Control": "no-store, max-age=0"})
