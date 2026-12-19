import base64
import io
from PIL import Image
from fastapi.testclient import TestClient
import pytest
from app.api import app

# For testing without env vars
import app.api as api
api.IS_DEV = True 

client = TestClient(app)

def create_test_image(size=(224, 224), format="PNG"):
    img = Image.new("RGB", size, color="white")
    buf = io.BytesIO()
    img.save(buf, format=format)
    buf.seek(0)
    return buf.read()

def test_health():
    res = client.get("/health")
    assert res.status_code == 200

def test_predict_returns_valid_heatmap_png() -> None:
    """Exercise the real prediction service and fully decode its overlay."""
    from app.predict_service import FROZEN_HASHES, RUNS_DIR

    for tag in FROZEN_HASHES:
        if not (RUNS_DIR / tag / "best.pt").is_file():
            pytest.skip(f"Missing model checkpoint for {tag}")

    res = client.post("/predict", files={"file": ("test.png", create_test_image(), "image/png")})
    assert res.status_code == 200
    payload = res.json()
    assert set(payload) == {
        "grade", "label", "probabilities", "gradcam_base64", "warnings",
        "disclaimer", "model_info", "temperature", "gradcam_layer",
    }
    decoded = base64.b64decode(payload["gradcam_base64"], validate=True)
    with Image.open(io.BytesIO(decoded)) as image:
        assert image.format == "PNG"
        image.verify()
    # Pillow requires reopening the file after verify() to decode the pixels.
    with Image.open(io.BytesIO(decoded)) as image:
        image.load()

def test_empty_file():
    res = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    assert res.status_code == 400
    assert "Empty" in res.json()["detail"]

def test_text_file_renamed():
    res = client.post("/predict", files={"file": ("fake.png", b"hello world", "image/png")})
    assert res.status_code == 400
    assert "Invalid or corrupt" in res.json()["detail"]

def test_corrupt_png():
    img_bytes = create_test_image()
    corrupt = img_bytes[:10] + b"garbage" + img_bytes[20:]
    res = client.post("/predict", files={"file": ("corrupt.png", corrupt, "image/png")})
    assert res.status_code == 400
    assert "Invalid or corrupt" in res.json()["detail"]

def test_over_5mb():
    huge_bytes = b"0" * (5 * 1024 * 1024 + 10)
    res = client.post("/predict", files={"file": ("huge.png", huge_bytes, "image/png")})
    assert res.status_code == 413

def test_huge_pixel_dimensions():
    # This creates a tiny file by size but huge by pixels, testing the decompression bomb check
    img_bytes = create_test_image(size=(5000, 5000))
    res = client.post("/predict", files={"file": ("bomb.png", img_bytes, "image/png")})
    assert res.status_code == 400
    assert "dimensions too large" in res.json()["detail"]

def test_wrong_field_name():
    img_bytes = create_test_image()
    res = client.post("/predict", files={"wrong_name": ("test.png", img_bytes, "image/png")})
    assert res.status_code == 422 # FastAPI built-in validation error for missing 'file'

def test_rate_limit():
    api.rate_limiter.requests.clear()
    img_bytes = create_test_image()
    # 10 allowed
    for _ in range(10):
        # We don't want to actually run the Heavy predict() 10 times in testing,
        # so let's hit a fast fail path like empty file to just test the rate limiter middleware
        res = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
        assert res.status_code == 400 
    
    # 11th should be 429
    res = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    assert res.status_code == 429
    assert "Rate limit exceeded" in res.json()["detail"]

def test_api_key_enforcement():
    api.IS_DEV = False
    api.API_KEY = "supersecret"
    
    # Missing key
    res = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    assert res.status_code == 401
    
    # Wrong key
    res = client.post("/predict", headers={"X-API-Key": "wrong"}, files={"file": ("empty.png", b"", "image/png")})
    assert res.status_code == 401
    
    # Right key (should pass to the next stage which is rate limit or empty file check)
    api.rate_limiter.requests.clear()
    res = client.post("/predict", headers={"X-API-Key": "supersecret"}, files={"file": ("empty.png", b"", "image/png")})
    assert res.status_code == 400
    
    # Reset for other tests if any
    api.IS_DEV = True


def test_js_syntax():
    import subprocess
    from pathlib import Path
    js_path = Path(__file__).resolve().parent.parent / "static" / "app.js"
    # Ensure node is available; if not, skip or fail.
    # The prompt says "Add this as a test, so a syntax error fails pytest."
    try:
        res = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        pytest.fail(f"JS syntax check failed: {e.stderr}")
    except FileNotFoundError:
        pytest.fail("node is not installed or not in PATH")


def test_missing_checkpoints_exit(monkeypatch):
    from app import predict_service
    # Clear models if any
    predict_service.models.clear()
    
    # Fake FROZEN_HASHES so it looks for a dummy
    monkeypatch.setattr(predict_service, 'FROZEN_HASHES', {'dummy_tag_not_exist': 'dummyhash'})
    
    import pytest
    with pytest.raises(SystemExit) as excinfo:
        predict_service.init_models()
    
    assert str(excinfo.value) == "model checkpoints missing, see README section Not Included"


def test_index_csp_and_cache_control() -> None:
    """Check each CSP directive separately because styles allow inline CSS."""
    res = client.get("/")
    assert res.status_code == 200
    directives = {}
    for directive in res.headers["Content-Security-Policy"].split(";"):
        if directive.strip():
            name, *sources = directive.split()
            directives[name] = set(sources)

    assert {"'self'", "data:", "blob:"} <= directives["img-src"]
    assert "'self'" in directives["script-src"]
    assert "'unsafe-inline'" not in directives["script-src"]
    assert "no-store" in {item.strip() for item in res.headers["Cache-Control"].split(",")}


def test_index_images_and_scripts() -> None:
    """Visible images must load, and scripts must be external."""
    from bs4 import BeautifulSoup

    res = client.get("/")
    assert res.status_code == 200
    soup = BeautifulSoup(res.text, "html.parser")
    assert soup.find("script", src="/static/app.js")
    assert all(script.get("src") and not script.get_text(strip=True) for script in soup("script"))
    for tag in soup.find_all(True):
        assert not any(attr.startswith("on") for attr in tag.attrs)

    assert soup.find("img", id="preview") and soup.find("img", id="heatmap")
    for img in soup("img"):
        style = img.get("style", "").replace(" ", "").lower()
        if img.has_attr("hidden") or "display:none" in style.split(";"):
            continue
        src = img.get("src", "").strip()
        assert src, f"Visible image has no source: {img}"
        response = client.get(src)
        assert response.status_code == 200
        with Image.open(io.BytesIO(response.content)) as image:
            image.load()
