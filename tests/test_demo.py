import io
import time
import pytest
from PIL import Image
import numpy as np
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def test_predict_function():
    from app.demo import predict
    img_path = PROJECT_ROOT / "data/raw/val/0/9006140L.png"
    img = Image.open(img_path)
    
    start = time.time()
    res_str, probs, overlay = predict(img)
    end = time.time()
    
    print(f"Inference time: {end - start:.4f} seconds")
    
    assert "Predicted Grade: KL" in res_str
    assert len(probs) == 5
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-5)
    assert overlay.shape == (224, 224, 3)

def test_aspect_ratio_warning():
    from app.demo import predict
    img = Image.new('RGB', (100, 300), color='white')  # Aspect ratio 0.33
    res_str, _, _ = predict(img)
    assert "WARNING: Image aspect ratio is outside 0.8-1.25" in res_str

def test_fastapi_endpoints():
    from app.demo import app
    client = TestClient(app)
    
    # Test not an image
    response = client.post("/predict", files={"file": ("test.txt", b"not an image", "text/plain")})
    assert response.status_code == 400
    assert "File must be an image" in response.json()["detail"]
    
    # Test oversized image
    large_bytes = b"0" * (5 * 1024 * 1024 + 1)
    response = client.post("/predict", files={"file": ("large.png", large_bytes, "image/png")})
    assert response.status_code == 400
    assert "File size exceeds 5 MB" in response.json()["detail"]

    # Test invalid format
    invalid_bytes = b"0" * 1024
    response = client.post("/predict", files={"file": ("invalid.png", invalid_bytes, "image/png")})
    assert response.status_code == 400
    assert "Invalid image format" in response.json()["detail"]
