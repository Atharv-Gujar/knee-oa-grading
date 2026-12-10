import io
import json
import hashlib
from pathlib import Path
from PIL import Image

import numpy as np
import cv2
import torch
import yaml
import gradio as gr
from fastapi import FastAPI, HTTPException, UploadFile, File

from src.models import create_model

from src.explain import generate_gradcam, overlay_heatmap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
ENSEMBLE_TEMP_PATH = PROJECT_ROOT / "outputs" / "results" / "ensemble_temperature.json"

FROZEN_HASHES = {
    "densenet121_base_s42": "c8e18a23ac13fe08cc3d1197bc382f6d7581f65cb90305cd6af49a754b458eb4",
    "densenet121_base_s43": "e60db608bc47d10163ee52ba53aab26bd3c30b0d6d8623b7271413b53bf43b30",
    "densenet121_base_s44": "982c64441f9663338469b175870477ecd55cd17663d58a9d114b3023919571a6",
}

def verify_hash(path: Path, expected: str):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"Hash mismatch for {path.name}")

models = {}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
t_ens = 1.0

# ImageNet norms
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def tensor_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    img = tensor.permute(1, 2, 0).cpu().numpy() * IMAGENET_STD + IMAGENET_MEAN
    img = np.clip(img, 0, 1) * 255.0
    return img.astype(np.uint8)

def init_app():
    global t_ens
    for tag, expected_hash in FROZEN_HASHES.items():
        ckpt_path = RUNS_DIR / tag / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing {ckpt_path}")
        verify_hash(ckpt_path, expected_hash)
        
        cfg_path = RUNS_DIR / tag / "config.yaml"
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        
        cfg.setdefault("model", {})["pretrained"] = False
        m = create_model(cfg)
        m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"], strict=False)
        m.to(device).eval()
        models[tag] = m

    with open(ENSEMBLE_TEMP_PATH, "r", encoding="utf-8") as f:
        t_ens = float(json.load(f)["temperature"])

init_app()

def preprocess_image(pil_img: Image.Image) -> torch.Tensor:
    img = pil_img.convert("L")
    img = img.resize((224, 224), Image.Resampling.BILINEAR)
    img_np = np.array(img, dtype=np.float32)
    # 3 channels
    img_np = np.stack([img_np, img_np, img_np], axis=-1)
    img_np = img_np / 255.0
    img_np = (img_np - IMAGENET_MEAN) / IMAGENET_STD
    
    # HWC -> CHW
    img_np = img_np.transpose((2, 0, 1))
    tensor = torch.from_numpy(img_np).unsqueeze(0).to(device)
    return tensor

def predict(pil_img: Image.Image):
    w, h = pil_img.size
    aspect = w / h
    warning_msg = ""
    if not (0.8 <= aspect <= 1.25):
        warning_msg = "WARNING: Image aspect ratio is outside 0.8-1.25. The models were trained on cropped single-knee images and dropped sharply on wide strips."
        
    tensor = preprocess_image(pil_img)
    
    logits_list = []
    with torch.no_grad():
        for tag in FROZEN_HASHES.keys():
            out = models[tag](tensor)
            logits_list.append(out[0].cpu().numpy())
            
    avg_logits = np.mean(logits_list, axis=0)
    z = avg_logits / t_ens
    z = z - np.max(z)
    probs = np.exp(z) / np.sum(np.exp(z))
    
    pred_class = int(np.argmax(probs))
    
    # Grad-CAM on seed 42 PRIMARY
    model_s42 = models["densenet121_base_s42"]
    cam = generate_gradcam(model_s42, tensor, target_class=None, device=device, model_name="densenet121")
    
    img_uint8 = tensor_to_uint8(tensor[0])
    img_rgb = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2RGB)
    heatmap_overlay = overlay_heatmap(img_rgb, cam)
    
    probs_dict = {f"KL Grade {i}": float(probs[i]) for i in range(5)}
    
    res_str = f"Predicted Grade: KL {pred_class}"
    if warning_msg:
        res_str = warning_msg + "\n\n" + res_str
        
    return res_str, probs_dict, heatmap_overlay


# Gradio Interface
DESCRIPTION = '''# Knee Osteoarthritis Grading - Research Prototype
**Research prototype, not a diagnostic tool.**
Not validated on full radiographs or wide strips. Performance dropped substantially on an independent dataset (see docs/external_results.md).
Heatmaps are supportive, not proof. Grad-CAM is generated from the PRIMARY layer (features.norm5) of seed 42.'''

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Knee X-Ray"),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Label(num_top_classes=5, label="Calibrated Probabilities"),
        gr.Image(type="numpy", label="Grad-CAM Overlay (Seed 42)")
    ],
    title="OA Detection",
    description=DESCRIPTION,
    examples=[
        str(PROJECT_ROOT / "data/raw/val/0/9006140L.png"),
        str(PROJECT_ROOT / "data/raw/val/1/9003380L.png"),
        str(PROJECT_ROOT / "data/raw/val/2/9015402R.png"),
        str(PROJECT_ROOT / "data/raw/val/3/9023348L.png"),
        str(PROJECT_ROOT / "data/raw/val/4/9070207R.png"),
    ]
)

app = FastAPI()

@app.post("/predict")
async def api_predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")
    
    content = await file.read()
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(400, "File size exceeds 5 MB limit")
        
    try:
        pil_img = Image.open(io.BytesIO(content))
        pil_img.verify()
        pil_img = Image.open(io.BytesIO(content))
    except Exception:
        raise HTTPException(400, "Invalid image format")
        
    res_str, probs_dict, heatmap = predict(pil_img)
    return {"prediction": res_str, "probabilities": probs_dict}

app = gr.mount_gradio_app(app, demo, path="/")
