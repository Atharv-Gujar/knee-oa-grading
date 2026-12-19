import io
import json
import base64
import hashlib
from pathlib import Path
from PIL import Image

import numpy as np
import cv2
import torch
import yaml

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

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def tensor_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    img = tensor.permute(1, 2, 0).cpu().numpy() * IMAGENET_STD + IMAGENET_MEAN
    img = np.clip(img, 0, 1) * 255.0
    return img.astype(np.uint8)

def init_models():
    global t_ens
    if models:
        return
    for tag, expected_hash in FROZEN_HASHES.items():
        ckpt_path = RUNS_DIR / tag / "best.pt"
        if not ckpt_path.exists():
            import sys
            sys.exit("model checkpoints missing, see README section Not Included")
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

def preprocess_image(pil_img: Image.Image) -> torch.Tensor:
    img = pil_img.convert("L")
    img = img.resize((224, 224), Image.Resampling.BILINEAR)
    img_np = np.array(img, dtype=np.float32)
    img_np = np.stack([img_np, img_np, img_np], axis=-1)
    img_np = img_np / 255.0
    img_np = (img_np - IMAGENET_MEAN) / IMAGENET_STD
    img_np = img_np.transpose((2, 0, 1))
    tensor = torch.from_numpy(img_np).unsqueeze(0).to(device)
    return tensor

def predict(image_bytes: bytes) -> dict:
    init_models()
    
    pil_img = Image.open(io.BytesIO(image_bytes))
    w, h = pil_img.size
    aspect = w / h
    
    warnings = []
    if not (0.8 <= aspect <= 1.25):
        warnings.append("Image aspect ratio is outside 0.8-1.25. The models were trained on cropped single-knee images and dropped sharply on wide strips.")
        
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
    
    # Grad-CAM on seed 42 PRIMARY layer
    model_s42 = models["densenet121_base_s42"]
    # Generate base64 PNG
    cam = generate_gradcam(model_s42, tensor, target_class=None, device=device, model_name="densenet121")
    
    img_uint8 = tensor_to_uint8(tensor[0])
    img_rgb = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2RGB)
    heatmap_overlay = overlay_heatmap(img_rgb, cam)
    
    heatmap_pil = Image.fromarray(heatmap_overlay)
    buffered = io.BytesIO()
    heatmap_pil.save(buffered, format="PNG")
    heatmap_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
    
    probs_dict = {f"KL{i}": float(probs[i]) for i in range(5)}
    
    return {
        "grade": pred_class,
        "label": f"KL {pred_class}",
        "probabilities": probs_dict,
        "gradcam_base64": heatmap_b64,
        "warnings": warnings,
        "disclaimer": "The model expects a cropped single-knee X-ray. It is not validated on full radiographs or wide strips. Performance dropped substantially on an independent dataset (macro-F1 0.27-0.31 average per model type vs 0.64-0.69 on test). Heatmaps are supportive, not proof.",
        "model_info": "3-seed DenseNet-121 logit ensemble",
        "temperature": t_ens,
        "gradcam_layer": "PRIMARY (features.norm5) from seed 42"
    }
