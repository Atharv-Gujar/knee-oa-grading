import os
import argparse
import json
import base64
import random
from pathlib import Path

import numpy as np
import torch
import cv2
import pandas as pd
from PIL import Image

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.datasets import KneeOADataset
from app.predict_service import predict, init_models

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="outputs/review_pack")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("Initializing models...")
    init_models()
    
    with open(PROJECT_ROOT / "outputs" / "runs" / "densenet121_base_s42" / "config.yaml") as f:
        import yaml
        cfg = yaml.safe_load(f)

    test_ds = KneeOADataset(root_dir=PROJECT_ROOT / cfg["data"]["test_dir"])

    # First, get predictions for all to partition them into correct/incorrect
    # (Actually we can just run them all, but wait - there's 1656 test images. 
    # That takes a bit. Let's sample a pool and predict until we have enough)
    
    # Stratified: 12 per grade (6 correct, 6 incorrect) if possible
    # We will iterate through test set, predict, and collect
    pool = {g: {'correct': [], 'incorrect': []} for g in range(5)}
    
    print("Collecting cases...")
    idxs = list(range(len(test_ds)))
    random.shuffle(idxs)
    
    
    # Notice: the sampling explicitly enriches errors (6 correct, 6 incorrect per grade).
    # Since KL4 often has very few errors, we take all available errors up to 6.
    
    for idx in idxs:
        # Stop early if we have enough
        if all(len(pool[g]['correct']) >= 6 and len(pool[g]['incorrect']) >= 6 for g in range(4)) and len(pool[4]['correct']) >= 6 and len(pool[4]['incorrect']) >= 1:
            # We relax the stop condition for KL4 incorrect since there might not be 6 mistakes
            pass
            
        sample = test_ds.samples[idx]
        img_path = Path(sample[0])
        true_g = int(sample[1])
        
        # We need 6 correct, 6 incorrect per grade
        if len(pool[true_g]['correct']) >= 6 and len(pool[true_g]['incorrect']) >= 6:
            continue
            
        with open(img_path, "rb") as f:
            b = f.read()
            
        res = predict(b)
        pred_g = res["grade"]
        
        is_correct = pred_g == true_g
        target_list = 'correct' if is_correct else 'incorrect'
        
        if len(pool[true_g][target_list]) < 6:
            pool[true_g][target_list].append({
                "idx": idx,
                "path": img_path,
                "true_grade": true_g,
                "pred_grade": pred_g,
                "probabilities": res["probabilities"],
                "heatmap_b64": res["gradcam_base64"]
            })
            
    # Compile pack
    cases = []
    for g in range(5):
        cases.extend(pool[g]['correct'][:6])
        cases.extend(pool[g]['incorrect'][:6])
        
    random.shuffle(cases)
    
    doctor_sheet = []
    answer_key = []
    
    for i, c in enumerate(cases):
        case_id = f"Case_{i+1:02d}"
        case_dir = out_dir / case_id
        case_dir.mkdir(exist_ok=True)
        
        import shutil
        shutil.copy(c["path"], case_dir / "original.png")
        
        with open(case_dir / "heatmap.png", "wb") as f:
            f.write(base64.b64decode(c["heatmap_b64"]))
            
        doctor_sheet.append({
            "Case ID": case_id,
            "Model Predicted Grade": f"KL {c['pred_grade']}",
            "Probabilities": json.dumps(c['probabilities']),
            "Agree with Model? (Y/N)": "",
            "Clinician Grade (0-4)": "",
            "Heatmap Sensible (1-5)": "",
            "Usefulness (1-5)": "",
            "Comments": ""
        })
        
        answer_key.append({
            "Case ID": case_id,
            "True Grade": c['true_grade'],
            "Model Predicted Grade": c['pred_grade'],
            "Correct?": c['true_grade'] == c['pred_grade']
        })
        
    pd.DataFrame(doctor_sheet).to_csv(out_dir / "doctor_rating_sheet.csv", index=False)
    
    # Save sampling list
    sampling_list = [{
        "Case ID": c["Case ID"],
        "True Grade": c["True Grade"],
        "Predicted Grade": c["Model Predicted Grade"],
        "Seed": 42,
        "Sampling Rule": "Stratified 12 per grade (6 correct, 6 incorrect) from fixed seed"
    } for c in answer_key]
    with open(out_dir / "sampling_list.json", "w") as f:
        json.dump(sampling_list, f, indent=2)
    pd.DataFrame(answer_key).to_csv(out_dir / "answer_key.csv", index=False)
    
    with open(out_dir / "README.txt", "w") as f:
        f.write("Knee OA Detection - Clinician Review Pack\n")
        f.write("------------------------------------------\n")
        f.write(f"Contains {len(cases)} cases drawn from public, de-identified dataset images.\n")
        f.write("The sample is deliberately enriched with errors (6 correct and 6 incorrect per grade, when available).\n")
        f.write("Therefore, the doctors' agreement rate is NOT an accuracy estimate.\n")
        f.write("Research prototype, not a diagnostic tool.\n")
        
    print(f"Generated {len(cases)} cases in {out_dir}")

if __name__ == "__main__":
    main()
