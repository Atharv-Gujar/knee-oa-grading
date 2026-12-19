import pytest
import os
import yaml
import torch
import json
from pathlib import Path
from src.models import create_model
from src.datasets import get_dataloaders
from src.evaluate import evaluate

def test_regression_densenet121_val():
    project_root = Path(__file__).resolve().parent.parent
    tag = 'densenet121_base_s42'
    run_dir = project_root / 'outputs' / 'runs' / tag
    cfg_path = run_dir / 'config.yaml'
    ckpt_path = run_dir / 'best.pt'
    metrics_path = run_dir / 'metrics_best.json'
    
    if not cfg_path.exists() or not ckpt_path.exists() or not metrics_path.exists():
        pytest.skip('Checkpoints or config missing for densenet121_base_s42')
        
    if not (project_root / 'data' / 'raw' / 'val').exists():
        pytest.skip('Validation data missing')
        
    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
        
    cfg['model']['pretrained'] = False
    model = create_model(cfg)
    
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    amp_enabled = cfg.get("training", {}).get("amp", True) and device.type == "cuda"
    
    loaders = get_dataloaders(cfg)
    val_loader = loaders['val']
    
    eval_res = evaluate(model, val_loader, device, amp_enabled=amp_enabled, ordinal=False)
    
    with open(metrics_path, 'r', encoding='utf-8') as f:
        expected = json.load(f)
        
    expected_f1 = expected.get('macro_f1', 0.6949)
    if 'metrics' in expected:
        expected_f1 = expected['metrics']['point']['macro_f1']
        
    actual_f1 = eval_res['macro_f1']
    assert abs(actual_f1 - expected_f1) <= 1e-4, f"Macro-F1 regression! Expected {expected_f1:.4f}, got {actual_f1:.4f}"