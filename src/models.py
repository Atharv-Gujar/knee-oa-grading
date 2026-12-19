"""Model factory using timm.

Creates pretrained models from the timm library and replaces the
classification head with the correct number of output classes (5 for KL grades).

Usage:
    from src.models import create_model
    model = create_model(cfg)  # cfg is the parsed YAML config dict
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn




def create_model(cfg: dict) -> nn.Module:
    model_name = cfg["model"]["name"]
    num_classes = cfg["model"].get("num_classes", 5)
    
    if model_name == "scratch_cnn":
        return ScratchCNN(num_classes=num_classes)

    """Create a timm model from the experiment config.

    Args:
        cfg: Experiment config dict with a 'model' section containing
             'name', 'pretrained', and 'num_classes'.

    Returns:
        A PyTorch nn.Module ready for training.
    """
    model_cfg = cfg.get("model", {})
    model_name = model_cfg.get("name", "resnet50")
    pretrained = model_cfg.get("pretrained", True)
    num_classes = model_cfg.get("num_classes", 5)

    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
    )

    return model


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all parameters except the classification head.

    This is used for the first few epochs to let the head warm up
    before fine-tuning the whole network.

    Args:
        model: A timm model.
    """
    for name, param in model.named_parameters():
        # timm uses different head names: 'fc', 'classifier', 'head', etc.
        is_head = any(h in name for h in ["fc", "classifier", "head"])
        param.requires_grad = is_head


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze all parameters for full fine-tuning.

    Args:
        model: A timm model.
    """
    for param in model.parameters():
        param.requires_grad = True


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count trainable and total parameters.

    Args:
        model: A PyTorch model.

    Returns:
        Dict with 'total', 'trainable', and 'frozen' parameter counts.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }


class ScratchCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)
        
    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
