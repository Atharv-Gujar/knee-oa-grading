"""Explainability utilities (Phase 6).

Provides:
  - GradCAM heatmap generation for CNN models (via grad-cam library)
  - Overlay generation (heatmap blended onto original image)
  - Batch heatmap saving per grade (correct + incorrect)

Usage:
    from src.explain import generate_gradcam, overlay_heatmap

    cam_image = generate_gradcam(model, image_tensor, target_class, device)
    blended = overlay_heatmap(original_rgb, cam_image)

Important:
    Heatmaps are SUPPORTIVE visualisations, not proof of diagnostic validity.
    Always state this clearly in any output or report.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


def get_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Return the last convolutional layer for Grad-CAM.

    Different timm architectures use different layer names.

    Args:
        model: A timm model.
        model_name: The model name string (e.g. 'resnet50', 'densenet121').

    Returns:
        The target layer for Grad-CAM.

    Raises:
        ValueError: If the model architecture is not recognised.
    """
    if "resnet" in model_name:
        return model.layer4[-1]
    elif model_name == "densenet121_sensitivity":
        return model.features.denseblock4.denselayer16.conv2
    elif "densenet" in model_name:
        return model.features.norm5
    elif "efficientnet" in model_name:
        return model.conv_head
    elif "convnext" in model_name:
        return model.stages[-1].blocks[-1]
    else:
        raise ValueError(
            f"Unknown model architecture: '{model_name}'. "
            "Add it to get_target_layer() in src/explain.py."
        )


def generate_gradcam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    target_class: int | None,
    device: torch.device,
    model_name: str = "resnet50",
) -> np.ndarray:
    """Generate a Grad-CAM heatmap for a single image.

    Args:
        model: Trained model (timm CNN).
        image_tensor: Preprocessed image tensor, shape (3, H, W) or (1, 3, H, W).
        target_class: Class index for which to compute Grad-CAM.
                      If None, uses the predicted class.
        device: torch device.
        model_name: Model name string (used to find the target layer).

    Returns:
        Grad-CAM heatmap as a float32 numpy array, shape (H, W), values in [0, 1].

    Note:
        Heatmaps are supportive, not proof of diagnostic validity.
    """
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    except ImportError:
        raise ImportError(
            "grad-cam not installed. Run: pip install grad-cam"
        )

    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)  # add batch dim

    image_tensor = image_tensor.to(device)
    target_layer = get_target_layer(model, model_name)

    targets = [ClassifierOutputTarget(target_class)] if target_class is not None else None

    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        grayscale_cam = cam(
            input_tensor=image_tensor,
            targets=targets,
        )
    # grayscale_cam shape: (1, H, W) → (H, W)
    return grayscale_cam[0]


def overlay_heatmap(
    original_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Blend a Grad-CAM heatmap onto the original image.

    Args:
        original_rgb: Original image, uint8, shape (H, W, 3), RGB.
        heatmap: Grad-CAM heatmap, float32, shape (H, W), values in [0, 1].
        alpha: Heatmap opacity (0 = only image, 1 = only heatmap).
        colormap: OpenCV colormap to apply to the heatmap.

    Returns:
        Blended image, uint8, shape (H, W, 3), RGB.
    """
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Resize heatmap to match original image if needed
    if heatmap_colored_rgb.shape[:2] != original_rgb.shape[:2]:
        heatmap_colored_rgb = cv2.resize(
            heatmap_colored_rgb,
            (original_rgb.shape[1], original_rgb.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    overlay = cv2.addWeighted(
        original_rgb.astype(np.float32),
        1 - alpha,
        heatmap_colored_rgb.astype(np.float32),
        alpha,
        0,
    )
    return np.clip(overlay, 0, 255).astype(np.uint8)


def save_gradcam_grid(
    model: nn.Module,
    dataset,
    device: torch.device,
    model_name: str,
    output_dir: Path,
    n_per_grade: int = 4,
    correct_only: bool = False,
) -> None:
    """Generate and save a grid of Grad-CAM heatmaps per KL grade.

    For each grade, picks n_per_grade images and generates heatmaps
    for both correctly and incorrectly classified examples.

    Args:
        model: Trained model.
        dataset: KneeOADataset instance.
        device: torch device.
        model_name: Model name string.
        output_dir: Directory to save the grid images.
        n_per_grade: Number of examples per grade to show.
        correct_only: If True, only show correctly classified examples.

    Note:
        Heatmaps are supportive, not proof of diagnostic validity.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()


    for grade in range(5):
        # Find samples from this grade
        grade_indices = [i for i, (_, label) in enumerate(dataset.samples) if label == grade]
        if not grade_indices:
            continue

        images_shown = 0
        fig_rows, fig_cols = n_per_grade, 2  # original + heatmap
        fig, axes = plt.subplots(
            fig_rows, fig_cols,
            figsize=(fig_cols * 3, fig_rows * 3),
        )
        if fig_rows == 1:
            axes = axes[np.newaxis, :]

        for idx in grade_indices:
            if images_shown >= n_per_grade:
                break

            item = dataset[idx]
            img_tensor = item["image"]  # (3, H, W)
            true_label = item["label"]
            img_path = item["path"]

            with torch.no_grad():
                logit = model(img_tensor.unsqueeze(0).to(device))
            pred = logit.argmax(dim=1).item()

            if correct_only and pred != true_label:
                continue

            # Original image (denormalized)
            IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
            IMAGENET_STD = np.array([0.229, 0.224, 0.225])
            img_np = img_tensor.permute(1, 2, 0).numpy()
            img_np = img_np * IMAGENET_STD + IMAGENET_MEAN
            img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)

            # Grad-CAM
            heatmap = generate_gradcam(model, img_tensor, target_class=true_label,
                                        device=device, model_name=model_name)
            overlay = overlay_heatmap(img_np, heatmap)

            row = images_shown
            axes[row, 0].imshow(img_np)
            axes[row, 0].set_title(
                f"True: KL{true_label} | Pred: KL{pred}", fontsize=8,
                color="green" if pred == true_label else "red",
            )
            axes[row, 0].axis("off")

            axes[row, 1].imshow(overlay)
            axes[row, 1].set_title("Grad-CAM", fontsize=8)
            axes[row, 1].axis("off")

            images_shown += 1

        # Hide unused rows
        for r in range(images_shown, fig_rows):
            axes[r, 0].axis("off")
            axes[r, 1].axis("off")

        label = "correct" if correct_only else "all"
        fig.suptitle(
            f"KL Grade {grade} — Grad-CAM ({label}) "
            f"[Heatmaps are supportive, not diagnostic]",
            fontsize=10, fontweight="bold",
        )
        fig.tight_layout()
        out_path = output_dir / f"gradcam_grade{grade}_{label}.png"
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        print(f"  [OK] Saved {out_path.name}")


# ---------------------------------------------------------------------------
# Heatmap quality metrics
# ---------------------------------------------------------------------------

def border_mass_fraction(cam: np.ndarray, border_frac: float = 0.1) -> float:
    """Fraction of total CAM mass in the outer border of the image.

    A high value suggests the model is reacting to the image border or padding
    rather than to anatomical content.

    Args:
        cam: ``(H, W)`` float array with non-negative values.
        border_frac: Fraction of image dimensions that define the border
            (e.g. 0.1 → outer 10% of rows and columns).

    Returns:
        Fraction in ``[0, 1]``, or ``0.0`` if the total mass is zero.
    """
    H, W = cam.shape
    bh = max(1, int(H * border_frac))
    bw = max(1, int(W * border_frac))
    border_mask = np.zeros_like(cam, dtype=bool)
    border_mask[:bh, :] = True
    border_mask[-bh:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True
    total = cam.sum()
    if total <= 0:
        return 0.0
    return float(cam[border_mask].sum() / total)


def bright_marker_mass_fraction(
    cam: np.ndarray,
    img_uint8: np.ndarray,
    threshold: int = 240,
) -> float:
    """Fraction of CAM mass on pixels brighter than ``threshold``.

    Very bright pixels in X-ray images can correspond to metallic markers,
    lead lettering, or burned-in annotations.  A high value suggests the
    model may be reacting to such artefacts.

    Args:
        cam: ``(H, W)`` float array.
        img_uint8: ``(H, W)`` uint8 grayscale image.
        threshold: Brightness threshold (0–255).

    Returns:
        Fraction in ``[0, 1]``, or ``0.0`` if the total mass is zero.
    """
    if img_uint8.ndim == 3:
        gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_uint8
    mask = gray > threshold
    total = cam.sum()
    if total <= 0:
        return 0.0
    return float(cam[mask].sum() / total)


def is_heatmap_marker_dominated(
    cam: np.ndarray,
    img_uint8: np.ndarray,
    threshold: int = 240,
    mass_threshold: float = 0.5,
) -> bool:
    """Return True if more than ``mass_threshold`` of CAM mass is on bright pixels.

    Pre-declared rule (2026-12-02, before any result was seen): marker-dominated means
    more than 50% of the heatmap mass lies on pixels brighter than 240/255.
    """
    return bright_marker_mass_fraction(cam, img_uint8, threshold) > mass_threshold


def is_heatmap_border_dominated(
    cam: np.ndarray,
    border_frac: float = 0.1,
    border_threshold: float = 0.5,
) -> bool:
    """Return True if more than ``border_threshold`` of CAM mass is in the border.

    Args:
        cam: ``(H, W)`` float array.
        border_frac: Border width as a fraction of image dimensions.
        border_threshold: Mass fraction above which a heatmap is flagged.

    Returns:
        ``True`` if border mass fraction > ``border_threshold``.
    """
    return border_mass_fraction(cam, border_frac) > border_threshold


