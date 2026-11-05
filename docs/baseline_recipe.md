# Baseline Recipe

All Phase 3 baseline runs use this identical recipe. The only differences between configs are
`model.name`, `training.seed`, and `run_tag`. Every other hyperparameter is fixed.

## Shared hyperparameters

| Parameter | Value | Rationale |
|---|---|---|
| Epochs | 30 | Sufficient for convergence with early stopping |
| Batch size | 32 | Fits all 3 models in 4 GB VRAM with AMP |
| Learning rate | 1e-4 | Standard for fine-tuning ImageNet pretrained models |
| Weight decay | 0.01 | AdamW default; mild regularisation |
| Optimizer | AdamW | Better weight decay handling than Adam |
| Scheduler | Cosine annealing | Smooth decay to 1e-6 |
| Early stopping patience | 7 | On val macro-F1; stops wasted compute |
| AMP | on | Halves memory; no accuracy impact |
| Freeze epochs | 3 | Warm up the new head before unfreezing backbone |
| Loss | cross_entropy | Unweighted CE; class imbalance addressed in Phase 4 |
| Sampler | none | Plain shuffle; weighted sampler is a Phase 4 ablation |
| CLAHE | off | CLAHE check (Step 2) showed no improvement: mean Δ = -1.1 pp |
| Image size | 224×224 | Matches the dataset; sufficient for ResNet/DenseNet/EfficientNet |

## Augmentation (training only)

| Transform | Setting |
|---|---|
| Rotation | ±10° |
| Scale/translate (Affine) | ±10% |
| RandomBrightnessContrast | ±20% |
| HorizontalFlip | p=0.5 |
| VerticalFlip | **never** (knees do not appear upside-down) |

Validation/test: deterministic only (Normalize + ToTensorV2).

## Models

| Model | timm name | Pretrained |
|---|---|---|
| ResNet-50 | `resnet50` | ImageNet-1k |
| DenseNet-121 | `densenet121` | ImageNet-1k |
| EfficientNet-B0 | `efficientnet_b0` | ImageNet-1k |

## Seeds

Three seeds per model: **42, 43, 44**. Results reported as mean ± std over seeds.

> [!NOTE]
> `resnet50_base_s42` and `resnet50_base_s43` were run as part of the CLAHE check (Step 2)
> and are reused here — their configs are identical to the baseline recipe.

