# Ensemble Validation Results

> Ensemble = average softmax of densenet121_base s42+s43+s44 (val set, best.pt each).  
> No training performed. Test set **not** evaluated.

| Model | Macro-F1 | QWK | MAE | ±1 Acc | KL0 Rec | KL1 Rec | KL2 Rec | KL3 Rec | KL4 Rec |
|-------|----------|-----|-----|--------|---------|---------|---------|---------|---------|
| **ensemble (s42+43+44)** | 0.6966 | 0.8109 | 0.3947 | 0.9358 | 0.762 | 0.353 | 0.703 | 0.726 | 0.889 |
| densenet121_base_s42 | 0.6949 | 0.7989 | 0.4104 | 0.9334 | 0.738 | 0.386 | 0.679 | 0.708 | 0.889 |
| densenet121_base_s43 | 0.6944 | 0.8039 | 0.4031 | 0.9310 | 0.729 | 0.425 | 0.675 | 0.764 | 0.889 |
| densenet121_base_s44 | 0.6908 | 0.7948 | 0.4177 | 0.9310 | 0.735 | 0.366 | 0.670 | 0.736 | 0.889 |
