# VRAM & Timing Benchmark

**GPU:** NVIDIA GeForce RTX 3050 Ti Laptop GPU  
**Total VRAM:** 4294 MB  
**AMP:** ON | **num_workers:** 0 | **Dataset:** 5,778 train / 826 val

| Model | Batch | Peak VRAM | Train s/ep | Val s/ep | Total s/ep | 30 ep est |
|-------|-------|-----------|-----------|---------|-----------|----------|
| resnet50 | 16 | 1092 MB | 32.7 | 2.1 | 34.8 | 17.4 min |
| resnet50 | 32 | 1805 MB | 28.0 | 1.5 | 29.5 | 14.8 min |
| densenet121 | 16 | 1207 MB | 38.2 | 2.4 | 40.6 | 20.3 min |
| densenet121 | 32 | 2271 MB | 31.4 | 1.7 | 33.1 | 16.6 min |
| efficientnet_b0 | 16 | 805 MB | 19.4 | 5.2 | 24.6 | 12.3 min |
| efficientnet_b0 | 32 | 1531 MB | 16.7 | 4.7 | 21.4 | 10.7 min |
