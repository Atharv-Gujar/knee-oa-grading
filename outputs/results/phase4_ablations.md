# Phase 4 Ablations — DenseNet-121 (val set, best epoch)

> Source: `outputs/runs/*/metrics_best.json`  
> Std = sample std (ddof=1) over seeds.  
> Adoption rule: mean macro-F1 ≥ base mean + 1 pp **AND** not worse in either seed.  
> Base mean (all 3 seeds): 0.6934  
> Adoption threshold (ablation seeds 42+43): 0.7034  
> Test set **not** evaluated.

| Variant | Loss | Sampler | Seeds | Macro-F1 | QWK | MAE | KL1 Rec | Adopted? |
|---------|------|---------|-------|----------|-----|-----|---------|---------|
| base | cross_entropy | — | 42+43+44 | 0.6934±0.0022 | 0.7992±0.0046 | 0.4104±0.0073 | 0.3921±0.0299 | ✅ ref |
| corn | corn | — | 42+43 | 0.7001±0.0092 | 0.8048±0.0023 | 0.4025±0.0060 | 0.3856±0.0554 | ❌ |
| focal | focal | — | 42+43 | 0.6819±0.0067 | 0.8081±0.0001 | 0.4189±0.0017 | 0.6732±0.0185 | ❌ |
| wce | weighted_cross_entropy | — | 42+43 | 0.7021±0.0218 | 0.8188±0.0027 | 0.3868±0.0163 | 0.4216±0.0231 | ❌ |
| wsampler | cross_entropy | — | 42+43 | 0.6913±0.0253 | 0.8040±0.0071 | 0.4116±0.0257 | 0.4902±0.0647 | ❌ |

> Note: WCE, focal and wsampler all failed adoption — see docs/experiment_log.md for per-seed numbers.
