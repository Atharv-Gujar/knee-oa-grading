# Phase 4 Ablations — DenseNet-121 (val set, best epoch)

> Source: `outputs/runs/*/metrics_best.json`  
> Std = sample std (ddof=1) over seeds.  
> Adoption rule: mean macro-F1 ≥ base mean + 1 pp **AND** not worse in either seed.  
> Base mean (all 3 seeds): 0.6949/0.6944/0.6908  
> Adoption threshold (ablation seeds 42+43): 0.7047  
> Test set **not** evaluated.

| Variant | Loss | Sampler | Seeds | Macro-F1 | QWK | MAE | KL1 Rec | Adopted? |
|---------|------|---------|-------|----------|-----|-----|---------| ---------|
| base | cross_entropy | — | 42+43+44 | 0.6934±0.0022 | 0.7992±0.0045 | 0.4104±0.0073 | 0.3922±0.0300 | ✅ ref |
| corn | corn | — | 42+43 | 0.7012±0.0010 | 0.8107±0.0023 | 0.3971±0.0017 | 0.4150±0.0046 | ❌ |
| focal | focal γ=2 | — | 42+43 | 0.6819±0.0067 | 0.8081±0.0000 | 0.4189±0.0017 | 0.6732±0.0185 | ❌ |
| wce | weighted_cross_entropy | — | 42+43 | 0.7021±0.0218 | 0.8188±0.0027 | 0.3868±0.0163 | 0.4216±0.0231 | ❌ |
| wsampler | cross_entropy | weighted | 42+43 | 0.6913±0.0253 | 0.8040±0.0072 | 0.4116±0.0257 | 0.4902±0.0647 | ❌ |

> Note: WCE, focal and wsampler all failed adoption — see docs/experiment_log.md for per-seed numbers.

## CORN decoding note

> **Important:** The CORN numbers in this table use the **corrected** `corn_predict` decoder
> (`torch.cumprod(sigmoid(logits))`, cumulative product per Shi et al. 2021).
> The CORN checkpoints were selected by early stopping using the **original, incorrect** decoder
> (plain sigmoid without cumulative product). Those checkpoints are therefore sub-optimally
> selected relative to the corrected decoder. The corrected mean F1 (0.7012) still falls
> below the adoption threshold (0.7047), so CORN is not retrained — this is documented as
> a limitation. The numbers reported here are correct for the saved checkpoints.

## QWK ranking (Phase 4 variants)

> Actual mean QWK ranking: wce > ensemble > corn > focal > wsampler > base.
> See docs/experiment_log.md for the full ranking with values.
> QWK measures ordinal agreement, not calibration.