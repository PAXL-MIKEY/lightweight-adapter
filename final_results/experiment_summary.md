# THUMOS14 ActionFormer Adapter Experiments

## Final Main Results

| Method | Params | mAP@0.3 | mAP@0.4 | mAP@0.5 | mAP@0.6 | mAP@0.7 | Avg mAP |
|---|---:|---:|---:|---:|---:|---:|---:|
| ActionFormer Baseline | 29,251,612 | 82.48 | 76.80 | 68.12 | 55.10 | 36.87 | 63.87 |
| + Liquid Adapter v1 | 29,780,508 | 82.33 | 78.12 | 69.03 | 54.80 | 37.94 | 64.44 |
| + Conv Adapter | 29,779,996 | 82.50 | 77.46 | 69.19 | 55.56 | 38.77 | **64.70** |
| + Liquid Adapter v2, lam_init=1 | 29,780,508 | 81.65 | 77.13 | **69.25** | **55.90** | **39.05** | 64.60 |

## Lambda Initialization Ablation

| Liquid v2 Setting | Avg mAP | mAP@0.6 | mAP@0.7 | Interpretation |
|---|---:|---:|---:|---|
| lam_init=-1 | 64.35 | 55.00 | 37.66 | More history-preserving, weaker high-tIoU result |
| lam_init=0 | 64.44 | 55.69 | 38.66 | Balanced default |
| lam_init=1 | **64.60** | **55.90** | **39.05** | Stronger local dynamics, best high-tIoU result |

## Key Findings

1. Lightweight temporal adapters consistently improve ActionFormer over the baseline.
2. Conv Adapter achieves the best overall Avg mAP: 64.70, improving baseline by +0.83.
3. Liquid Adapter v2 with lam_init=1 achieves the best high-tIoU scores: mAP@0.6 = 55.90 and mAP@0.7 = 39.05.
4. Liquid v2 lam_init=1 is slightly lower than Conv Adapter in Avg mAP by 0.10, but higher at mAP@0.6 by 0.34 and mAP@0.7 by 0.28.
5. The safe conclusion is that Liquid time decay shows potential for fine temporal boundary localization, while Conv Adapter remains the strongest overall variant in this experiment.

## Method Structure

```mermaid
flowchart LR
    A["THUMOS14 I3D Features<br/>2048 x T"] --> B["ActionFormer Projection<br/>2048 -> 512"]
    B --> C["FPNIdentity / Multi-scale Temporal Features"]
    C --> D["Temporal Adapter"]
    D --> E["ActionFormer Head"]
    E --> F["Classification + Boundary Regression"]

    subgraph AdapterVariants["Adapter Variants"]
        D1["Conv Adapter<br/>x + gate * local"]
        D2["Liquid v1<br/>alpha * x + (1-alpha) * gate * local"]
        D3["Liquid v2<br/>x + 2(1-alpha) * gate * local"]
    end
```

## Recommended Paper Claim

Lightweight temporal adapters can effectively enhance ActionFormer for temporal action detection. Conv Adapter obtains the best overall Avg mAP, while Liquid Adapter v2 with stronger local dynamic injection achieves the best high-tIoU performance, suggesting that liquid-inspired temporal decay may benefit fine-grained action boundary localization.

## Important Artifacts

| Artifact | Path |
|---|---|
| Full result record | `final_results/results_record_final.txt` |
| Checkpoint path manifest | `final_results/checkpoint_manifest.csv` |
| Final configs | `final_results/configs/actionformer/` |
| Adapter source files | `final_results/opentad/models/necks/` |
| Train/test logs | `final_results/logs/` |
| Storage cleanup record | `final_results/backup_cleanup_summary.txt` |
