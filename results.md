# Performance Results

## Quantitative Results

| Metric | Bicubic (Baseline) | Forsaken Apex | Improvement |
|---|---|---|---|
| PSNR (dB) ↑ | ~24.50 | **28.47** | +3.97 dB |
| SSIM ↑ | ~0.712 | **0.767** | +0.055 |
| LPIPS ↓ | ~0.280 | **0.164** | -0.116 |
| Sharpness ↑ | ~0.850 | **1.028** | +0.178 |

Evaluated on 320 full-resolution validation images.

## Inference Throughput

| Batch Size | ms/image | images/sec |
|---|---|---|
| 1 | 9.80 | 102.0 |
| 4 | 5.74 | 174.3 |

## Training Convergence

```mermaid
flowchart LR
    A["Base Training\n100 epochs"] -->|PSNR 28.58 dB| B["Exp 1\n15 epochs"]
    B -->|Accepted\nPSNR 28.60 dB| C["Exp 2\n7 epochs"]
    C -->|Rejected\nPSNR ~26.7 dB| D["Exp 2b\n9 epochs"]
    D -->|Accepted\nPSNR 28.47 dB| E["Final Model"]
```

### Refinement Stages

| Stage | Epochs | Change | PSNR | Decision |
|---|---|---|---|---|
| Base | 100 | — | 28.58 dB | Baseline |
| Exp 1 | 15 | clip=False in degradation | 28.60 dB | Accepted |
| Exp 2 | 7 | w_grad=0.4, w_lpips=0.25 | ~26.7 dB | Rejected |
| Exp 2b (final) | 9 | w_grad=0.2, w_lpips=0.12 | 28.47 dB | Accepted |

Exp 2b traded -0.13 dB PSNR for +2.87 points of sharpness, with improved LPIPS (0.181 → 0.164).

## Visual Comparisons

- **Success Case**: Clean texture recovery, minimal artifacts
- **Failure Case**: Some over-smoothing in high-frequency detail regions

## Navigation

- [Home](Home.md)
- [Evaluation Metrics](metrics.md)
- [Architecture Overview](overview.md)
