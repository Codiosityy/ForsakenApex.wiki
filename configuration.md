# Training Configuration

## Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| Optimizer | AdamW | Decoupled weight decay |
| Learning Rate | 2 × 10⁻⁴ | Initial LR |
| Betas (β₁, β₂) | 0.9, 0.999 | Momentum parameters |
| Weight Decay | 1 × 10⁻⁴ | L2 regularization |
| Scheduler | CosineAnnealingLR | LR decay over training |
| Batch Size | 8 | Per GPU |
| Mixed Precision | AMP (FP16) | Enabled with GradScaler |
| Seed | 42 | Reproducibility |

## Loss Function

The composite loss balances pixel fidelity, structural similarity, and perceptual quality:

```mermaid
flowchart LR
    P["Predicted"] --> L1["L1 Loss\n(w=1.0)"]
    G["Ground Truth"] --> L1
    P --> SS["SSIM Loss\n(w=0.5)"]
    G --> SS
    P --> LP["LPIPS Loss\n(w=0.1)"]
    G --> LP
    L1 --> TOTAL["Total Loss"]
    SS --> TOTAL
    LP --> TOTAL
```

| Loss | Weight | What It Measures |
|---|---|---|
| L1 (Charbonnier) | 1.0 | Pixel-level reconstruction error |
| SSIM | 0.5 | Structural and textural similarity |
| LPIPS | 0.1 | Perceptual quality (VGG features) |

## Training Strategy

1. **Base Training** — 100 epochs with the composite loss
2. **Refinement** — Fine-tune with adjusted loss weights for sharpness
3. **Final Checkpoint** — Best model selected by validation PSNR

## Reproducibility

All random seeds are fixed:
```python
torch.manual_seed(42)
random.seed(42)
np.random.seed(42)
```

## Navigation

- [Home](Home.md)
- [Data Handling](data_handling.md)
- [Evaluation Metrics](metrics.md)
- [Development Setup](environment_setup.md)
