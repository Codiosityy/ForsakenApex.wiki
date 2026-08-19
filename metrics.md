# Evaluation Metrics

## Summary

| Metric | Value | Direction | What It Measures |
|---|---|---|---|
| PSNR | 28.47 dB | Higher ↑ | Pixel-level fidelity |
| SSIM | 0.767 | Higher ↑ | Structural similarity |
| LPIPS | 0.164 | Lower ↓ | Perceptual quality |
| Sharpness | 1.028 | Higher ↑ | Edge/detail preservation |

## PSNR (Peak Signal-to-Noise Ratio)

Measures pixel-level reconstruction accuracy.

$$\text{PSNR} = 10 \cdot \log_{10}\left(\frac{MAX^2}{MSE}\right)$$

Where $MAX = 1.0$ for [0,1] range images and $MSE$ is mean squared error.

- **Unit**: Decibels (dB)
- **Range**: 20–40 dB typical for image restoration
- **Interpretation**: Higher is better; >28 dB is considered good

## SSIM (Structural Similarity Index)

Measures perceptual quality by comparing luminance, contrast, and structure.

$$\text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$$

- **Range**: [0, 1]
- **Interpretation**: 1.0 = identical; >0.7 is generally good

## LPIPS (Learned Perceptual Image Patch Similarity)

Uses deep network features (VGG) to compare images perceptually.

- **Range**: [0, ∞)
- **Interpretation**: Lower is better; <0.2 indicates good perceptual quality
- **Why it matters**: PSNR/SSIM can be high while images look artificial; LPIPS captures this

## Sharpness

Measures edge clarity and detail preservation using gradient magnitude.

- **Interpretation**: Higher values indicate sharper details
- **Trade-off**: Higher sharpness sometimes comes at the cost of PSNR

## Navigation

- [Home](Home.md)
- [Performance Results](results.md)
- [Training Configuration](configuration.md)
