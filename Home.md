# Forsaken Apex Wiki

**KLA 2026 Image Restoration Competition Entry**

RRDB-based single-image restoration network (5.997M parameters) that upscales and denoises degraded grayscale inputs by 2x.

## Quick Links

- [Quick Start Guide](quickstart.md) — Installation and usage
- [Development Setup](environment_setup.md) — Dependencies and workflow

## Architecture

- [Architecture Overview](overview.md) — System design and data flow
- [RestorationNet Model](restoration_net.md) — Main model (8 RRDB blocks, bicubic residual)
- [DenseBlock Module](dense_block.md) — Dense connectivity block
- [RRDB Module](rrdb.md) — Residual in Residual Dense Block
- [PixelShuffleUpsample](pixel_shuffle_upsample.md) — Sub-pixel convolution upscaling

## Training

- [Training Overview](configuration.md) — Hyperparameters and strategy
- [Data Handling](data_handling.md) — Real + synthetic data pipeline

## Inference

- [Inference Guide](loading_models.md) — Running the model

## Evaluation

- [Evaluation Metrics](metrics.md) — PSNR, SSIM, LPIPS, Sharpness
- [Performance Results](results.md) — Benchmarks and comparisons

## Reference

- [Model Files](available_models.md) — Checkpoint descriptions
