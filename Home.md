# Forsaken Apex Wiki

**KLA 2026 Image Restoration Competition Entry**

RRDB-based single-image restoration network (5.997M parameters) that upscales and denoises degraded grayscale inputs by 2x.

## Quick Links

- [Quick Start Guide](quickstart) — Installation and usage
- [Development Setup](environment_setup) — Dependencies and workflow

## Architecture

- [Architecture Overview](overview) — System design and data flow
- [RestorationNet Model](restoration_net) — Main model (8 RRDB blocks, bicubic residual)
- [DenseBlock Module](dense_block) — Dense connectivity block
- [RRDB Module](rrdb) — Residual in Residual Dense Block
- [PixelShuffleUpsample](pixel_shuffle_upsample) — Sub-pixel convolution upscaling

## Training

- [Training Overview](configuration) — Hyperparameters and strategy
- [Data Handling](data_handling) — Real + synthetic data pipeline

## Inference

- [Inference Guide](loading_models) — Running the model

## Evaluation

- [Evaluation Metrics](metrics) — PSNR, SSIM, LPIPS, Sharpness
- [Performance Results](results) — Benchmarks and comparisons

## Reference

- [Model Files](available_models) — Checkpoint descriptions
