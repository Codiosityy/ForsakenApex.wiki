# Quick Start Guide

## What is Forsaken Apex?

An AI-based image restoration system for the **KLA 2026 Competition**. It uses a deep neural network (RestorationNet) to upscale and denoise degraded grayscale images by 2x.

## Prerequisites

- Python 3.8+
- NVIDIA GPU with CUDA
- No internet required at inference time

## Installation

```bash
git clone https://github.com/Codiosityy/ForsakenApex.git
cd ForsakenApex
pip install -r requirements.txt
```

## Usage

```bash
python run.py <input-dir> <output-dir>
```

- **Input**: `.npy` files with grayscale images
- **Output**: `.npy` + `.png` restored images (2x resolution)

## Performance

| Metric | Value |
|---|---|
| PSNR | 28.47 dB |
| SSIM | 0.767 |
| LPIPS | 0.164 |
| Throughput | 102 images/sec |

## Wiki Navigation

| Section | Pages |
|---|---|
| **Architecture** | [Overview](overview.md) · [RestorationNet](restoration_net.md) · [DenseBlock](dense_block.md) · [RRDB](rrdb.md) · [PixelShuffle](pixel_shuffle_upsample.md) |
| **Training** | [Configuration](configuration.md) · [Data Handling](data_handling.md) |
| **Inference** | [Guide](loading_models.md) |
| **Evaluation** | [Metrics](metrics.md) · [Results](results.md) |
| **Reference** | [Model Files](available_models.md) · [Dev Setup](environment_setup.md) |
