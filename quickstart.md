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
| **Architecture** | [Overview](overview) · [RestorationNet](restoration_net) · [DenseBlock](dense_block) · [RRDB](rrdb) · [PixelShuffle](pixel_shuffle_upsample) |
| **Training** | [Configuration](configuration) · [Data Handling](data_handling) |
| **Inference** | [Guide](loading_models) |
| **Evaluation** | [Metrics](metrics) · [Results](results) |
| **Reference** | [Model Files](available_models) · [Dev Setup](environment_setup) |
