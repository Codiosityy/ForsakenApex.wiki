# Model Files

## Directory Overview

All pre-trained checkpoints are stored in the `/models` directory.

| Property | Value |
|---|---|
| Total Files | 22 |
| Average Size | ~69 MB |
| Total Size | ~1.5 GB |

## Checkpoint Inventory

| File | Description | Use Case |
|---|---|---|
| `restoration_best.pt` | **Primary inference checkpoint**. Contains `state_dict` under `model` key. | Inference / Deployment |
| `final_model_weights_only.pt` | Weights only, no optimizer state. Smaller footprint. | Lightweight deployment |
| `base_restoration_best.pt` | Base model before fine-tuning. | Reference / Ablation |
| `epoch_001.pt` – `epoch_020.pt` | Periodic training snapshots. | Training monitoring / Resuming |

## Loading the Primary Checkpoint

```python
import torch
from run import RestorationNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = RestorationNet(scale=2).to(device)

ckpt = torch.load("models/restoration_best.pt", map_location=device)
net.load_state_dict(ckpt["model"])
net.eval()
```

## Checkpoint Structure

```python
{
    "model": { ... },       # state_dict (model weights)
    "optimizer": { ... },   # optimizer state (training only)
    "epoch": int,           # training epoch
    "loss": float,          # training loss at save time
}
```

> **Note**: For inference, only the `model` key is needed. The optimizer and epoch data are only useful for resuming training.

## Navigation

- [Home](Home.md)
- [Model Loading](loading_models.md)
- [Development Setup](environment_setup.md)
