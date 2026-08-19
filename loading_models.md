# Inference Guide

## Running Inference

```bash
python run.py <input-dir> <output-dir>
```

| Argument | Description |
|---|---|
| `<input-dir>` | Directory containing `.npy` degraded images |
| `<output-dir>` | Directory where restored images are saved |

## Inference Pipeline

```mermaid
flowchart TD
    A["Input Directory\n(.npy files)"] --> B["Load & Preprocess\n Normalize to [0,1]"]
    B --> C["RestorationNet\nForward Pass"]
    C --> D["NaN/Inf Detection\n Warning if found"]
    D --> E["Clamp to [0, 1]"]
    E --> F["Save .npy\n(float32)"]
    E --> G["Save .png\n(uint8 visualization)"]
```

## Input Format

- **Format**: `.npy` files (NumPy arrays)
- **Channels**: Grayscale (single channel)
- **Values**: Float `[0, 1]` or uint8 `[0, 255]` (auto-detected)
- **Shape**: `(H, W)` or `(H, W, 1)`

## Output Format

For each input file, two outputs are saved:

| File | Format | Description |
|---|---|---|
| `*.npy` | Float32 | Raw restored data, values in [0, 1] |
| `*.png` | uint8 | Visual representation |

Output shape is `(2H, 2W)` due to 2x upscaling.

## Model Loading

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = RestorationNet(scale=2).to(device)
ckpt = torch.load("models/restoration_best.pt", map_location=device)
net.load_state_dict(ckpt["model"])
net.eval()
```

See [Model Loading](loading_models.md) for details.

## Requirements

- Python 3.8+
- PyTorch with CUDA GPU
- **No internet required** at inference time

## Navigation

- [Home](Home.md)
- [Model Loading](loading_models.md)
- [Architecture Overview](overview.md)
- [Development Setup](environment_setup.md)
