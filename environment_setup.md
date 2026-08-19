# Development Setup

## System Requirements

| Requirement | Minimum | Recommended |
|---|---|---|
| Python | 3.8+ | 3.10+ |
| GPU | NVIDIA with CUDA | RTX 3060+ |
| CUDA | 11.0+ | 12.x |
| RAM | 8 GB | 16 GB+ |
| VRAM | 4 GB | 8 GB+ |

## Installation

```bash
git clone https://github.com/Codiosityy/ForsakenApex.git
cd ForsakenApex
pip install -r requirements.txt
```

## Dependencies

| Package | Purpose |
|---|---|
| `torch` | Deep learning framework |
| `torchvision` | Image processing utilities |
| `numpy` | Array operations |
| `torchmetrics` | Evaluation metrics |
| `lpips` | Perceptual similarity metric |

## Running Inference

```bash
python run.py <input-dir> <output-dir>
```

See [Inference Guide](loading_models.md) for details.

## Development Workflow

```mermaid
flowchart LR
    A["Jupyter Notebook\nTraining Experiments"] --> B["Save Checkpoint\n/models/"]
    B --> C["Evaluate\nMetrics"]
    C --> D["Select Best\nrestoration_best.pt"]
    D --> E["Test Inference\nrun.py"]
    E --> F["Commit to\nGitHub"]
```

### Training

Training is done in the Jupyter notebook `Untitled1(3).ipynb`. Checkpoints are saved to `/models/` after each epoch.

### Evaluation

After training, evaluate using the metrics defined in [Evaluation Metrics](metrics.md):
- PSNR, SSIM, LPIPS, Sharpness

### Deployment

The final checkpoint `restoration_best.pt` is ready for inference with no internet access required.

## Navigation

- [Home](Home.md)
- [Quick Start Guide](quickstart.md)
- [Training Configuration](configuration.md)
- [Model Files](available_models.md)
