# Architecture Overview

RestorationNet is an RRDB-based neural network for single-image restoration. It takes a degraded grayscale image, extracts features through 8 residual-in-residual dense blocks, upsamples by 2x using sub-pixel convolution, and learns a residual on top of bicubic interpolation.

## Data Flow

```mermaid
flowchart LR
    A["LR Input\n(1×H×W)"] --> B["Head Conv\n(1→64)"]
    B --> C["8× RRDB\nBlocks"]
    C --> D["Body Tail\nConv + Skip"]
    D --> E["PixelShuffle\n2x Upsample"]
    E --> F["HR Conv\n+ LeakyReLU"]
    F --> G["Out Conv\n(64→1)"]
    G --> H["Add Bicubic\nResidual"]
    H --> I["Clamp [0,1]\nOutput"]
```

## Key Components

| Module | Purpose | Parameters |
|---|---|---|
| [DenseBlock](dense_block.md) | Dense feature extraction with 5 conv layers | ~147K per block |
| [RRDB](rrdb.md) | 3 DenseBlocks with outer residual scaling | ~441K per block |
| [PixelShuffleUpsample](pixel_shuffle_upsample.md) | 2x spatial upsampling via sub-pixel convolution | ~52K |
| [RestorationNet](restoration_net.md) | Full network combining all components | 5.997M total |

## Design Principles

1. **Bicubic Residual Learning** — The model predicts the *difference* between bicubic interpolation and the ground truth, not the full image. This simplifies the learning task.

2. **Dense Connectivity** — Each DenseBlock concatenates all intermediate features, promoting feature reuse and reducing vanishing gradients.

3. **Residual Scaling** — Both DenseBlock (0.2) and RRDB (0.2) use residual scaling to prevent training instability at depth.

4. **Global Skip Connection** — The body tail output adds back the head features, preserving low-frequency information.

## Navigation

- [Home](Home.md)
- [RestorationNet Model](restoration_net.md)
- [DenseBlock Module](dense_block.md)
- [RRDB Module](rrdb.md)
- [PixelShuffleUpsample](pixel_shuffle_upsample.md)
