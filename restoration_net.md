# RestorationNet Model

RestorationNet is the main architecture for the Forsaken Apex image restoration task. It processes single-channel grayscale inputs through a deep feature extraction backbone, performs 2x upsampling, and outputs a restored image using bicubic residual learning.

## Architecture Diagram

```mermaid
flowchart TD
    A["LR Input (1×H×W)"] --> B["Head Conv2d(1, 64, 3, 1, 1)"]
    B --> C["feat0"]
    C --> D["8× RRDB Blocks"]
    D --> E["Body Tail Conv2d(64, 64, 3, 1, 1)"]
    E --> F["Add feat0 (skip)"]
    F --> G["PixelShuffleUpsample(2x)"]
    G --> H["HR Conv2d + LeakyReLU(0.2)"]
    H --> I["Out Conv2d(64, 1, 3, 1, 1)"]
    I --> J["residual"]
    A --> K["Bicubic Interpolate(2x)"]
    K --> L["bicubic"]
    J --> M["Add: bicubic + residual"]
    L --> M
    M --> N["Clamp(0, 1)"]
    N --> O["Output (1×2H×2W)"]
```

## Constructor

```python
RestorationNet(in_ch=1, out_ch=1, nf=64, gc=32, n_rrdb=8, scale=2)
```

| Parameter | Default | Description |
|---|---|---|
| `in_ch` | 1 | Input channels (grayscale) |
| `out_ch` | 1 | Output channels |
| `nf` | 64 | Number of feature maps |
| `gc` | 32 | Growth channels in DenseBlock |
| `n_rrdb` | 8 | Number of RRDB blocks |
| `scale` | 2 | Upscaling factor |

## Forward Pass

```python
def forward(self, lr):
    feat0 = self.head(lr)                                          # (B, 64, H, W)
    feat = self.body_tail(self.body(feat0)) + feat0                # global skip
    _ = self.noise_head(feat)                                      # noise path (auxiliary)
    up = self.act(self.hr_conv(self.upsample(feat)))               # (B, 64, 2H, 2W)
    residual = self.out_conv(up)                                   # (B, 1, 2H, 2W)
    bicubic = F.interpolate(lr, scale_factor=2, mode="bicubic")
    restored = torch.clamp(bicubic + residual, 0.0, 1.0)
    return restored
```

## Components

| Layer | Input Channels | Output Channels | Purpose |
|---|---|---|---|
| `head` | 1 | 64 | Initial feature extraction |
| `body` (8× RRDB) | 64 | 64 | Deep feature processing |
| `body_tail` | 64 | 64 | Post-processing with skip |
| `upsample` | 64 | 64 | 2x spatial upscaling |
| `hr_conv` | 64 | 64 | High-resolution refinement |
| `out_conv` | 64 | 1 | Final channel reduction |

## Parameter Count

Total: **5.997M** parameters across all layers.

## Navigation

- [Home](Home.md)
- [Architecture Overview](overview.md)
- [DenseBlock](dense_block.md)
- [RRDB](rrdb.md)
- [PixelShuffleUpsample](pixel_shuffle_upsample.md)
