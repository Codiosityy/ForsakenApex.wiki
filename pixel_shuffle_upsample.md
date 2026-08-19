# PixelShuffleUpsample Module

The PixelShuffleUpsample performs spatial upscaling using sub-pixel convolution. Unlike standard interpolation (bilinear, bicubic), this *learns* the upscaling parameters, producing sharper results.

## PixelShuffle Mechanism

```mermaid
flowchart LR
    A["Conv2d\n(nf → nf×4)\n64 → 256 channels"] --> B["PixelShuffle(2)\nRearrange pixels"]
    B --> C["LeakyReLU(0.2)"]
    C --> D["Output\n(64 channels, 2H×2W)"]
```

## How PixelShuffle Works

The key insight: a convolution with `r²` output channels can be rearranged into an `r×` spatial upsampling.

For scale=2 (r=2):

```
Input:  (B, 64, H, W)
Conv:   (B, 256, H, W)     # 64 × 2² = 256 channels
Reshape: (B, 64, 2, 2, H, W)  # group into 2×2 blocks
Output: (B, 64, 2H, 2W)    # pixels rearranged spatially
```

## Scale Factor Handling

The module supports arbitrary scale factors by iterating divide-by-2:

| Scale | Layers | Total Upsampling |
|---|---|---|
| 1 | Identity (no-op) | 1× |
| 2 | Conv → PixelShuffle(2) → LeakyReLU | 2× |
| 4 | (Conv → PixelShuffle(2) → LeakyReLU) × 2 | 4× |

## Implementation

```python
class PixelShuffleUpsample(nn.Module):
    def __init__(self, nf, scale):
        super().__init__()
        layers, s = [], scale
        while s > 1:
            layers += [
                nn.Conv2d(nf, nf * 4, 3, 1, 1),
                nn.PixelShuffle(2),
                nn.LeakyReLU(0.2, inplace=True)
            ]
            s //= 2
        self.net = nn.Sequential(*layers) if layers else nn.Identity()

    def forward(self, x):
        return self.net(x)
```

## Why Not Bicubic?

| Method | Learned | Sharpness | Artifacts |
|---|---|---|---|
| Bicubic | No | Low | Blurry |
| Deconv | Yes | Medium | Checkerboard |
| **PixelShuffle** | **Yes** | **High** | **Minimal** |

## Navigation

- [Home](Home.md)
- [Architecture Overview](overview.md)
- [RestorationNet](restoration_net.md)
