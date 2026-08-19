# Data Handling

## Data Composition

The training dataset uses a hybrid approach: 50% real paired data and 50% synthetically degraded data.

```mermaid
flowchart TD
    A["Training Dataset"] --> B["50% Real Pairs"]
    A --> C["50% Synthetic"]
    B --> D["SEM Images\n(Low + High Quality)"]
    C --> E["Apply Degradation"]
    E --> F["Speckle Noise"]
    E --> G["Gaussian Readout Noise"]
    F --> H["Synthetic\nLow Quality"]
    G --> H
    D --> I["Combined Dataset"]
    H --> I
    I --> J["DataLoader\n(batch_size=8)"]
```

## Real Data

Real paired images come from SEM (Scanning Electron Microscope) captures:
- **Input**: Degraded/noisy SEM image
- **Target**: Clean/high-quality SEM image
- Provides physically accurate degradation patterns

## Synthetic Degradation

Synthetic data simulates real-world noise patterns:

| Noise Type | Model | Purpose |
|---|---|---|
| Speckle | Multiplicative: `I' = I + I × n` | Simulates granular texture noise |
| Gaussian Readout | Additive: `I' = I + n` | Simulates electronic sensor noise |

## Preprocessing

All images are normalized to `[0, 1]` range:

```python
# If values are in [0, 255]
if arr.max() > 2.0:
    arr = arr / 255.0
arr = arr.astype(np.float32)
```

## Navigation

- [Home](Home.md)
- [Training Configuration](configuration.md)
- [Development Setup](environment_setup.md)
