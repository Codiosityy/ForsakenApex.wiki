# DenseBlock Module

The DenseBlock is the fundamental building block of the [RRDB](rrdb.md). It uses dense connectivity — each convolution layer receives the concatenation of all previous layers' outputs, promoting feature reuse and improving gradient flow.

## Dense Connectivity Diagram

```mermaid
flowchart TD
    X["Input x (64ch)"] --> C1["Conv1 (64→32)"]
    X --> CAT["Concatenate"]
    C1 --> CAT
    CAT --> C2["Conv2 (96→32)"]
    CAT --> CAT2["Concatenate"]
    C2 --> CAT2
    CAT2 --> C3["Conv3 (128→32)"]
    CAT2 --> CAT3["Concatenate"]
    C3 --> CAT3
    CAT3 --> C4["Conv4 (160→32)"]
    CAT3 --> CAT4["Concatenate"]
    C4 --> CAT4
    CAT4 --> C5["Conv5 (192→64)"]
    C5 --> SCALE["× 0.2"]
    X --> ADD["Add"]
    SCALE --> ADD
    ADD --> OUT["Output (64ch)"]
```

## Layer Specification

| Layer | Input Channels | Output Channels | Activation |
|---|---|---|---|
| Conv1 | 64 | 32 | LeakyReLU(0.2) |
| Conv2 | 64 + 32 = 96 | 32 | LeakyReLU(0.2) |
| Conv3 | 64 + 32 + 32 = 128 | 32 | LeakyReLU(0.2) |
| Conv4 | 64 + 32 + 32 + 32 = 160 | 32 | LeakyReLU(0.2) |
| Conv5 | 64 + 32 + 32 + 32 + 32 = 192 | 64 | None |

All convolutions use kernel size 3×3, padding 1.

## Forward Pass

```python
def forward(self, x):
    x1 = self.act(self.c1(x))                          # 32 channels
    x2 = self.act(self.c2(torch.cat([x, x1], 1)))      # 32 channels
    x3 = self.act(self.c3(torch.cat([x, x1, x2], 1)))  # 32 channels
    x4 = self.act(self.c4(torch.cat([x, x1, x2, x3], 1)))  # 32 channels
    x5 = self.c5(torch.cat([x, x1, x2, x3, x4], 1))   # 64 channels
    return x + 0.2 * x5
```

## Residual Scaling

The output is `x + 0.2 × x5`. The 0.2 scaling factor prevents the residual signal from dominating the training, which is critical for stability in deep networks.

## Navigation

- [Home](Home.md)
- [Architecture Overview](overview.md)
- [RRDB Module](rrdb.md)
- [RestorationNet](restoration_net.md)
