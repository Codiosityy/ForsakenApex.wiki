# RRDB (Residual in Residual Dense Block)

The RRDB stacks 3 [DenseBlock](dense_block.md) modules with an outer residual connection. This "residual in residual" design enables very deep networks while maintaining training stability.

## RRDB Structure

```mermaid
flowchart LR
    X["Input x"] --> DB1["DenseBlock 1"]
    DB1 --> DB2["DenseBlock 2"]
    DB2 --> DB3["DenseBlock 3"]
    DB3 --> SCALE["× 0.2"]
    X --> ADD["Add"]
    SCALE --> ADD
    ADD --> OUT["Output"]
```

## Forward Pass

```python
class RRDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.blocks = nn.Sequential(
            DenseBlock(nf, gc),
            DenseBlock(nf, gc),
            DenseBlock(nf, gc)
        )

    def forward(self, x):
        return x + 0.2 * self.blocks(x)
```

## How It Works

1. Input `x` passes through 3 sequential DenseBlocks
2. The combined output is scaled by **0.2**
3. The original input is added back (global residual)

This creates two levels of residual connections:
- **Inner**: Each DenseBlock has `x + 0.2 × x5`
- **Outer**: The RRDB has `x + 0.2 × blocks(x)`

## Why Residual Scaling Matters

Without the 0.2 scaling, the gradients from the residual connection would dominate the dense block gradients during backpropagation, causing training instability. The scaling factor ensures the network learns *incremental refinements* rather than trying to reconstruct the full signal from scratch.

## Parameter Count

~441K per RRDB block (3 × ~147K per DenseBlock).

## Navigation

- [Home](Home.md)
- [Architecture Overview](overview.md)
- [DenseBlock Module](dense_block.md)
- [RestorationNet](restoration_net.md)
