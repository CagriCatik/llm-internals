# Chapter 16: Note 3 — There Is No Communication Across the Batch Dimension

---

## Purpose

This is a brief but important clarification: the `B` (batch) dimension in the tensor `[B, T, C]` represents **independent, parallel processing** of multiple sequences. Tokens in one batch element never communicate with tokens in another batch element. The batch dimension is a parallelism axis only — it exists for GPU efficiency.

---

## Core Concepts

### What the batch dimension means

When `get_batch` returns `xb` of shape `[4, 8]`, this represents 4 independent sequences of length 8. These 4 sequences happen to be processed at the same time (in the same forward pass) because GPUs are good at parallel computation. But from the model's perspective, they are 4 completely separate problems.

The self-attention mechanism operates on each of the 4 sequences independently. Token 3 in batch element 0 never attends to token 3 in batch element 1 or any other batch element.

### Batched matrix multiply

`wei @ v` where `wei` has shape `[B, T, T]` and `v` has shape `[B, T, head_size]` performs:

```
out[b] = wei[b] @ v[b]   for each b in range(B)
```

Each batch element's attention weight matrix `wei[b]` is applied only to the value vectors from the same batch element `v[b]`. The batch dimension is never mixed.

### The analogy to the graph

Using the directed graph framing from Chapter 14: with `B=4, T=8`, there are not 32 nodes in one graph. There are **4 separate graphs, each with 8 nodes**. Nodes within the same graph can communicate (subject to the causal mask). Nodes across different graphs are completely isolated.

### Why this matters

Understanding this distinction matters for:

1. **Debugging shape errors**: if you accidentally flatten the batch and time dimensions before applying attention, you mix batch elements and lose the independence property.
2. **Memory and compute**: the batch dimension scales linearly (2× batch = 2× memory, approximately). The sequence dimension scales quadratically in attention (2× sequence = 4× memory for the attention matrix).
3. **Data parallelism**: in multi-GPU training, the batch is often split across GPUs (data parallelism). This works precisely because batch elements are independent.

---

## Technical Background

### Batched operations in PyTorch

PyTorch's `torch.bmm(A, B)` (batch matrix multiply) and `@` with 3D tensors both operate independently over the first dimension. For `A: [B, T, T]` and `B: [B, T, C]`:

```python
result[b] = A[b] @ B[b]   # for each b
```

This is equivalent to a loop over `b` but is parallelised on GPU hardware.

### Memory layout

A `[B, T, T]` attention matrix in float32 occupies `B × T × T × 4` bytes:

- `B=4, T=8`: 4 × 8 × 8 × 4 = 1,024 bytes (trivial)
- `B=64, T=256`: 64 × 256 × 256 × 4 = 16,777,216 bytes = 16 MB
- `B=64, T=1024`: 64 × 1024 × 1024 × 4 = 268,435,456 bytes = 256 MB

The quadratic scaling in `T` is why long context windows are expensive.

---

## Code Walkthrough

### Verifying batch independence

```python
import torch

B, T, C = 4, 8, 32
head_size = 16
x = torch.randn(B, T, C)

# Create a Head and run forward
from torch.nn import functional as F
import torch.nn as nn

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(C, head_size, bias=False)
        self.query = nn.Linear(C, head_size, bias=False)
        self.value = nn.Linear(C, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(T, T)))
    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * head_size**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        v = self.value(x)
        return wei @ v

head = Head(head_size)
out_full = head(x)            # [4, 8, 16]

# Process batch elements separately
out_b0 = head(x[0:1])        # [1, 8, 16]
out_b2 = head(x[2:3])        # [1, 8, 16]

# Verify: out_full[0] == out_b0[0], etc.
print(torch.allclose(out_full[0], out_b0[0], atol=1e-5))   # True
print(torch.allclose(out_full[2], out_b2[0], atol=1e-5))   # True
```

This confirms that processing all batch elements together or one at a time gives identical results.

---

## Implementation Details

- **`wei` shape**: `[B, T, T]` — separate attention weight matrix per batch element.
- **`v` shape**: `[B, T, head_size]` — separate value vectors per batch element.
- **`out = wei @ v`**: `[B, T, T] @ [B, T, head_size]` → `[B, T, head_size]`. Each `out[b]` uses only `wei[b]` and `v[b]`.
- **`tril` buffer**: shape `[block_size, block_size]`, broadcast across B. The same causal mask applies to all batch elements — this is correct because the masking is purely positional, not content-dependent.
- **Gradient isolation**: gradients from batch element 0's loss do not flow through batch element 1's computations. This is the mathematical foundation of data parallelism.

---

## Code Examples

```python
# Show that wei is [B, T, T] — separate per batch element
B, T, C, hs = 4, 8, 32, 16

key   = nn.Linear(C, hs, bias=False)
query = nn.Linear(C, hs, bias=False)

x = torch.randn(B, T, C)

k = key(x)     # [B, T, hs]
q = query(x)   # [B, T, hs]

# Batched matmul: each batch element has its own T×T attention matrix
wei = q @ k.transpose(-2, -1)   # [B, T, T]
print(wei.shape)   # torch.Size([4, 8, 8])

# Batch element 0's attention matrix
print(wei[0])      # [8, 8] — depends on x[0] only

# Batch element 1's attention matrix
print(wei[1])      # [8, 8] — depends on x[1] only

# These are different because x[0] != x[1]
print(torch.allclose(wei[0], wei[1]))   # False (almost certainly)
```

---

## Mermaid Diagrams

### Batch dimension as independent graphs

```mermaid
flowchart TD
    subgraph "Batch B=4"
        subgraph "Batch element 0"
            T0_0["T0"] & T1_0["T1"] & T2_0["..."] & T7_0["T7"]
        end
        subgraph "Batch element 1"
            T0_1["T0"] & T1_1["T1"] & T2_1["..."] & T7_1["T7"]
        end
        subgraph "Batch element 2"
            T0_2["T0"] & T1_2["..."] & T7_2["T7"]
        end
        subgraph "Batch element 3"
            T0_3["T0"] & T1_3["..."] & T7_3["T7"]
        end
    end
    NEVER["Tokens NEVER communicate\nacross batch elements"]
    style NEVER fill:#e74c3c,color:#fff
```

### Batched matrix multiply

```mermaid
flowchart LR
    WEI["wei: [B, T, T]\n[4, 8, 8]"] --> OUT["@"]
    V["v: [B, T, hs]\n[4, 8, 16]"] --> OUT
    OUT --> RESULT["out: [B, T, hs]\n[4, 8, 16]"]
    note["out[b] = wei[b] @ v[b]\nEach batch element independent"]
```

---

## Debugging Notes

- **Accidentally flattening B and T**: if you reshape `x` from `[B, T, C]` to `[B*T, C]` before attention, tokens from different batch elements become adjacent and may attend to each other. Never mix B and T before attention.
- **Broadcasting confusion with tril**: the `tril` buffer has shape `[block_size, block_size]`, not `[B, block_size, block_size]`. It broadcasts correctly across B in `masked_fill` because the condition `tril[:T, :T] == 0` broadcasts to `[B, T, T]` via PyTorch's broadcasting rules.
- **Data parallelism assumption**: multi-GPU data parallelism (DistributedDataParallel in PyTorch) splits the batch across GPUs. This is safe precisely because batch elements are independent. If you have any operation that mixes batch elements (e.g., batch norm over B), it must be handled carefully across GPUs.

---

## Practical Takeaways

1. The batch dimension `B` is a parallelism axis. It does not introduce any cross-sequence communication.
2. Each batch element has its own `[T, T]` attention matrix, computed from its own queries and keys.
3. Processing all batch elements together (batched) gives identical results to processing them one at a time — batch size does not affect output values.
4. The quadratic cost of attention is in `T` (sequence length), not in `B` (batch size). Doubling `T` quadruples the attention memory. Doubling `B` doubles it linearly.
5. Data parallelism across GPUs is valid precisely because batch elements are independent.

---

## Further Work

- Verify empirically that `model.forward(x[0:1])` and `model.forward(x)[0:1]` give the same result for your model.
- Profile memory usage as `B` and `T` are varied independently. Verify that memory scales linearly in `B` and quadratically in `T` for the attention matrix.
- Implement a cross-batch attention (deliberately mixing batch elements) and observe what happens to the model's outputs. This is never done in practice but instructive.
- Explain why batch norm (normalising statistics over B) is problematic in Transformer training, whereas layer norm (normalising over C) is not.
