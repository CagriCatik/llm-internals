# Chapter 09: Version 2 — Using Matrix Multiply

---

## Purpose

This chapter rewrites the for-loop bag-of-words aggregation from Chapter 07 as a vectorised matrix multiply operation, achieving identical results but in a form that runs efficiently on GPUs. Karpathy verifies the equivalence using `torch.allclose` and explains how the batched matrix multiply works. This is "Version 2" of the aggregation — the direct numerical equivalent of Version 1, just faster.

---

## Core Concepts

### Vectorising the for loop

The for-loop from Chapter 07 computes, for each batch element `b` and each time step `t`, the mean of `x[b, 0:t+1, :]`. This is equivalent to a matrix multiply where:

- The left matrix (weights `wei`) has shape `[T, T]` and is lower triangular with normalised rows.
- The right matrix is `x` of shape `[B, T, C]`.

The result `wei @ x` has shape `[B, T, C]` and is identical to `xbow` from the for-loop.

### Why this is important

PyTorch operations like `@` (matmul) are implemented as BLAS calls (cuBLAS on GPU). They run thousands of times faster than equivalent Python for loops because:

- They are parallelised across all matrix entries simultaneously.
- They use hardware-optimised matrix multiplication kernels (tensor cores on modern NVIDIA GPUs).
- They avoid Python interpreter overhead.

### xbow2 vs xbow

Karpathy names the matrix multiply output `xbow2` to distinguish it from `xbow` (for-loop version). After calling `torch.allclose(xbow, xbow2)`, he confirms they are numerically identical (up to floating-point precision).

---

## Technical Background

### Batched matrix multiply semantics

For a 2D weight matrix `wei` of shape `[T, T]` and a 3D input `x` of shape `[B, T, C]`:

```
wei @ x
```

PyTorch broadcasts `wei` to `[B, T, T]` (adding a batch dimension of size 1 and repeating B times), then performs the batched matrix multiply:

$$\text{out}[b, t, :] = \sum_{s=0}^{T-1} \text{wei}[t, s] \cdot x[b, s, :]$$

Since `wei` is lower triangular with normalised rows, `wei[t, s] = 0` for `s > t` and `wei[t, s] = 1/(t+1)` for `s <= t`. This exactly computes the running average.

### Shape tracking

| Tensor | Shape | Description |
|---|---|---|
| `tril` | `[T, T]` | Lower triangular ones |
| `wei` | `[T, T]` | Normalised lower triangular |
| `x` | `[B, T, C]` | Input token representations |
| `xbow2` | `[B, T, C]` | Causal running average (output) |

The output shape `[B, T, C]` is the same as the input — the aggregation does not change the shape.

### torch.allclose

`torch.allclose(a, b, atol=1e-6, rtol=1e-5)` checks that:
$$|a - b| \leq \text{atol} + \text{rtol} \cdot |b|$$

element-wise. This is the standard way to verify numerical equivalence of two different implementations that may have floating-point rounding differences.

---

## Code Walkthrough

### Building the weight matrix

```python
import torch
from torch.nn import functional as F

B, T, C = 4, 8, 2
torch.manual_seed(1337)
x = torch.randn(B, T, C)   # [4, 8, 2]

# Build normalised lower triangular weight matrix
tril = torch.tril(torch.ones(T, T))           # [8, 8]
wei  = tril / tril.sum(dim=1, keepdim=True)   # [8, 8]
```

The weight matrix looks like:

```
[[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
 [0.5000, 0.5000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
 [0.3333, 0.3333, 0.3333, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
 ...
 [0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250]]
```

### Matrix multiply

```python
xbow2 = wei @ x     # [8, 8] @ [4, 8, 2] → [4, 8, 2]

# Verify against for-loop version
torch.allclose(xbow, xbow2)   # True
```

### Inspecting the output

```python
# First batch element, first few rows
print(xbow[0])    # for-loop version
print(xbow2[0])   # matrix multiply version
# Should be identical
```

---

## Implementation Details

- **`wei` dtype**: `torch.float32` (the default for `torch.ones`). If `x` is float32, the matmul result is float32.
- **`wei` device**: must match the device of `x`. If `x` is on CUDA, create `tril` and `wei` on CUDA too: `torch.tril(torch.ones(T, T, device=device))`.
- **Broadcasting in `@`**: PyTorch's `@` operator handles the `[T, T] @ [B, T, C]` broadcasting automatically. The 2D weight matrix is treated as if it were `[1, T, T]` and broadcast to `[B, T, T]`.
- **Contiguity**: if `x` is not contiguous in memory (e.g., after a transpose), `@` may internally call `.contiguous()`. Prefer contiguous tensors for maximum efficiency.
- **Gradient flow**: `wei @ x` is a differentiable operation. Gradients flow through both `wei` and `x`. In the for-loop version, no gradients flow (plain Python loops). This is one reason the matrix version is used in the model.

---

## Code Examples

```python
import torch

torch.manual_seed(1337)
B, T, C = 4, 8, 2
x = torch.randn(B, T, C)   # [4, 8, 2]

# ── For-loop version (Version 1) ──────────────────────────────
xbow = torch.zeros(B, T, C)   # [4, 8, 2]
for b in range(B):
    for t in range(T):
        xbow[b, t] = x[b, :t+1].mean(0)

# ── Matrix multiply version (Version 2) ──────────────────────
tril = torch.tril(torch.ones(T, T))              # [8, 8]
wei  = tril / tril.sum(dim=1, keepdim=True)      # [8, 8]
xbow2 = wei @ x                                  # [4, 8, 2]

# ── Verify equivalence ────────────────────────────────────────
print(torch.allclose(xbow, xbow2))   # True

# ── Inspect ───────────────────────────────────────────────────
b_idx = 0
print("For-loop result (batch 0):")
print(xbow[b_idx])
print("Matmul result (batch 0):")
print(xbow2[b_idx])
```

---

## Mermaid Diagrams

### Shape flow through matrix multiply

```mermaid
flowchart LR
    A["wei\n[T, T] = [8, 8]\nnormalised lower triangular"] --> C["@\nbatched matmul"]
    B["x\n[B, T, C] = [4, 8, 2]"] --> C
    C --> D["xbow2\n[B, T, C] = [4, 8, 2]\ncausal running average"]

    note["Broadcasting: [8,8] treated as [1,8,8]\nexpanded to [4,8,8]\nthen matmul with [4,8,2]"]
```

### Version comparison

```mermaid
flowchart TD
    subgraph "Version 1: For Loop"
        A1["Python nested loops\nO(B×T) iterations\nCPU only\nNot differentiable in graph"]
    end
    subgraph "Version 2: Matrix Multiply"
        A2["PyTorch @\nSingle BLAS call\nGPU-parallelised\nFully differentiable"]
    end
    A1 -->|"torch.allclose"| EQ["Numerically equivalent\nresults"]
    A2 -->|"torch.allclose"| EQ
```

---

## Debugging Notes

- **Shape error `[T, T] @ [B, T, C]`**: if `wei` has shape `[T, T]` and `x` has shape `[B, T, C]`, PyTorch correctly broadcasts the 2D matrix across the batch. But if `x` is transposed or otherwise reshaped, the matmul may fail. Check `x.shape` before `wei @ x`.
- **Float32 precision in `allclose`**: the for-loop and matmul versions may differ by tiny floating-point amounts (~1e-7). Use `atol=1e-5` in `torch.allclose` to account for this. The default `atol=1e-8` may sometimes fail due to floating-point summation order.
- **`wei` not moved to device**: if `x` is on CUDA but `wei` is on CPU, the `@` operator raises a device mismatch error. Always create `tril` on the same device as `x`.
- **Integer `tril`**: `torch.tril(torch.ones(T, T))` returns float32. Calling `.sum()` on an integer tensor and dividing would produce integer division (zero for most entries). Always use float tensors.

---

## Practical Takeaways

1. The for-loop averaging and the normalised lower-triangular matmul are numerically equivalent. Always prefer the matmul.
2. `torch.allclose` is the correct tool for verifying two implementations give the same numerical result.
3. Broadcasting in PyTorch allows a 2D weight matrix to be applied to a 3D input tensor without explicit expansion — but be aware of what dimension is being broadcast.
4. The output of this aggregation has the same shape as the input `[B, T, C]`. This is a fundamental property of all attention mechanisms.
5. At this point, `wei` is fixed (determined by position, not by content). The next step (softmax, then key-query) makes `wei` data-dependent.

---

## Further Work

- Time both implementations for large tensors: `B=64, T=512, C=256`. Use `torch.cuda.synchronize()` before and after timing to get accurate GPU timings.
- Extend the matrix multiply to work with `wei` of shape `[B, T, T]` where each batch element has different weights. Create random lower-triangular weight matrices and verify the batched matmul works correctly.
- Implement the same computation using `torch.einsum("ts,btc->bsc", wei, x)`. Verify this matches the `@` version.
- Write a custom CUDA kernel (or use `triton`) for the lower-triangular weighted sum. How does performance compare to cuBLAS matmul?
