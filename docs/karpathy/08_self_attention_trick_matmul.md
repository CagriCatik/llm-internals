# Chapter 08: The Trick in Self-Attention — Matrix Multiply as Weighted Aggregation

---

## Purpose

This chapter introduces the core mathematical trick that makes self-attention efficient: **a lower-triangular weight matrix multiplied by the token value matrix performs a batched weighted sum in a single GPU operation**. Karpathy builds up the insight step by step using a 3×3 toy example, showing how controlling the entries of the weight matrix controls which tokens contribute to each position's output. This is the mathematical foundation on which all subsequent attention versions are built.

---

## Core Concepts

### Matrix multiply as weighted sum

A matrix product `C = A @ B` where A is `[T, T]` and B is `[T, C]` produces `C` of shape `[T, C]`. Each row `i` of C is:

$$C[i, :] = \sum_{j} A[i, j] \cdot B[j, :]$$

This is a weighted sum of the rows of B, where the weights are the entries in row `i` of A.

By designing the matrix A carefully, we control which rows of B (which past tokens) contribute to each output position.

### Lower triangular weight matrix

For autoregressive attention, position `t` should only see positions `0` through `t`. This is enforced by making A **lower triangular**: all entries above the diagonal are zero.

```
A = [[1, 0, 0],
     [1, 1, 0],
     [1, 1, 1]]
```

The product `A @ B`:

- Row 0 of C: `1 * B[0]` — only token 0.
- Row 1 of C: `1 * B[0] + 1 * B[1]` — tokens 0 and 1.
- Row 2 of C: `1 * B[0] + 1 * B[1] + 1 * B[2]` — all three tokens.

This is a **sum**, not an average. To get an average, normalise each row of A to sum to 1.

### torch.tril

`torch.tril(torch.ones(T, T))` returns the lower triangular part of a T×T ones matrix. This is the starting point for the weight matrix.

Normalising rows: divide by the row sum with broadcasting:

```python
a = torch.tril(torch.ones(T, T))
a = a / a.sum(dim=1, keepdim=True)   # each row sums to 1
```

Result:
```
[[1.0000, 0.0000, 0.0000],
 [0.5000, 0.5000, 0.0000],
 [0.3333, 0.3333, 0.3333]]
```

### Batched matrix multiply

In the actual model, `x` has shape `[B, T, C]`. The weight matrix has shape `[T, T]`. PyTorch handles this with **batched matrix multiply**: broadcasting the `[T, T]` weight matrix across the batch dimension, applying the same causal averaging to each sequence in the batch independently.

Karpathy also notes that in self-attention, the weight matrix is **not shared across batch elements** — each batch element produces its own weight matrix based on its own key-query dot products. This is why `wei` has shape `[B, T, T]`, not `[T, T]`.

---

## Technical Background

### Weighted sum formulation

Define a weight matrix `W` of shape `[T, T]` where `W[t, s]` is the weight assigned by position `t` to position `s`. The output at position `t` is:

$$\text{out}[b, t, :] = \sum_{s=0}^{T-1} W[t, s] \cdot x[b, s, :]$$

For causal attention: `W[t, s] = 0` for all `s > t` (masking future tokens).
For uniform averaging: `W[t, s] = 1/(t+1)` for `s <= t`, 0 otherwise.
For self-attention: `W[t, s]` = softmax(`Q[t]` · `K[s]`^T / sqrt(head_size)) — data-dependent.

### torch.tril and masked_fill

Two equivalent ways to build the causal mask:

**Method 1** (direct normalisation):
```python
tril = torch.tril(torch.ones(T, T))
wei  = tril / tril.sum(dim=1, keepdim=True)
# Result: lower triangular with normalised rows
```

**Method 2** (masked_fill + softmax — used in self-attention):
```python
tril = torch.tril(torch.ones(T, T))
wei  = torch.zeros((T, T))
wei  = wei.masked_fill(tril == 0, float("-inf"))
wei  = F.softmax(wei, dim=-1)
# Result: same lower triangular normalised matrix
```

Method 2 is the version used in actual self-attention. The `-inf` values become 0 after softmax (since `exp(-inf) = 0`).

### Batched matmul in PyTorch

`torch.bmm(A, B)` performs batched matrix multiply where A is `[B, T, T]` and B is `[B, T, C]`, giving output `[B, T, C]`. The `@` operator (or `torch.matmul`) handles this automatically with broadcasting.

For weight matrix `wei` of shape `[T, T]`:
```python
# Broadcasting: PyTorch adds a batch dim and repeats across B
out = wei @ x     # [T, T] @ [B, T, C] → broadcast → [B, T, C]
```

For weight matrix `wei` of shape `[B, T, T]` (data-dependent, as in self-attention):
```python
out = wei @ x     # [B, T, T] @ [B, T, C] → [B, T, C]
```

---

## Code Walkthrough

### Toy example: 3×3 matmul

```python
import torch

# Toy example showing the pattern
torch.manual_seed(42)

a = torch.ones(3, 3)                   # [3, 3]
b = torch.randint(0, 10, (3, 2)).float()  # [3, 2]
c = a @ b                              # [3, 2]

# c[0,:] = sum of all rows of b (because a[0,:] = [1,1,1])
# This is NOT what we want — all positions see all others

# Lower triangular version
a = torch.tril(torch.ones(3, 3))       # [3, 3]
c = a @ b                              # [3, 2]
# c[0,:] = b[0,:] only (because a[0,:] = [1,0,0])
# c[1,:] = b[0,:] + b[1,:] (because a[1,:] = [1,1,0])
# c[2,:] = b[0,:] + b[1,:] + b[2,:] — sum, not average

# Normalise to get average
a = a / a.sum(dim=1, keepdim=True)     # [3, 3] — rows sum to 1
c = a @ b                              # [3, 2]
# c[0,:] = b[0,:]            (1 element)
# c[1,:] = (b[0,:]+b[1,:])/2 (2 elements, averaged)
# c[2,:] = (b[0,:]+b[1,:]+b[2,:])/3
```

### Applying to `[B, T, C]`

```python
B, T, C = 4, 8, 2
x = torch.randn(B, T, C)              # [4, 8, 2]

# Build weight matrix
wei = torch.tril(torch.ones(T, T))    # [8, 8]
wei = wei / wei.sum(dim=1, keepdim=True)  # [8, 8], rows sum to 1

# Batched matmul — PyTorch broadcasts wei across batch dim
xbow2 = wei @ x                       # [8, 8] @ [4, 8, 2] → [4, 8, 2]
```

### Verification against for-loop version

```python
# xbow from Chapter 07 (for-loop version)
# xbow2 from this chapter (matrix multiply version)
torch.allclose(xbow, xbow2)   # → True
```

---

## Implementation Details

- **Shape of wei**: `[T, T]` when the same weights apply to all batch elements. `[B, T, T]` when weights are data-dependent (self-attention).
- **`dim=1, keepdim=True`**: `keepdim=True` preserves the dimension for broadcasting. Without it, `sum` returns shape `[T]`, and division would broadcast incorrectly.
- **Broadcasting semantics**: `[T, T] @ [B, T, C]` → PyTorch adds a batch dimension to the left of `[T, T]` to get `[1, T, T]`, then broadcasts to `[B, T, T]`, then performs batched matmul to get `[B, T, C]`.
- **Numerical exactness**: `torch.allclose` uses a default tolerance of `atol=1e-8`. The matrix multiply and for-loop versions should agree to float32 precision.
- **`float("-inf")`**: Python's representation of negative infinity. In PyTorch, `float("-inf")` passed to `.masked_fill_` correctly fills positions with the IEEE 754 negative infinity value.

---

## Code Examples

```python
import torch
from torch.nn import functional as F

B, T, C = 4, 8, 2
torch.manual_seed(1337)
x = torch.randn(B, T, C)   # [4, 8, 2]

# ── Method 1: normalised lower triangular ─────────────────────
tril = torch.tril(torch.ones(T, T))          # [8, 8]
wei  = tril / tril.sum(dim=1, keepdim=True)  # [8, 8]
xbow_v1 = wei @ x                            # [4, 8, 2]

# ── Method 2: masked_fill + softmax ──────────────────────────
wei2 = torch.zeros((T, T))                           # [8, 8]
wei2 = wei2.masked_fill(tril == 0, float("-inf"))    # upper tri → -inf
wei2 = F.softmax(wei2, dim=-1)                       # softmax along rows
xbow_v2 = wei2 @ x                                  # [4, 8, 2]

# Both methods give identical results
assert torch.allclose(xbow_v1, xbow_v2)
print("Methods agree:", True)

# Inspect the weight matrix
print(wei)
# tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.5000, 0.5000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
#         ...
#         [0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250]])
```

---

## Mermaid Diagrams

### Weight matrix structure

```mermaid
flowchart TD
    subgraph "wei: [T, T] = [8, 8]"
        direction LR
        R0["row 0: [1, 0, 0, 0, 0, 0, 0, 0]"]
        R1["row 1: [½, ½, 0, 0, 0, 0, 0, 0]"]
        R2["row 2: [⅓, ⅓, ⅓, 0, 0, 0, 0, 0]"]
        R7["row 7: [⅛, ⅛, ⅛, ⅛, ⅛, ⅛, ⅛, ⅛]"]
    end
    subgraph "x: [B, T, C]"
        direction LR
        X0["token 0: [C]"]
        X1["token 1: [C]"]
        X2["token 2: [C]"]
        X7["token 7: [C]"]
    end
    R7 -->|"weighted sum\nall weights = ⅛"| OUT["xbow[b,7]: [C]"]
```

### Matmul as aggregation

```mermaid
flowchart LR
    A["wei\n[T, T]\nlower triangular\nnormalised"] --> C["@"]
    B["x\n[B, T, C]"] --> C
    C --> D["xbow\n[B, T, C]\ncausal running average"]
```

---

## Debugging Notes

- **Upper triangle not zeroed**: if you forget `torch.tril()` and use `torch.ones(T, T)`, all positions see all others including the future. The causal constraint is violated.
- **Rows don't sum to 1**: if you skip the normalisation step, the output values scale with the number of contributing tokens. Position 7 would be 8× larger than position 0 on average.
- **`keepdim=True` omitted**: `wei.sum(dim=1)` returns shape `[T]`. Dividing `[T, T] / [T]` broadcasts along the wrong dimension (columns instead of rows), giving incorrect normalisation.
- **Softmax over wrong dimension**: `F.softmax(wei, dim=0)` normalises over the token dimension (column-wise), meaning each past token's total weight across all future positions sums to 1 — not what you want. Always use `dim=-1` to normalise row-wise.
- **NaN from softmax of all -inf**: if an entire row of `wei` is `-inf` (which cannot happen with the triangular mask, since the diagonal is always 0), softmax would return NaN. This can happen if masking is applied incorrectly.

---

## Practical Takeaways

1. A lower-triangular normalised weight matrix, when left-multiplied against `x`, performs a causal running average. This is the basis of all attention mechanisms.
2. The key insight: by changing the *content* of the weight matrix (from uniform to data-dependent), you move from bag-of-words to self-attention.
3. `torch.tril` + softmax gives the same result as explicit normalisation, and naturally handles the `-inf` masking that zeroes out future positions.
4. Batched matrix multiply (`@` on `[B, T, T]` and `[B, T, C]`) is the GPU-friendly way to do this for all batch elements simultaneously.
5. The weight matrix shape `[B, T, T]` is the attention weight matrix. Its (t, s) entry tells position t how much to attend to position s.

---

## Further Work

- Implement a right-to-left (anti-causal) attention: create an upper triangular weight matrix and verify that position 0 can now see all future tokens.
- Create a "sliding window" weight matrix where each position can only see the last `k` tokens (diagonal band). Implement this with `torch.tril` and `torch.triu` combination.
- Implement the full batched version where `wei` has shape `[B, T, T]` and varies per batch element. Generate random `[B, T, T]` lower triangular matrices and verify the output shape.
- Measure GPU wall time for the for-loop version vs. the matmul version for `B=64, T=256, C=384`. How much faster is the matrix version?
