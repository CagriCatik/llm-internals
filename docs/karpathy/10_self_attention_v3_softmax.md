# Chapter 10: Version 3 — Adding Softmax

---

## Purpose

This chapter introduces softmax as the mechanism for computing the normalised weight matrix. Instead of directly dividing by the row sum, the weight matrix starts as zeros, has future positions filled with `-inf`, and is then passed through softmax. This is the exact form used in self-attention. The chapter also previews the key insight: the zeros in the weight matrix will eventually be replaced by data-dependent affinities (key-query dot products), making the aggregation content-aware.

---

## Core Concepts

### Why softmax instead of direct normalisation

Both methods produce a lower triangular matrix with rows summing to 1. The critical difference is what happens when you replace the zeros with arbitrary values:

- **Direct normalisation**: you would have to re-normalise the entire row whenever you change an entry. Complex to differentiate.
- **Softmax**: takes raw scores (logits), exponentiation naturally converts them to non-negative values, and dividing by the sum normalises. Future positions are set to `-inf`, which softmax maps to exactly 0. Past positions take any real value and compete via softmax.

Softmax is the natural choice because it is smooth (differentiable everywhere), converts arbitrary real scores to a probability distribution, and handles the masking cleanly.

### The three-step construction

1. **Initialise**: `wei = torch.zeros((T, T))` — uniform weights (all zeros = equal log-probability before softmax).
2. **Mask**: `wei = wei.masked_fill(tril == 0, float("-inf"))` — set future positions to negative infinity.
3. **Normalise**: `wei = F.softmax(wei, dim=-1)` — apply softmax row-wise.

Result: identical to the normalised lower triangular matrix from Version 2.

### Affinity preview

Karpathy explicitly states the key preview for self-attention: **the zeros in `wei` are not fixed.** In the final version, they will be replaced by data-dependent scores — the dot product of a query vector (what am I looking for?) with key vectors (what do each of you contain?). These scores become the affinities, and softmax normalises them into attention weights.

The `-inf` masking ensures that even after replacing zeros with data-dependent scores, future positions can never attend to current positions.

---

## Technical Background

### Softmax and the -inf trick

For a row of logits $[a_1, a_2, \ldots, a_T]$ where some entries are $-\infty$:

$$\text{softmax}(a)_i = \frac{e^{a_i}}{\sum_j e^{a_j}}$$

Since $e^{-\infty} = 0$, entries with $-\infty$ logits contribute zero to both the numerator and denominator. The result is a probability distribution over only the finite entries.

This is numerically stable because PyTorch's softmax implementation subtracts the maximum value before exponentiation (to avoid overflow), and $-\infty$ minus any finite value is still $-\infty$.

### Starting from zeros

When all non-masked entries of `wei` are 0:

$$\text{softmax}([0, \ldots, 0, -\infty, \ldots, -\infty])_i = \frac{1}{t+1} \text{ for } i \leq t, \text{ else } 0$$

This is exactly the uniform average. So Version 3 with zeros produces the same result as Version 2.

### Future of the zeros

In self-attention (Chapter 13), the zeros are replaced by:

$$\text{wei}[t, s] = Q[b, t, :] \cdot K[b, s, :] \quad \text{for } s \leq t$$

These scores can be large positive or large negative numbers. After masking and softmax, they become the attention weights — a data-dependent weighted average.

---

## Code Walkthrough

### Version 3: masked_fill + softmax

```python
import torch
from torch.nn import functional as F

B, T, C = 4, 8, 2
torch.manual_seed(1337)
x = torch.randn(B, T, C)   # [4, 8, 2]

# Causal mask
tril = torch.tril(torch.ones(T, T))   # [8, 8]

# Step 1: start from zeros (uniform affinities)
wei = torch.zeros((T, T))             # [8, 8]

# Step 2: mask future positions
wei = wei.masked_fill(tril == 0, float("-inf"))
# wei now has -inf above the diagonal
# [[0.,   -inf, -inf, -inf, -inf, -inf, -inf, -inf],
#  [0.,   0.,   -inf, -inf, -inf, -inf, -inf, -inf],
#  ...
#  [0.,   0.,   0.,   0.,   0.,   0.,   0.,   0.  ]]

# Step 3: softmax normalisation
wei = F.softmax(wei, dim=-1)          # [8, 8]
# Now identical to the normalised tril from Version 2

# Apply to x
xbow3 = wei @ x                       # [4, 8, 2]
```

### Verification

```python
torch.allclose(xbow, xbow3)   # True — identical to for-loop version
torch.allclose(xbow2, xbow3)  # True — identical to matmul version
```

### Inspecting the masked wei

```python
# Before softmax:
print(wei[:3, :3])
# tensor([[0., -inf, -inf],
#         [0., 0.,  -inf],
#         [0., 0.,  0.  ]])

# After softmax:
print(F.softmax(wei, dim=-1)[:3, :3])
# tensor([[1.0000, 0.0000, 0.0000],
#         [0.5000, 0.5000, 0.0000],
#         [0.3333, 0.3333, 0.3333]])
```

---

## Implementation Details

- **`masked_fill` vs `masked_fill_`**: `masked_fill` returns a new tensor; `masked_fill_` modifies in-place. For constructing the weight matrix, either works. In the self-attention `Head` module, `masked_fill_` is typically used for memory efficiency.
- **`tril == 0`**: the condition selects the upper triangular part (including the strict upper triangle). Positions on the diagonal have `tril == 1`, so they are NOT masked.
- **`dim=-1` in softmax**: normalise along the last dimension (across keys for each query). Using `dim=-2` or `dim=0` would give incorrect results.
- **`float("-inf")` vs `torch.finfo(x.dtype).min`**: using `-inf` is cleaner. `torch.finfo(torch.float32).min` is approximately $-3.4 \times 10^{38}$, which effectively behaves like $-\infty$ in softmax but is finite.
- **dtype consistency**: `torch.zeros((T, T))` creates a float32 tensor. `masked_fill` requires the fill value to be of a compatible type; `float("-inf")` is a Python float, which PyTorch automatically converts to float32.
- **`wei @ x` shape**: `[T, T] @ [B, T, C]` broadcasts to `[B, T, C]`. The weight matrix is the same for all batch elements here (since it starts from zeros).

---

## Code Examples

```python
import torch
from torch.nn import functional as F

B, T, C = 4, 8, 2
torch.manual_seed(1337)
x    = torch.randn(B, T, C)           # [4, 8, 2]
tril = torch.tril(torch.ones(T, T))   # [8, 8]

# Version 3: softmax-based normalisation
wei  = torch.zeros(T, T)              # [8, 8], all zeros
wei  = wei.masked_fill(tril == 0, float("-inf"))  # [8, 8], upper tri = -inf
wei  = F.softmax(wei, dim=-1)         # [8, 8], normalised
xbow3 = wei @ x                       # [4, 8, 2]

# All three versions agree
assert torch.allclose(xbow, xbow3, atol=1e-5)   # vs for-loop
assert torch.allclose(xbow2, xbow3, atol=1e-5)  # vs matmul

# ── Preview: data-dependent affinities ────────────────────────
# Imagine we replace zeros with data-dependent scores:
# wei_raw = Q @ K.T / sqrt(head_size)  [B, T, T]
# wei = wei_raw.masked_fill(tril == 0, float("-inf"))
# wei = F.softmax(wei, dim=-1)         [B, T, T]
# This is exactly what Chapter 13 implements.
```

---

## Mermaid Diagrams

### Three-step weight construction

```mermaid
flowchart TD
    A["torch.zeros(T, T)\nwei: [T, T]\nall zeros"] --> B["masked_fill\ntril == 0 → -inf\nwei: [T, T]"]
    B --> C["F.softmax(dim=-1)\nnormalise rows\nwei: [T, T]"]
    C --> D["wei @ x\n[T,T] @ [B,T,C] → [B,T,C]"]

    A2["Future: replace zeros\nwith Q @ K.T scores\n[B, T, T]"] --> B
    note["Key insight: the zeros\nare placeholders for\ndata-dependent scores"]
```

### Evolution of attention weight matrix

```mermaid
flowchart LR
    subgraph "Version 1 (for loop)"
        V1["explicit loops\ncomputes averages directly"]
    end
    subgraph "Version 2 (matmul)"
        V2["tril / row_sum @ x\nnormalised lower tri"]
    end
    subgraph "Version 3 (softmax)"
        V3["zeros → masked_fill(-inf)\n→ softmax → @ x\nready for data-dependent scores"]
    end
    subgraph "Version 4 (self-attention)"
        V4["Q@K.T/sqrt(d)\n→ masked_fill(-inf)\n→ softmax → @ V"]
    end
    V1 -->|same result| V2 -->|same result| V3 -->|replace zeros with scores| V4
```

---

## Debugging Notes

- **NaN in softmax output**: if all entries in a row are `-inf` (which cannot happen with the triangular mask since the diagonal is always 0), softmax returns NaN. If you accidentally mask the diagonal too, row 0 would have all `-inf` and produce NaN. Check that `tril` keeps the diagonal ones.
- **Upper triangle non-zero after masking**: if `masked_fill` is applied with the wrong condition (e.g., `tril != 0` instead of `tril == 0`), the lower triangle gets masked and the upper triangle stays at zero — the exact opposite of what you want.
- **`dim=-1` vs `dim=1`**: for a 2D `wei`, `dim=-1` and `dim=1` are equivalent. But when `wei` becomes 3D `[B, T, T]` in self-attention, `dim=-1` correctly refers to the last dimension (keys), while `dim=1` would refer to the query dimension.
- **Float64 vs Float32**: if `x` is float64 but `wei` is float32, the matmul may cast or fail. Keep all tensors at the same dtype.
- **`masked_fill` on non-contiguous tensor**: if `wei` is not contiguous after some operations, `masked_fill_` (in-place) may fail. Use `masked_fill` (out-of-place) as a safe alternative.

---

## Practical Takeaways

1. The three-step process (zeros → masked_fill(-inf) → softmax) is the canonical way to implement causal attention masking in PyTorch.
2. `-inf` positions become exactly 0 in the softmax output, cleanly eliminating future token contributions.
3. Replacing zeros with data-dependent scores (key-query dot products) is the only change needed to go from this uniform average to full self-attention.
4. The `tril == 0` condition selects positions that should be masked (future tokens). Always verify this selects the correct positions.
5. `F.softmax(wei, dim=-1)` normalises over the last dimension — the "key" dimension. This produces a probability distribution over past tokens for each query position.

---

## Further Work

- Show algebraically that `softmax([0, 0, ..., 0, -inf, ..., -inf])` (with k finite zeros) equals `[1/k, 1/k, ..., 1/k, 0, ..., 0]`.
- Implement a "lookahead" version (encoder attention): remove the masking step (`masked_fill`). What does `wei` look like? How does generation change?
- Replace zeros with random values and apply masking + softmax. Verify the output rows sum to 1 and all entries are non-negative.
- Implement the same softmax-based computation using `torch.where` instead of `masked_fill`. Compare performance and readability.
