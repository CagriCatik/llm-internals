# Chapter 07: Version 1 — Averaging Past Context with For Loops

---

## Purpose

Before writing self-attention, Karpathy introduces the problem it solves and the simplest possible solution: a for-loop that computes the running average of all past token vectors. This is called the "bag of words" representation. It is computationally inefficient and informationally lossy, but it establishes the semantic goal — each token should summarise the context that came before it — and sets up the mathematical trick used in the next chapter.

---

## Core Concepts

### The communication problem

Tokens in a sequence need to communicate. Specifically, a token at position `t` must be able to gather information from tokens at positions `0, 1, ..., t-1` (and itself). But it must NOT see tokens at positions `t+1, t+2, ...` (the future), because those are what the model should predict.

This causal constraint is fundamental to autoregressive language modelling.

### Bag-of-words: the weakest form of aggregation

The simplest aggregation is an unweighted average: the representation at position `t` is the mean of all token vectors at positions `0` through `t`:

$$\text{xbow}[b, t, :] = \frac{1}{t+1} \sum_{s=0}^{t} x[b, s, :]$$

This is called a "bag of words" because:

- The averaging discards positional information — the model cannot tell whether a word appeared 2 steps ago or 7 steps ago.
- All past tokens are weighted equally — more recent tokens get no preference.
- It is a very lossy compression of the context.

Karpathy calls it "the weakest form of aggregation" and uses it purely as a pedagogical stepping stone. The rest of the chapter develops more efficient ways to compute this same average, leading naturally to self-attention in Chapter 13.

### The toy tensor

Karpathy works with a toy tensor `x` of shape `[B, T, C]` = `[4, 8, 2]` to make the values inspectable by eye. In the actual model, `C` will be `n_embed = 32` or larger.

---

## Technical Background

### For-loop averaging

```
for b in range(B):
    for t in range(T):
        xprev = x[b, :t+1, :]       # [t+1, C] — all tokens up to t
        xbow[b, t, :] = xprev.mean(0)  # [C] — mean over time
```

The slice `x[b, :t+1, :]` selects all time steps from 0 to t (inclusive) for batch element b. `.mean(0)` averages over the time dimension (dimension 0 of `xprev`), collapsing `[t+1, C]` to `[C]`.

### Computational cost

For a sequence of length T, this requires T averaging operations:

- Step t=0: average of 1 vector.
- Step t=1: average of 2 vectors.
- ...
- Step t=T-1: average of T vectors.

Total work: $\sum_{t=0}^{T-1} (t+1) \cdot C = O(T^2 C)$ operations. This is not parallelisable as written — the for loops must execute sequentially.

The matrix multiply trick (Chapter 08) achieves the same result in O(T²C) time but in a fully parallelised GPU operation.

### Information loss

The averaging discards spatial arrangement. If the sequence is "the cat sat", the average at the last position treats "the", "cat", and "sat" as equally important and equally recent. A real attention mechanism will learn to weight tokens differently based on content (the key-query dot product).

---

## Code Walkthrough

### Setup

```python
import torch

torch.manual_seed(1337)
B, T, C = 4, 8, 2
x = torch.randn(B, T, C)   # [4, 8, 2] — random toy data
```

### For-loop bag-of-words

```python
# xbow: bag-of-words representation
xbow = torch.zeros((B, T, C))  # [4, 8, 2]

for b in range(B):
    for t in range(T):
        xprev = x[b, :t+1, :]      # [t+1, C]
        xbow[b, t, :] = xprev.mean(0)  # [C]
```

### Inspecting results

```python
# Compare first batch element
print(x[0])      # original: each row is a 2D token
print(xbow[0])   # averages: row t is average of rows 0..t in x[0]

# At t=0: xbow[0,0] == x[0,0] (average of one element)
# At t=1: xbow[0,1] == (x[0,0] + x[0,1]) / 2
# At t=7: xbow[0,7] == mean of all 8 rows of x[0]
```

Karpathy prints both and verifies this relationship by eye.

---

## Implementation Details

- **`x` shape**: `[B, T, C]` = `[4, 8, 2]`. B is batch size, T is time/sequence length, C is channel dimension.
- **`xbow` initialisation**: `torch.zeros((B, T, C))` — pre-allocated output tensor. Overwritten position by position.
- **Slice `x[b, :t+1, :]`**: end index `t+1` is exclusive in Python, so `:t+1` selects indices 0 through t inclusive. At `t=0`, this is `x[b, 0:1, :]` = the single first token.
- **`.mean(0)`**: averages over dimension 0 (the time dimension of `xprev`). Result shape: `[C]`.
- **No gradient tracking**: this is a toy computation done outside a neural network module. No `.requires_grad`.
- **Inefficiency**: the nested for loops in Python are extremely slow compared to PyTorch C++/CUDA operations. For B=4, T=8, C=2, this is not noticeable. At production scale (B=64, T=256, C=384), Python for loops are completely unusable.

---

## Code Examples

```python
import torch
torch.manual_seed(1337)

B, T, C = 4, 8, 2
x    = torch.randn(B, T, C)          # [4, 8, 2]
xbow = torch.zeros_like(x)           # [4, 8, 2]

for b in range(B):
    for t in range(T):
        xprev = x[b, :t+1, :]        # [t+1, 2]
        xbow[b, t] = xprev.mean(0)   # [2]

# Verify: at t=0, xbow[b,0] == x[b,0]
assert torch.allclose(xbow[:, 0, :], x[:, 0, :])

# At t=1, xbow[b,1] == (x[b,0] + x[b,1]) / 2
for b in range(B):
    expected = (x[b, 0] + x[b, 1]) / 2
    assert torch.allclose(xbow[b, 1], expected, atol=1e-6)

print("Bag-of-words averaging verified.")
```

---

## Mermaid Diagrams

### Causal context flow

```mermaid
flowchart LR
    T0["token 0\n[C]"] --> A0["xbow[0]\n= x[0]"]
    T0 & T1["token 1\n[C]"] --> A1["xbow[1]\n= mean(x[0],x[1])"]
    T0 & T1 & T2["token 2\n[C]"] --> A2["xbow[2]\n= mean(x[0..2])"]
    T0 & T1 & T2 & T3["..."] --> A3["xbow[7]\n= mean(x[0..7])"]

    note["Each position sees only\npast + current tokens\n(causal constraint)"]
```

### For-loop averaging: tensor shapes

```mermaid
flowchart TD
    A["x: [B, T, C]\n[4, 8, 2]"] --> B["for b in range(B)\nfor t in range(T)"]
    B --> C["xprev = x[b, :t+1, :]\n[t+1, 2]"]
    C --> D["xprev.mean(0)\n[2]"]
    D --> E["xbow[b, t, :] = ...\n[2] stored"]
    E --> F["xbow: [B, T, C]\n[4, 8, 2]"]
```

---

## Debugging Notes

- **Off-by-one in slice**: `x[b, :t, :]` (without `+1`) selects positions 0 to t-1, excluding the current token. Result: `xbow[b, 0]` would be an average over zero elements (undefined). Always use `:t+1` to include the current position.
- **`mean(0)` vs `mean(1)`**: `mean(0)` averages over the first dimension of `xprev` (the time dimension, size `t+1`). `mean(1)` would average over the channel dimension (size 2) — completely wrong.
- **Shape of `xprev` at t=0**: `x[b, :1, :]` has shape `[1, C]`, not `[C]`. The `.mean(0)` reduces it to `[C]` correctly. Do not accidentally call `.mean()` without specifying the dimension — that would average all elements into a scalar.
- **Writing to `xbow[b, t]` vs `xbow[b, t, :]`**: both work in PyTorch — the explicit `:` is optional when assigning a 1D tensor to a 2D slice.
- **This is not backpropagatable as written**: the for-loop runs on Python CPU. It is a demonstration, not a training component. The matrix multiply version (Chapter 08) is what goes into the model.

---

## Practical Takeaways

1. The communication goal of self-attention is: each token at position `t` should be able to aggregate information from positions `0` through `t`, but not from `t+1` onwards.
2. The simplest aggregation is an unweighted average — "bag of words." It is lossy (loses positional information) and slow (Python for loops).
3. The output shape of the aggregation is the same as the input: `[B, T, C]`. This is a key invariant — the Transformer block transforms a `[B, T, C]` tensor into another `[B, T, C]` tensor of the same shape.
4. At position `t=0`, the aggregation returns just the token itself (average of one element). At `t=T-1`, it is the average of all tokens.
5. The for-loop version exists only to make the semantics clear. Never use Python for loops over sequence length in production code.

---

## Further Work

- Implement a weighted bag of words: instead of equal weights, weight each past token by its recency (e.g., weight `s` at time `t` gets weight proportional to `1/(t-s+1)`). What shape does the weight tensor need to be?
- Verify that `xbow[b, t]` is a convex combination of `x[b, 0..t]` (all weights positive, sum to 1). Is this guaranteed by the averaging operation?
- What is the computational complexity of the for-loop version? Of the matrix multiply version (Chapter 08)? How do they compare for `T = 1024`?
- Implement the for-loop version using `torch.cumsum` and division by a linearly growing count. Is this equivalent to the for-loop? Verify with `torch.allclose`.
