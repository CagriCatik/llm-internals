# Chapter 13: The Crux — Version 4: Self-Attention

---

## Purpose

This is the central chapter of the entire video. Karpathy implements a single **self-attention head** — the mechanism that makes GPT work. Every mathematical concept from Chapters 07–10 converges here. The key insight is that instead of uniform averaging (Chapters 07–10), the weight matrix is now **data-dependent**: tokens compute query vectors ("what am I looking for?") and key vectors ("what do I contain?"), and the attention weights are determined by dot products between queries and keys. Tokens also emit value vectors ("what I will communicate") that are aggregated according to the attention weights.

---

## Core Concepts

### Self-attention: the core intuition

Each token at position `t` must decide: of all the tokens in my past, which ones are most relevant to what I'm trying to predict? Self-attention solves this by having each token emit:

- **Query** `q[t]`: "I am looking for information about X."
- **Key** `k[s]`: "I contain information about Y."
- **Affinity**: `q[t] · k[s]` — how aligned are what t is looking for and what s contains?
- **Value** `v[s]`: "If you attend to me, here is what I will give you."

The output at position `t` is a weighted sum of value vectors, where the weights are the softmaxed affinities between `t`'s query and all past keys.

### Query, Key, Value projections

Three linear layers (without bias) project the input `x` of shape `[B, T, n_embed]` to:

- `q = x @ W_q` → `[B, T, head_size]`
- `k = x @ W_k` → `[B, T, head_size]`
- `v = x @ W_v` → `[B, T, head_size]`

These are **all produced from the same source** `x`. This is the "self" in self-attention — the queries, keys, and values all come from the same set of tokens, not from an external source.

### Attention weight computation

```
wei = q @ k.transpose(-2, -1)   # [B, T, T]
```

The matrix multiply between queries `[B, T, head_size]` and transposed keys `[B, head_size, T]` gives `[B, T, T]`. Element `wei[b, t, s]` is the dot product between query of token `t` and key of token `s` in batch element `b`.

This is then:

1. **Scaled** by `1/sqrt(head_size)` (explained in Chapter 19).
2. **Masked**: future positions set to `-inf`.
3. **Softmaxed**: converted to a probability distribution.
4. **Applied**: `wei @ v` → `[B, T, head_size]`.

### The value vector

The output aggregates values, not raw `x`. This is important because:

- `x` is "private" to each token — it's what the token IS.
- `v` is what the token chooses to COMMUNICATE to others that attend to it.

In the current implementation, `v = x @ W_v` — the value is a linear transformation of `x`. In principle, `v` could encode a completely different aspect of the token than its key.

---

## Technical Background

### Full attention formula

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

where:

- $Q \in \mathbb{R}^{B \times T \times d_k}$ — queries
- $K \in \mathbb{R}^{B \times T \times d_k}$ — keys
- $V \in \mathbb{R}^{B \times T \times d_v}$ — values
- $d_k$ = `head_size` — the query/key dimension (also called `dk` in the paper)
- The scaling by $1/\sqrt{d_k}$ controls variance (see Chapter 19)
- The softmax is applied row-wise (over the key dimension)
- The causal mask zeroes out future positions

For causal (decoder) attention: softmax is applied only over `s <= t`.

### Transpose semantics

`k.transpose(-2, -1)`:

- `k` shape: `[B, T, head_size]`
- After transpose: `[B, head_size, T]`
- `q @ k.T`: `[B, T, head_size] @ [B, head_size, T]` → `[B, T, T]`

The `-2` and `-1` refer to the second-to-last and last dimensions respectively. This is the standard way to transpose the last two dimensions of a batched tensor.

### The tril buffer

The causal mask (lower-triangular matrix) is registered as a **buffer**:

```python
self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
```

A buffer is a tensor that:

- Is not a parameter (not updated by the optimiser).
- Is moved to the device with the model (`model.to(device)` moves buffers too).
- Is included in `state_dict()` (saved and loaded with the model).

---

## Code Walkthrough

### The Head class

```python
class Head(nn.Module):
    """Single head of self-attention."""

    def __init__(self, head_size):
        super().__init__()
        # Linear projections (no bias)
        self.key   = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        # Causal mask: lower triangular, not a parameter
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )   # [block_size, block_size]

    def forward(self, x):
        B, T, C = x.shape   # C = n_embed

        # Compute key and query projections
        k = self.key(x)     # [B, T, head_size]
        q = self.query(x)   # [B, T, head_size]

        # Attention scores (affinities)
        # [B, T, head_size] @ [B, head_size, T] → [B, T, T]
        wei = q @ k.transpose(-2, -1)   # [B, T, T]

        # Scale to control variance
        wei = wei * (C ** -0.5)          # [B, T, T]

        # Causal mask: future tokens cannot attend
        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )   # [B, T, T]

        # Softmax normalisation: each row → probability distribution
        wei = F.softmax(wei, dim=-1)     # [B, T, T]

        # Aggregate values
        v = self.value(x)                # [B, T, head_size]
        out = wei @ v                    # [B, T, T] @ [B, T, head_size] → [B, T, head_size]

        return out   # [B, T, head_size]
```

### Plugging Head into the model

```python
class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        # Single head of self-attention with head_size = n_embed
        self.sa_head = Head(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)               # [B, T, n_embed]
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=device)
        )                                                       # [T, n_embed]
        x       = tok_emb + pos_emb                            # [B, T, n_embed]

        # Self-attention
        x       = self.sa_head(x)                              # [B, T, n_embed]

        logits  = self.lm_head(x)                              # [B, T, vocab_size]

        # Loss (same as before)
        ...
```

### Training result

After adding the single self-attention head:

- Previous (bigram + positional embed): loss ~2.5
- With single self-attention head: loss ~2.4

A small but measurable improvement. The head is using context beyond the current token.

---

## Implementation Details

- **`head_size = n_embed`**: initially, the single head uses the full `n_embed` dimension as the head size. When multi-head attention is added (Chapter 21), `head_size = n_embed // num_heads`.
- **`bias=False` in projections**: the key, query, and value projections typically omit bias terms. This is a convention from the original Transformer paper and most GPT implementations.
- **`self.tril[:T, :T]`**: the tril buffer is created with size `[block_size, block_size]`, but during a forward pass `T <= block_size`. Slicing `[:T, :T]` adapts it to the actual sequence length.
- **`wei * (C ** -0.5)`**: Karpathy uses `C` (which is `n_embed` inside `forward`'s `B, T, C = x.shape`) as the scaling factor. In the `Head` class, this should be `head_size ** -0.5`. The scaling prevents attention weights from becoming too extreme before softmax.
- **`register_buffer`**: without this, moving the model to CUDA (`model.to(device)`) would not move `tril`. The buffer would stay on CPU, causing a device mismatch in `masked_fill`.
- **Learning rate reduction**: Karpathy lowers the learning rate for the self-attention version from `1e-3` to `1e-3` initially, but notes in the script that self-attention does not tolerate very high learning rates.

---

## Code Examples

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

n_embed    = 32
block_size = 8
head_size  = 16   # typically n_embed // num_heads

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):
        B, T, C = x.shape                              # C = n_embed

        k = self.key(x)                                # [B, T, head_size]
        q = self.query(x)                              # [B, T, head_size]

        # Attention scores
        wei = q @ k.transpose(-2, -1) * head_size**-0.5
        # [B, T, head_size] @ [B, head_size, T] → [B, T, T]
        # scaled by 1/sqrt(head_size)

        # Causal mask
        wei = wei.masked_fill(
            self.tril[:T, :T] == 0, float("-inf")
        )                                              # [B, T, T]

        # Softmax
        wei = F.softmax(wei, dim=-1)                   # [B, T, T]

        # Value aggregation
        v   = self.value(x)                            # [B, T, head_size]
        out = wei @ v                                  # [B, T, head_size]
        return out

# Test
x   = torch.randn(4, 8, n_embed)   # [B=4, T=8, C=32]
h   = Head(head_size)
out = h(x)
print(out.shape)   # [4, 8, 16]
```

---

## Mermaid Diagrams

### Full self-attention head diagram

```mermaid
flowchart TD
    X["x: [B, T, n_embed]"] --> K["key linear\nW_k: [n_embed, head_size]"]
    X --> Q["query linear\nW_q: [n_embed, head_size]"]
    X --> V["value linear\nW_v: [n_embed, head_size]"]

    K --> KO["k: [B, T, head_size]"]
    Q --> QO["q: [B, T, head_size]"]
    V --> VO["v: [B, T, head_size]"]

    QO & KO --> DOT["q @ k.T\n[B,T,head_size] @ [B,head_size,T]\nwei: [B, T, T]"]
    DOT --> SCALE["* 1/√head_size\n[B, T, T]"]
    SCALE --> MASK["masked_fill upper tri → -inf\n[B, T, T]"]
    MASK --> SOFT["softmax(dim=-1)\n[B, T, T]\nrows sum to 1"]
    SOFT & VO --> AGG["wei @ v\n[B,T,T] @ [B,T,head_size]\nout: [B, T, head_size]"]

    style X fill:#4a90d9,color:#fff
    style AGG fill:#27ae60,color:#fff
    style SOFT fill:#e8a838,color:#fff
```

### Attention weight matrix structure

```mermaid
flowchart LR
    subgraph "wei: [T, T] = [8, 8]"
        direction LR
        R0["row 0: [p, 0, 0, 0, 0, 0, 0, 0]\ntoken 0 attends only to itself"]
        R4["row 4: [p1, p2, p3, p4, p5, 0, 0, 0]\ntoken 4 attends to tokens 0-4"]
        R7["row 7: [p1..p8]\ntoken 7 attends to all"]
    end
    note["p values are data-dependent\n(from Q@K^T/sqrt(d))\nnot uniform"]
```

---

## Debugging Notes

- **`register_buffer` forgotten**: if `tril` is created as a plain tensor attribute (`self.tril = ...`), it does not move to the GPU when `model.to(device)` is called. The `masked_fill` operation then fails with a device mismatch.
- **Wrong transpose**: `k.transpose(-2, -1)` transposes the last two dimensions. `k.transpose(1, 2)` achieves the same for a 3D tensor. Using `k.T` (2D transpose) on a 3D tensor gives the wrong result.
- **Scaling factor**: Karpathy initially uses `C ** -0.5` where `C = n_embed`. The correct scaling is `head_size ** -0.5`. For a single head where `head_size = n_embed`, these are equal. In multi-head attention (Chapter 21), only `head_size ** -0.5` is correct.
- **Shape of `wei`**: `[B, T, T]`. If it is `[T, T]`, you forgot the batch dimension in the matmul. If it is `[B, head_size, T]`, you transposed in the wrong direction.
- **`self.tril[:T, :T]`**: must slice to `T` (actual sequence length), not `block_size`. If `T < block_size` (which happens for short input sequences), the mask must match the actual T.
- **Loss not improving**: the self-attention head is complex enough that a too-high learning rate can cause divergence. If loss goes to NaN, lower the learning rate.

---

## Practical Takeaways

1. Self-attention is a data-dependent weighted average: each token queries the keys of past tokens to determine how much to attend to each.
2. The three projections (key, query, value) are all from the same source `x` — this is what makes it "self" attention.
3. `q @ k.transpose(-2, -1)` produces the `[B, T, T]` attention weight matrix — the most important tensor in the entire model.
4. The causal mask (lower triangular, registered as a buffer) ensures no future information leaks into past positions.
5. The value vectors `v` are what gets aggregated — they are what each token chooses to communicate when attended to.

---

## Further Work

- Visualise the attention weight matrix `wei` for a trained model. Which tokens attend strongly to which other tokens?
- Compare the attention weights before and after training. Do they become more structured after training?
- Implement the `Head` class using `torch.einsum` instead of `@` operators. Verify the result is identical.
- What happens if you use `x` directly in the aggregation (`wei @ x`) instead of `wei @ v`? How does this change the model?
- Remove the causal mask from the `Head` class. What happens to training and generation?
