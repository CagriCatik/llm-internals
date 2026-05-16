# Chapter 21: Multi-Headed Self-Attention

---

## Purpose

This chapter replaces the single self-attention head with multiple parallel heads whose outputs are concatenated. Multi-head attention allows the model to simultaneously attend to different types of information — some heads might specialise in syntactic patterns, others in semantic relationships, others in positional patterns. The result is a measurable improvement from ~2.4 to ~2.28 validation loss.

---

## Core Concepts

### Multi-head attention as parallel attention channels

Multi-head attention runs `num_heads` attention heads in parallel, each with its own independent key, query, and value projection matrices. The outputs of all heads are concatenated along the channel dimension:

```
out = concat([head_1(x), head_2(x), ..., head_h(x)], dim=-1)
```

If each head has `head_size = n_embed // num_heads`, the concatenated output has dimension `num_heads × head_size = n_embed`, preserving the channel dimension through the block.

### Why multiple heads help

Different heads can learn to specialise in different aspects of the sequence:

- One head might attend to the immediately preceding token.
- Another might attend to tokens with specific content (e.g., vowels, or tokens that are nouns).
- Another might attend to structural positions (e.g., beginnings of words).

By running multiple independent communication channels, the model can gather richer contextual information than a single head allows.

Karpathy uses the analogy of group convolution: instead of one large convolution, we do convolution in groups. Multi-head attention is like group convolution where each "group" (head) processes a different projection of the input.

### Head size and the channel budget

With `n_embed = 32` and `num_heads = 4`:

- `head_size = n_embed // num_heads = 32 // 4 = 8`
- Each head processes 8-dimensional queries, keys, and values.
- Concatenating 4 heads gives 4 × 8 = 32 — the original `n_embed`.

The total parameter count grows linearly in `num_heads` (more heads = more Q/K/V projection matrices), but the output dimension stays at `n_embed`.

### The projection layer

After concatenating the head outputs, a linear projection layer maps the concatenated `n_embed`-dimensional tensor back into the residual stream. This is `nn.Linear(n_embed, n_embed)`, added in preparation for residual connections (Chapter 23).

---

## Technical Background

### Mathematical formulation

For `h` heads with queries $Q_i$, keys $K_i$, values $V_i$ (each projected from `x`):

$$\text{MultiHead}(x) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W^O$$

$$\text{head}_i = \text{Attention}(xW_i^Q, xW_i^K, xW_i^V)$$

Where $W_i^Q, W_i^K, W_i^V \in \mathbb{R}^{n\_embed \times head\_size}$ and $W^O \in \mathbb{R}^{n\_embed \times n\_embed}$ is the output projection.

In the lecture, the output projection is the `proj` linear layer added inside `MultiHeadAttention`.

### Parameter count

For `num_heads = 4, head_size = 8, n_embed = 32`:

- Per head: 3 × `nn.Linear(32, 8, bias=False)` = 3 × 256 = 768 params.
- 4 heads: 4 × 768 = 3,072 params.
- Output projection: `nn.Linear(32, 32)` = 1,024 + 32 bias = 1,056 params.
- Total for MultiHeadAttention: ~4,128 params.

### Batch dimension vs. head dimension

In this implementation, heads are implemented as a Python list of `Head` objects. An alternative (used in nanoGPT, Chapter 27) is to treat the head dimension as an additional batch dimension within a single matrix operation. The lecture uses the list approach for clarity.

---

## Code Walkthrough

### MultiHeadAttention class

```python
class MultiHeadAttention(nn.Module):
    """Multiple heads of self-attention in parallel."""

    def __init__(self, num_heads, head_size):
        super().__init__()
        # num_heads independent attention heads
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        # Output projection: concat([head_1, ..., head_h]) → n_embed
        self.proj  = nn.Linear(n_embed, n_embed)

    def forward(self, x):
        # Run all heads in parallel
        # Each head returns [B, T, head_size]
        # Concatenate along channel dim → [B, T, n_embed]
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        # Project back into residual stream
        out = self.proj(out)
        return out   # [B, T, n_embed]
```

### Updated model

```python
class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        # Multi-head attention: 4 heads × 8 dims = 32 = n_embed
        self.sa_heads = MultiHeadAttention(4, n_embed // 4)
        self.lm_head  = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)              # [B, T, 32]
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=device)
        )                                                      # [T, 32]
        x = tok_emb + pos_emb                                  # [B, T, 32]
        x = self.sa_heads(x)                                   # [B, T, 32]
        logits = self.lm_head(x)                               # [B, T, 65]
        # ... loss computation as before
```

### Training result

- Before (single head): val loss ~2.4
- After (4 heads, head_size=8): val loss ~2.28

---

## Implementation Details

- **`nn.ModuleList`**: used instead of a plain Python list because PyTorch's parameter tracking requires modules to be registered properly. `nn.ModuleList` registers each `Head` as a submodule, so `model.parameters()` includes their weights.
- **`dim=-1` in `torch.cat`**: concatenates along the last (channel) dimension. With 4 heads each of size 8, the result is size 32 = `n_embed`.
- **`self.proj`**: the output projection layer. At this stage (before residual connections), it is a simple linear layer. After Chapter 23, it becomes the projection back into the residual pathway.
- **`head_size = n_embed // num_heads`**: this integer division must be exact. If `n_embed = 32` and `num_heads = 5`, we'd get `head_size = 6` with 2 channels unused. Always choose `num_heads` to be a divisor of `n_embed`.
- **Head independence**: each `Head` in the list has its own separate Q, K, V weight matrices. They learn different projections and attend to different aspects of the input.

---

## Code Examples

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

n_embed    = 32
block_size = 8
num_heads  = 4
head_size  = n_embed // num_heads   # = 8

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k   = self.key(x)                                  # [B, T, 8]
        q   = self.query(x)                                # [B, T, 8]
        wei = q @ k.transpose(-2, -1) * head_size**-0.5   # [B, T, T]
        wei = wei.masked_fill(self.tril[:T,:T]==0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        v   = self.value(x)                                # [B, T, 8]
        return wei @ v                                     # [B, T, 8]

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(n_embed, n_embed)

    def forward(self, x):
        # [B, T, n_embed] — concat of num_heads × [B, T, head_size]
        out = torch.cat([h(x) for h in self.heads], dim=-1)   # [B, T, 32]
        return self.proj(out)                                   # [B, T, 32]

# Test shapes
B, T = 2, 6
x   = torch.randn(B, T, n_embed)   # [2, 6, 32]
mha = MultiHeadAttention(num_heads, head_size)
out = mha(x)
print(out.shape)   # [2, 6, 32]
```

---

## Mermaid Diagrams

### Multi-head attention assembly

```mermaid
flowchart TD
    X["x: [B, T, n_embed=32]"] --> H1["Head 1\nQ,K,V: [B,T,8]\nout: [B,T,8]"]
    X --> H2["Head 2\nout: [B,T,8]"]
    X --> H3["Head 3\nout: [B,T,8]"]
    X --> H4["Head 4\nout: [B,T,8]"]

    H1 & H2 & H3 & H4 --> CAT["torch.cat(dim=-1)\n[B,T,32]"]
    CAT --> PROJ["proj: Linear(32,32)\n[B,T,32]"]
    PROJ --> OUT["out: [B,T,32]"]

    style CAT fill:#e8a838,color:#fff
    style PROJ fill:#27ae60,color:#fff
```

### Channel budget

```mermaid
flowchart LR
    N["n_embed = 32"] --> H1_C["Head 1: 8 dims"]
    N --> H2_C["Head 2: 8 dims"]
    N --> H3_C["Head 3: 8 dims"]
    N --> H4_C["Head 4: 8 dims"]
    H1_C & H2_C & H3_C & H4_C --> TOTAL["Concat: 32 dims\n= n_embed ✓"]
```

---

## Debugging Notes

- **Using a Python list instead of `nn.ModuleList`**: if `self.heads = [Head(head_size) for ...]` (plain list), the parameters of the `Head` objects are not registered with the model. `model.parameters()` will not include them, and they will not be updated during training. Always use `nn.ModuleList`.
- **Concatenation dimension**: `torch.cat([h(x) for h in self.heads], dim=-1)` — `dim=-1` (last dimension, which is channel/head_size). Using `dim=0` would stack batch elements; `dim=1` would concatenate along time. Both are wrong.
- **`n_embed % num_heads != 0`**: if `n_embed` is not divisible by `num_heads`, `head_size = n_embed // num_heads` uses integer division and truncates. The concatenated output would then have size `num_heads × head_size < n_embed`, causing a shape mismatch in `proj`. Always ensure divisibility.
- **All heads attend to same thing**: if all heads converge to the same attention pattern, they're not learning diverse representations. This can happen with too small a model or improper initialisation. In practice, random initialisation of Q/K/V weights is enough to break symmetry.

---

## Practical Takeaways

1. Multi-head attention runs `num_heads` attention heads in parallel, each attending to different projections of the input.
2. `head_size = n_embed // num_heads` — the channel budget is split equally among heads.
3. The outputs of all heads are concatenated (`torch.cat`, `dim=-1`) to recover `n_embed`, then projected through a linear layer.
4. Use `nn.ModuleList` for the list of heads — plain Python lists are not tracked by PyTorch's parameter system.
5. The improvement from 1 head (2.4) to 4 heads (2.28) reflects the benefit of multiple parallel communication channels.

---

## Further Work

- Implement the heads in a batched fashion: instead of a list of `Head` objects, compute all Q, K, V simultaneously with a single `nn.Linear(n_embed, 3 * n_embed)` and reshape. This is the nanoGPT approach (Chapter 27).
- Experiment with different `num_heads` (1, 2, 4, 8). Plot validation loss vs. num_heads for fixed `n_embed = 32`.
- After training, inspect the attention matrices of different heads. Do they attend to qualitatively different things?
- Why does each head use `head_size = n_embed // num_heads` rather than full `n_embed`? What would change if each head had full `n_embed` and the outputs were summed instead of concatenated?
