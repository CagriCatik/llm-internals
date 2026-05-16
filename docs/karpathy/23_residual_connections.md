# Chapter 23: Residual Connections

---

## Purpose

This chapter introduces residual connections (skip connections), one of the two major innovations that make deep Transformers trainable. Without residual connections, stacking multiple Transformer blocks causes gradient vanishing and optimisation difficulties. Residual connections create a "gradient superhighway" from the loss back to the earliest layers, allowing deep networks to train effectively.

---

## Core Concepts

### The optimisation problem with depth

When you stack multiple Transformer blocks (`Block → Block → Block → ...`), the gradient must flow through all blocks during backpropagation. Each block applies non-linear transformations, and gradients can vanish (become very small) or explode (become very large) as they propagate through many layers.

Karpathy notes: when he tries to stack multiple blocks without residual connections, the loss does not improve much. This is a known optimisation difficulty with deep networks.

### What residual connections do

A residual connection adds the **input** of a sublayer to its **output**:

```python
x = x + self.sa_heads(x)    # instead of: x = self.sa_heads(x)
x = x + self.ffwd(x)        # instead of: x = self.ffwd(x)
```

This creates a "skip" path that bypasses the sublayer. The sublayer now only needs to learn the **residual** (the difference from the identity), not the full transformation.

### The gradient superhighway

During backpropagation, addition distributes gradients equally to both its inputs. So for `output = input + f(input)`:

$$\frac{\partial \text{loss}}{\partial \text{input}} = \frac{\partial \text{loss}}{\partial \text{output}} + \frac{\partial \text{loss}}{\partial \text{output}} \cdot \frac{\partial f(\text{input})}{\partial \text{input}}$$

The first term `∂loss/∂output` is the "superhighway" gradient — it flows directly from the loss all the way to the input without passing through any non-linearity. The second term passes through `f`. At initialisation, when `f` is nearly zero (Karpathy notes the blocks are initialised this way), the gradient is dominated by the superhighway term.

As training progresses, the blocks "come online" and begin contributing meaningful residual transformations. The superhighway ensures that even before this happens, gradients can reach all layers.

### Residual stream

Karpathy introduces the concept of the **residual stream**: a vector that flows from the input through the network. Each block forks off from this stream, performs computation, and adds the result back. The stream starts as the sum of token and positional embeddings, and is modified by each block's addition. At the end, the `lm_head` reads from this stream.

### The projection layer

Each sublayer (attention and FFN) now includes a **projection** linear layer that maps the sublayer's output back into the residual stream's dimension before the addition. This is `nn.Linear(n_embed, n_embed)`.

For the attention sublayer, the projection is inside `MultiHeadAttention.proj`. For the FFN, the second linear layer already outputs `n_embed` — no separate projection needed (it is implicitly included in the `nn.Sequential`).

---

## Technical Background

### ResNet connection

Residual connections were introduced in "Deep Residual Learning for Image Recognition" (He et al., 2015). They allowed training networks 100+ layers deep (compared to ~20 without residual connections). The Transformer adopts this technique directly.

### Initialisation with near-zero residuals

For the residual connection to work optimally at initialisation, the sublayer output should be close to zero. This is achieved by:

1. Standard weight initialisation (small random weights → small initial outputs).
2. In more careful implementations (nanoGPT): scaling the residual projection weights by `1/sqrt(n_layers)` to ensure the combined residual stream has unit variance at initialisation.

### Block structure

The canonical Transformer block is:
```
x = x + attention(x)
x = x + ffn(x)
```

This is called the "pre-residual" or "post-LN" formulation in some papers. The "pre-LN" formulation (used in the lecture after Chapter 24) applies layer norm before the sublayer:
```
x = x + attention(layer_norm(x))
x = x + ffn(layer_norm(x))
```

---

## Code Walkthrough

### Block class with residual connections

```python
class Block(nn.Module):
    """Transformer block: communication followed by computation."""

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        # Communication: multi-head self-attention
        self.sa   = MultiHeadAttention(n_head, head_size)
        # Computation: feedforward network
        self.ffwd = FeedForward(n_embd)

    def forward(self, x):
        # Residual connection around attention
        x = x + self.sa(x)     # [B, T, n_embed]
        # Residual connection around feedforward
        x = x + self.ffwd(x)   # [B, T, n_embed]
        return x
```

### Updated model with stacked blocks

```python
class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        # Stacked Transformer blocks
        self.blocks = nn.Sequential(
            Block(n_embed, n_head=4),
            Block(n_embed, n_head=4),
            Block(n_embed, n_head=4),
        )
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb                    # [B, T, n_embed]
        x = self.blocks(x)                       # [B, T, n_embed] — 3 blocks
        logits = self.lm_head(x)                 # [B, T, vocab_size]
        # ... loss
```

### Projection inside MultiHeadAttention

The `proj` linear layer inside `MultiHeadAttention` maps the concatenated head outputs back into the residual stream:

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(n_embed, n_embed)   # projection into residual stream

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)   # [B, T, n_embed]
        out = self.proj(out)                                   # [B, T, n_embed]
        return out
```

The residual connection in `Block.forward` then adds this projection to `x`:
```python
x = x + self.sa(x)   # x: [B, T, n_embed], self.sa(x): [B, T, n_embed]
```

### Training result

After adding residual connections and stacking 3 blocks:

- Previous (multi-head + FFN, no residual, no stacking): val loss ~2.24
- After (3 stacked blocks with residuals, 4× FFN expansion): val loss ~2.08

Significant improvement — the deeper network is now trainable.

---

## Implementation Details

- **`x = x + self.sa(x)`**: the `+` is in-place semantics on the autograd graph. PyTorch tracks this as an addition node. Gradients flow through both the skip path (identity) and the sublayer path.
- **`nn.Sequential` for blocks**: `nn.Sequential(Block(...), Block(...), Block(...))` chains blocks sequentially. Each block's output is the next block's input. In `forward`, `x = self.blocks(x)` applies all blocks in order.
- **Projection in FFN**: the `FeedForward` module's second linear layer (`4*n_embed → n_embed`) implicitly serves as the projection back into the residual stream. No separate `proj` is needed in `FeedForward` — the contraction layer does it.
- **4× FFN expansion** (from Chapter 22): Karpathy adds the 4× expansion here: `nn.Linear(n_embed, 4*n_embed)` in `FeedForward`. This is where the model grows wider within each block.
- **`n_head = 4`**: the number of attention heads. Inside `Block`, `head_size = n_embed // n_head`. For `n_embed=32, n_head=4`: `head_size=8`.

---

## Code Examples

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

n_embed    = 32
block_size = 8
n_head     = 4
head_size  = n_embed // n_head   # = 8

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k   = self.key(x)
        q   = self.query(x)
        wei = q @ k.transpose(-2, -1) * head_size**-0.5
        wei = wei.masked_fill(self.tril[:T,:T]==0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        return wei @ self.value(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(n_embed, n_embed)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # [B,T,32]
        return self.proj(out)                                  # [B,T,32]

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
        )
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)

    def forward(self, x):
        x = x + self.sa(x)     # [B, T, 32] ← residual around attention
        x = x + self.ffwd(x)   # [B, T, 32] ← residual around FFN
        return x

# Test: 3 stacked blocks
B, T = 2, 6
x = torch.randn(B, T, n_embed)
blocks = nn.Sequential(Block(n_embed, n_head), Block(n_embed, n_head), Block(n_embed, n_head))
out = blocks(x)
print(out.shape)   # [2, 6, 32]
```

---

## Mermaid Diagrams

### Residual stream through one block

```mermaid
flowchart TD
    X["x: [B, T, n_embed]\nResidual stream"] --> SKIP1["(skip connection)"]
    X --> SA["MultiHeadAttention(x)\n[B, T, n_embed]"]
    SA & SKIP1 --> ADD1["+\n[B, T, n_embed]"]
    ADD1 --> X2["x: [B, T, n_embed]"]

    X2 --> SKIP2["(skip connection)"]
    X2 --> FFW["FeedForward(x)\n[B, T, n_embed]"]
    FFW & SKIP2 --> ADD2["+\n[B, T, n_embed]"]
    ADD2 --> X3["x: [B, T, n_embed]"]

    style ADD1 fill:#e8a838,color:#fff
    style ADD2 fill:#e8a838,color:#fff
```

### Gradient flow with residual connections

```mermaid
flowchart LR
    LOSS["Loss"] --> GRAD["∂loss/∂output"]
    GRAD -->|"Superhighway\n(through + directly)"| INPUT["Input\nall blocks"]
    GRAD -->|"Through sublayer\n(through attention/FFN)"| INPUT

    note["At initialisation:\nsublayer contribution ≈ 0\ngradient flows mainly\nthrough superhighway"]
```

---

## Debugging Notes

- **`x = x + self.sa(x)` vs `x += self.sa(x)`**: the in-place `+=` can cause issues with autograd in some PyTorch versions (tensor modified in-place while needed for gradient computation). Use the explicit `x = x + ...` form.
- **Shape mismatch in residual**: `x` and `self.sa(x)` must have the same shape for `+` to work. If the attention head outputs `[B, T, head_size]` instead of `[B, T, n_embed]`, the residual add fails. Ensure the projection layer inside `MultiHeadAttention` maps back to `n_embed`.
- **Forgetting the projection**: if `MultiHeadAttention` returns the raw concatenation without `proj`, and `head_size × num_heads = n_embed`, the shape is still correct but the projection weights (trainable parameters that map the concatenation back into the residual stream) are missing. The residual connection requires the sublayer output to be in the same "space" as the residual stream.
- **Gradients not flowing**: if loss is NaN or not decreasing with multiple stacked blocks, check that residual connections are properly implemented. The gradient should flow through the `+` node to both branches.

---

## Practical Takeaways

1. `x = x + sublayer(x)` — this is the residual connection. It creates a skip path that lets gradients bypass the sublayer.
2. Residual connections enable training deep networks by ensuring gradient flow from the loss to all layers.
3. The sublayer (attention or FFN) learns to produce the "residual" — the correction to add to the current representation, not the representation itself.
4. The `proj` linear layer inside `MultiHeadAttention` maps the concatenated heads back into the residual stream dimension.
5. Multiple stacked blocks with residuals (3 blocks → 2.08 loss) outperform a single block without residuals (2.24 loss).

---

## Further Work

- Implement the "pre-activation" residual block (batch/layer norm before the sublayer, as in He et al. 2016). Does it train faster?
- Visualise the norm of the residual `||sublayer(x)||` vs `||x||` during training. Does the sublayer contribution grow over time?
- Train with and without residual connections for the same model architecture. Compare convergence speed and final loss.
- Read "Deep Residual Learning for Image Recognition" (He et al., 2015) and compare their residual block to the Transformer's residual block. What are the differences?
