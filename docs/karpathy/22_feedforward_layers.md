# Chapter 22: Feedforward Layers of the Transformer Block

---

## Purpose

This chapter adds a feedforward network (FFN) after the multi-head attention. In the Transformer architecture, attention is the communication phase — tokens gather information from each other. The feedforward network is the computation phase — each token independently processes the information it has gathered. Adding the FFN improves validation loss from ~2.28 to ~2.24.

---

## Core Concepts

### Communication vs. computation

Karpathy frames the two-phase structure explicitly:

- **Self-attention** = communication: tokens look at each other and aggregate information.
- **Feedforward** = computation: each token independently thinks about what it gathered.

After multi-head attention, each token's vector contains a mixture of information from other tokens (via the weighted sum). But the model hasn't yet had a chance to "think" about this mixture — to transform it into a more useful representation. The feedforward network provides this computation.

### The feedforward network

The FFN is a simple two-layer MLP applied independently to each token:

```
x → Linear(n_embed, 4*n_embed) → ReLU → Linear(4*n_embed, n_embed)
```

Key properties:

- **Per-token**: each token's vector passes through the same FFN independently. There is no communication between tokens in this layer.
- **4× expansion**: the inner layer is 4× wider than `n_embed`. This is a convention from the original Transformer paper (inner layer of 2048 for `d_model=512`). Karpathy follows this ratio.
- **ReLU activation**: introduces non-linearity. The original paper and GPT-2 use ReLU; GPT-3 and later models use GELU.

### Why the 4× expansion

The feedforward inner dimension (4 × n_embed) controls the "computation capacity" of the FFN. The wider the inner layer, the more complex transformations the FFN can represent. The 4× ratio is empirically derived and widely used. Karpathy notes this explicitly when scaling up: "the inner layer of the feed forward network should be multiplied by four in terms of channel sizes".

---

## Technical Background

### Universal approximation

A two-layer MLP with ReLU can approximate any continuous function on a compact domain to arbitrary precision (Universal Approximation Theorem). The feedforward network in the Transformer is essentially a position-wise MLP — it applies the same MLP at each position independently.

### Position-wise application

For an input `x` of shape `[B, T, n_embed]`:

- `nn.Linear(n_embed, 4*n_embed)` applied to the last dimension → `[B, T, 4*n_embed]`
- `ReLU` → `[B, T, 4*n_embed]`
- `nn.Linear(4*n_embed, n_embed)` → `[B, T, n_embed]`

The B and T dimensions are treated as batch dimensions. The same weights apply to every position and every batch element.

### Why after attention?

The sequence is:

1. Attention gathers information from all positions.
2. FFN processes each position's (now context-enriched) vector independently.

This "communicate then compute" pattern is the fundamental building block of the Transformer. It is repeated multiple times in stacked blocks.

---

## Code Walkthrough

### FeedForward class

```python
class FeedForward(nn.Module):
    """A simple linear layer followed by a non-linearity."""

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),    # expand: n_embd → 4*n_embd
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),    # contract: 4*n_embd → n_embd
        )

    def forward(self, x):
        return self.net(x)   # [B, T, n_embed] → [B, T, n_embed]
```

### Updated model

```python
class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        self.sa_heads   = MultiHeadAttention(4, n_embed // 4)
        self.ffwd       = FeedForward(n_embed)   # ← NEW
        self.lm_head    = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)           # [B, T, 32]
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=device)
        )                                                   # [T, 32]
        x = tok_emb + pos_emb                              # [B, T, 32]
        x = self.sa_heads(x)                               # [B, T, 32]
        x = self.ffwd(x)                                   # [B, T, 32]  ← NEW
        logits = self.lm_head(x)                           # [B, T, 65]
        # ... loss computation
```

### Training result

- Before (multi-head attention only): val loss ~2.28
- After (+ feedforward): val loss ~2.24

The FFN adds computation capacity and helps the model transform the attention outputs into better representations.

---

## Implementation Details

- **`nn.Sequential`**: chains the linear layers and ReLU in order. `self.net(x)` applies them sequentially. This is clean but slightly less flexible than writing explicit `forward` method.
- **4× expansion factor**: `4 * n_embd` as the inner dimension. For `n_embed = 32`, the inner layer has 128 neurons. For `n_embed = 384` (final model), it has 1,536 neurons.
- **ReLU vs GELU**: Karpathy uses ReLU here (the original Transformer's activation). nanoGPT uses GELU (`nn.GELU()`) to match GPT-2, because GPT-2 uses GELU and Karpathy wants to be able to load GPT-2 checkpoints. For this lecture's purposes, ReLU works fine.
- **Per-token, not across tokens**: the same MLP is applied independently at each position. `nn.Linear` applied to a `[B, T, n_embed]` tensor applies the same weight matrix to every `[n_embed]` vector independently — there is no cross-token mixing.
- **No bias in some implementations**: Karpathy uses default `bias=True` for the linear layers in the FFN. Some implementations use `bias=False`. The difference is minor.

---

## Code Examples

```python
import torch
import torch.nn as nn

n_embed = 32

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),  # [n_embed → 4*n_embed]
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),  # [4*n_embed → n_embed]
        )

    def forward(self, x):
        # x: [B, T, n_embed]
        return self.net(x)   # [B, T, n_embed]

# Test
B, T = 4, 8
x    = torch.randn(B, T, n_embed)   # [4, 8, 32]
ffwd = FeedForward(n_embed)
out  = ffwd(x)
print(out.shape)   # torch.Size([4, 8, 32])

# Parameter count
total = sum(p.numel() for p in ffwd.parameters())
print(f"FeedForward params: {total:,}")
# Linear(32→128): 32*128 + 128 = 4224
# Linear(128→32): 128*32 + 32  = 4128
# Total: 8352
```

---

## Mermaid Diagrams

### Feedforward network structure

```mermaid
flowchart LR
    X["x: [B, T, n_embed=32]"] --> L1["Linear(32 → 128)\n[B, T, 128]"]
    L1 --> R["ReLU\n[B, T, 128]"]
    R --> L2["Linear(128 → 32)\n[B, T, 32]"]
    L2 --> OUT["out: [B, T, 32]"]

    note["Applied independently\nto each (b, t) position\nNo cross-token communication"]
```

### Attention-then-compute pipeline

```mermaid
flowchart TD
    X["x: [B, T, 32]\nembedding"] --> ATT["MultiHeadAttention\nCommunication phase\ntokens look at each other"]
    ATT --> X2["x: [B, T, 32]\ncontext-enriched"]
    X2 --> FFW["FeedForward\nComputation phase\neach token thinks independently"]
    FFW --> X3["x: [B, T, 32]\nprocessed"]
    X3 --> LMH["lm_head → logits"]

    style ATT fill:#4a90d9,color:#fff
    style FFW fill:#27ae60,color:#fff
```

---

## Debugging Notes

- **Wrong inner dimension**: if you use `nn.Linear(n_embd, n_embd)` (no expansion), the FFN cannot represent complex transformations (it is essentially a linear layer). Use `4 * n_embd` for the inner dimension.
- **Activiation missing**: if you forget `nn.ReLU()` (or any non-linearity), the two linear layers compose to a single linear transformation. The FFN becomes a linear operation, providing no additional expressive power over a single linear layer.
- **Cross-token mixing**: `nn.Linear` applied to `[B, T, n_embed]` operates on the LAST dimension. It does not mix across T. If you accidentally reshape the tensor before the linear layer, you might unintentionally mix tokens.
- **ReLU vs GELU incompatibility with GPT-2 weights**: if you plan to load GPT-2 pretrained weights, use `nn.GELU()` to match the original architecture. ReLU-trained models are not compatible with GELU-trained weights.
- **FFN after attention, not before**: the canonical order is attention → FFN. Reversing this (FFN → attention) would mean tokens process themselves before gathering context, which is less effective.

---

## Practical Takeaways

1. The feedforward network is the "computation" counterpart to attention's "communication". After tokens share information via attention, each processes its own vector independently via the FFN.
2. The 4× inner expansion is a well-established Transformer convention. Do not reduce it without measuring the effect.
3. The FFN is applied position-wise — the same MLP weights are used at every token position. There is no cross-token mixing.
4. Use `nn.Sequential` for clean FFN definition. For more flexibility (e.g., adding dropout), write an explicit `forward` method.
5. The improvement from adding the FFN (2.28 → 2.24) is modest but consistent. The FFN's benefit grows with model depth and width.

---

## Further Work

- Experiment with different expansion ratios: 1× (no expansion), 2×, 4× (standard), 8×. Plot validation loss vs. ratio.
- Replace ReLU with GELU, SiLU (Swish), or Mish. How do they compare for this dataset?
- Add a second FFN after the first one. How does this compare to increasing the inner dimension?
- Implement the "SwiGLU" feedforward used in LLaMA: `FFN(x) = (xW_1 ⊙ SiLU(xW_3)) W_2`. How does it compare to the standard expand-activate-contract design?
