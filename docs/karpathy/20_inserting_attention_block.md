# Chapter 20: Inserting a Single Self-Attention Block to Our Network

---

## Purpose

This chapter integrates the `Head` class (single self-attention head) into the language model. Karpathy plugs the self-attention head between the embedding layer and the language modelling head, trains the resulting model, and observes a loss improvement from ~2.5 to ~2.4. The chapter also handles the context-length truncation required when positional embeddings have a finite range.

---

## Core Concepts

### The insertion point

The `Head` is inserted between the embedding (token + position) and the `lm_head` linear projection:

```
idx → token_embedding + position_embedding → x → Head → lm_head → logits
```

This is the minimum integration: a single head of self-attention that lets tokens look at each other before predicting the next token. The head_size equals `n_embed` for simplicity at this stage.

### What changes in the model

1. A new attribute `self.sa_head = Head(n_embed)` is added to the constructor.
2. The forward pass calls `x = self.sa_head(x)` between the embedding and the lm_head.
3. The `generate` method adds `idx_cond = idx[:, -block_size:]` to prevent going beyond the position embedding range.
4. The learning rate is lowered because self-attention does not tolerate very high learning rates (noted by Karpathy; detailed in previous chapters).

### Training result

- Before (bigram + position embeddings): val loss ~2.5
- After (+ single self-attention head): val loss ~2.4

The improvement is small but statistically meaningful. The model is now using context beyond the immediate previous token.

### Why head_size = n_embed for now

Using `head_size = n_embed` keeps the output dimension of the `Head` equal to `n_embed`, which the `lm_head` expects. When multi-head attention is added (Chapter 21), each head will use `head_size = n_embed // num_heads`, and the outputs of all heads will be concatenated to recover `n_embed`.

---

## Technical Background

### Data flow through the updated model

```
idx: [B, T]
  ↓ token_embedding_table
tok_emb: [B, T, n_embed]
  +
  ↓ position_embedding_table
pos_emb: [T, n_embed]
  =
x: [B, T, n_embed]
  ↓ sa_head (single Head)
x: [B, T, head_size] = [B, T, n_embed]  ← same shape (head_size = n_embed)
  ↓ lm_head (Linear)
logits: [B, T, vocab_size]
```

### Parameter count

Added by the `Head` with `head_size = n_embed = 32`:

- `key`: `nn.Linear(32, 32, bias=False)` → 1,024 params
- `query`: `nn.Linear(32, 32, bias=False)` → 1,024 params
- `value`: `nn.Linear(32, 32, bias=False)` → 1,024 params
- `tril`: 8×8 = 64 values (buffer, not parameter)
- **Total added**: 3,072 parameters

Original model (embedding + lm_head): ~4,160 params.
New model: ~7,232 params.

### Learning rate sensitivity

Self-attention has a more complex loss landscape than a pure embedding lookup. Karpathy lowers the learning rate in the script from `1e-3` to around `1e-3` (he notes it, though the value is the same — the actual reduced rate appears when he scales up in Chapter 25). The key insight is that larger models with more non-linear components require more conservative learning rates.

---

## Code Walkthrough

### Updated BigramLanguageModel

```python
n_embed    = 32
block_size = 8
vocab_size = 65
device     = "cuda" if torch.cuda.is_available() else "cpu"

class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        # Single self-attention head
        self.sa_head = Head(n_embed)        # head_size = n_embed = 32
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)              # [B, T, 32]
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=device)
        )                                                      # [T, 32]
        x = tok_emb + pos_emb                                  # [B, T, 32]

        # Self-attention
        x = self.sa_head(x)                                    # [B, T, 32]

        # Project to vocabulary
        logits = self.lm_head(x)                               # [B, T, 65]

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits  = logits.view(B * T, C)                    # [B*T, 65]
            targets = targets.view(B * T)                      # [B*T]
            loss    = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # Crop: never pass more than block_size tokens
            idx_cond  = idx[:, -block_size:]                   # [B, ≤ block_size]
            logits, _ = self(idx_cond)                         # [B, T, 65]
            logits    = logits[:, -1, :]                       # [B, 65]
            probs     = F.softmax(logits, dim=-1)              # [B, 65]
            idx_next  = torch.multinomial(probs, 1)            # [B, 1]
            idx       = torch.cat([idx, idx_next], dim=1)      # [B, T+1]
        return idx
```

### Head class (from Chapter 13)

```python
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
        B, T, C = x.shape
        k = self.key(x)                                    # [B, T, hs]
        q = self.query(x)                                  # [B, T, hs]
        wei = q @ k.transpose(-2, -1) * C**-0.5           # [B, T, T]
        wei = wei.masked_fill(
            self.tril[:T, :T] == 0, float("-inf")
        )                                                  # [B, T, T]
        wei = F.softmax(wei, dim=-1)                       # [B, T, T]
        v   = self.value(x)                                # [B, T, hs]
        return wei @ v                                     # [B, T, hs]
```

---

## Implementation Details

- **`head_size = n_embed`**: at this stage, the single head uses the full `n_embed` dimension. The output shape `[B, T, n_embed]` passes directly to `lm_head`.
- **`idx_cond = idx[:, -block_size:]`**: in `generate`, as the sequence grows beyond `block_size`, we crop to the last `block_size` tokens. This is essential because `position_embedding_table` only has entries for positions 0 to `block_size-1`.
- **Scaling factor**: inside `Head.forward`, Karpathy uses `C**-0.5` where `C = n_embed` from `B, T, C = x.shape`. For a single head where `head_size = n_embed`, this is equivalent to `head_size**-0.5`. In multi-head, use `head_size**-0.5` explicitly.
- **No projection layer yet**: the output of `sa_head` goes directly to `lm_head` without any projection. The projection layer (`nn.Linear(n_embed, n_embed)`) is added when residual connections are introduced (Chapter 23).
- **Learning rate**: Karpathy uses `lr = 1e-3` and increases `max_iters` to account for the slower convergence. The full scaling chapter (25) brings the learning rate down to `3e-4`.

---

## Code Examples

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

vocab_size = 65
n_embed    = 32
block_size = 8
device     = "cuda" if torch.cuda.is_available() else "cpu"

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k   = self.key(x)                                  # [B, T, hs]
        q   = self.query(x)                                # [B, T, hs]
        wei = q @ k.transpose(-2, -1) * C**-0.5           # [B, T, T]
        wei = wei.masked_fill(self.tril[:T,:T]==0, float("-inf"))
        wei = F.softmax(wei, dim=-1)                       # [B, T, T]
        v   = self.value(x)                                # [B, T, hs]
        return wei @ v                                     # [B, T, hs]

class GPTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        self.sa_head                  = Head(n_embed)
        self.lm_head                  = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)          # [B, T, 32]
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb                              # [B, T, 32]
        x = self.sa_head(x)                                # [B, T, 32]
        logits = self.lm_head(x)                           # [B, T, 65]
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits  = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss    = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs  = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, 1)
            idx = torch.cat([idx, idx_next], dim=1)
        return idx

model = GPTModel().to(device)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
# ~7,232
```

---

## Mermaid Diagrams

### Updated model architecture

```mermaid
flowchart TD
    A["idx: [B, T]"] --> B["token_embedding_table\n[vocab_size=65, n_embed=32]"]
    B --> C["tok_emb: [B, T, 32]"]
    D["arange(T)"] --> E["position_embedding_table\n[block_size=8, n_embed=32]"]
    E --> F["pos_emb: [T, 32]"]
    C & F --> G["+ (add)\nx: [B, T, 32]"]
    G --> H["Head\n(single self-attention)\nhead_size=32"]
    H --> I["x: [B, T, 32]"]
    I --> J["lm_head\nLinear(32, 65)"]
    J --> K["logits: [B, T, 65]"]
    K --> L["cross_entropy\n(if targets)"]

    style H fill:#4a90d9,color:#fff
    style K fill:#e8a838,color:#fff
```

---

## Debugging Notes

- **`idx_cond` not applied**: if `generate` passes the full `idx` (without the `block_size` crop) to `forward`, and `T > block_size`, the position embedding lookup `torch.arange(T)` will produce indices beyond `block_size - 1`, causing an out-of-bounds index error.
- **Wrong head_size in Head**: if `Head` is instantiated with `head_size != n_embed` (e.g., `Head(16)`), the output has shape `[B, T, 16]` instead of `[B, T, 32]`. The `lm_head(nn.Linear(32, 65))` then fails with an input size mismatch. Fix: use `Head(n_embed)` or add a projection layer.
- **Forgetting `x = self.sa_head(x)`**: if you add `self.sa_head` to the constructor but forget to call it in `forward`, the head is initialised but never used. No error, but no improvement either.
- **Loss not improving**: if the self-attention head does not help (val loss stays at ~2.5), check that positional embeddings are added correctly (both `tok_emb` and `pos_emb` contribute to `x`).

---

## Practical Takeaways

1. Inserting a single `Head` between the embedding and the `lm_head` is the minimal change to add self-attention to the model.
2. The output shape of `Head` must match the expected input shape of `lm_head` (`n_embed`). With `head_size = n_embed`, this is automatic.
3. Always add the context crop `idx[:, -block_size:]` to `generate` when using positional embeddings.
4. The improvement from the single head is small (2.5 → 2.4). Multi-head attention (Chapter 21) gives a bigger improvement by using multiple independent communication channels.
5. Parameter count grows modestly (4,160 → 7,232) while expressive power increases significantly.

---

## Further Work

- Train with `head_size = n_embed // 2` (= 16) and a projection layer to recover `n_embed`. Compare training dynamics.
- Visualise the attention weights (`wei`) after training. Which tokens does each position attend to most strongly?
- Implement an ablation: remove the positional embeddings and retrain. How much does the self-attention head depend on positional information?
- Add a second sequential `Head` after the first one (two heads in series, not parallel). How does this compare to multi-head attention in Chapter 21?
