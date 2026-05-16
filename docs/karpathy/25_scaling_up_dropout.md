# Chapter 25: Scaling Up the Model — Creating Variables, Adding Dropout

---

## Purpose

This chapter scales the model to a size where it produces genuinely impressive Shakespeare-like text. Karpathy introduces hyperparameter variables to control model size, adds dropout as a regularisation technique, and trains the final model on a GPU. The validation loss drops from ~2.07 to ~1.48. The chapter demonstrates that the architecture built in this lecture scales correctly and is architecturally equivalent to GPT-2/3.

---

## Core Concepts

### Hyperparameter variables

Karpathy consolidates all tunable model dimensions into named variables at the top of the script:

```python
# Training
batch_size   = 64
block_size   = 256      # context length
max_iters    = 5000
eval_interval = 500
learning_rate = 3e-4    # lower than before (model is larger)
eval_iters   = 200

# Model
n_embed  = 384          # embedding dimension
n_head   = 6            # attention heads
n_layer  = 6            # transformer blocks
dropout  = 0.2          # dropout rate
```

The head size is derived: `head_size = n_embed // n_head = 384 // 6 = 64`. This is a standard GPT-2-like configuration.

### The scaled model

Changes from the small model:

- `block_size`: 8 → 256 (32× more context)
- `n_embed`: 32 → 384 (12× wider embeddings)
- `n_head`: 4 → 6
- `n_layer`: 3 → 6 (2× deeper)
- `batch_size`: 32 → 64
- `learning_rate`: 1e-3 → 3e-4

This gives a model with approximately 10 million parameters — comparable to small GPT-2.

### Dropout

Dropout is a regularisation technique that randomly zeroes out a fraction of neurons during each forward-backward pass. Karpathy adds it in three places:

1. **After attention weights** (inside `Head.forward`): after softmax but before `wei @ v`.
2. **After multi-head attention projection** (inside `MultiHeadAttention.forward`): after `self.proj(out)`.
3. **After the feedforward network first layer** (inside `FeedForward`).

With `dropout = 0.2`, 20% of neurons are randomly disabled each step. This prevents co-adaptation of neurons and acts as training an ensemble of sub-networks.

### Training requirements

The scaled model requires a GPU to train in reasonable time. Karpathy trains on an A100 GPU for ~15 minutes. Without a GPU, reduce `n_embed`, `n_head`, `n_layer`, and `block_size` significantly.

### Overfitting signal

After scaling, the train loss diverges from val loss:

- Train loss: lower than before
- Val loss: 1.48

This indicates a small amount of overfitting — the model is large enough to memorise some of the training data. Dropout helps regularise this gap.

---

## Technical Background

### Dropout as ensemble training

Karpathy describes dropout as "training an ensemble of sub-networks": each forward pass uses a random subset of neurons (governed by a random binary mask). At test time, all neurons are active and effectively combine the predictions of all the sub-networks in the ensemble. The scale factor (1/dropout_prob) during training ensures the expected values match the test-time behaviour.

PyTorch's `nn.Dropout` handles the scaling automatically: during training, each neuron is kept with probability `1-p` and scaled by `1/(1-p)`. During eval (after `model.eval()`), dropout is disabled and all neurons are active at full scale.

### Dropout probability and regularisation

`dropout = 0.2` means each neuron has a 20% chance of being zeroed out per step. Higher dropout = more regularisation but potentially underfitting. Lower dropout = less regularisation. `0.1`–`0.5` is the typical range; `0.0` disables it entirely.

### GPT-2 small comparison

GPT-2 small (117M/124M params) uses:

- `n_embed = 768`
- `n_head = 12`
- `n_layer = 12`
- `block_size = 1024`

The lecture's final model uses a similar architecture at 10× smaller scale (`n_embed = 384, n_head = 6, n_layer = 6, block_size = 256`). The architecture is otherwise identical.

---

## Code Walkthrough

### Global hyperparameters (top of script)

```python
# ── Hyperparameters ─────────────────────────────────────────────
batch_size    = 64
block_size    = 256
max_iters     = 5000
eval_interval = 500
learning_rate = 3e-4
device        = "cuda" if torch.cuda.is_available() else "cpu"
eval_iters    = 200
n_embed       = 384
n_head        = 6
n_layer       = 6
dropout       = 0.2
torch.manual_seed(1337)
```

### Adding dropout to Head

```python
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key    = nn.Linear(n_embed, head_size, bias=False)
        self.query  = nn.Linear(n_embed, head_size, bias=False)
        self.value  = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)   # ← NEW

    def forward(self, x):
        B, T, C = x.shape
        k   = self.key(x)
        q   = self.query(x)
        wei = q @ k.transpose(-2, -1) * (C ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)   # ← apply dropout to attention weights
        v   = self.value(x)
        return wei @ v
```

### Adding dropout to MultiHeadAttention

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads   = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj    = nn.Linear(n_embed, n_embed)
        self.dropout = nn.Dropout(dropout)   # ← NEW

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))   # ← apply dropout after projection
        return out
```

### Adding dropout to FeedForward

```python
class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),   # ← NEW: dropout after contraction
        )
    def forward(self, x):
        return self.net(x)
```

### Full model with n_layer blocks

```python
class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        self.blocks  = nn.Sequential(*[Block(n_embed, n_head) for _ in range(n_layer)])
        self.ln_f    = nn.LayerNorm(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb                  # [B, T, n_embed]
        x = self.blocks(x)                     # [B, T, n_embed]
        x = self.ln_f(x)                       # [B, T, n_embed]
        logits = self.lm_head(x)               # [B, T, vocab_size]
        ...

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond  = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits    = logits[:, -1, :]
            probs     = F.softmax(logits, dim=-1)
            idx_next  = torch.multinomial(probs, 1)
            idx       = torch.cat([idx, idx_next], dim=1)
        return idx
```

### Training result

```
step 0:    train loss 4.2243, val loss 4.2313
step 500:  train loss 2.1111, val loss 2.1270
step 4500: train loss 1.4561, val loss 1.4843
```

Final val loss: **1.48**. Previous best (small model): ~2.07.

---

## Implementation Details

- **`n_head=6` must divide `n_embed=384`**: 384 / 6 = 64. `head_size = 64`. This is valid.
- **`model.eval()` disables dropout**: after training, call `model.eval()` before generating. This deactivates all `nn.Dropout` modules. If you forget, generation will randomly zero out tokens and produce lower-quality text.
- **`dropout = 0.0` for small models**: when `n_embed = 32` and `n_layer = 3`, the model is small enough that regularisation is unnecessary. The `dropout` hyperparameter makes it easy to enable/disable: set `dropout=0.0` to turn it off.
- **Scaling down for CPU training**: without an A100, reduce to approximately `n_embed=128, n_head=4, n_layer=4, block_size=64` to train in reasonable time on CPU.
- **Parameter count check**:
  - Token embedding: 65 × 384 = 24,960
  - Position embedding: 256 × 384 = 98,304
  - 6 blocks × ~(3 × 384² × ... ) ≈ ~10M total
  - Karpathy confirms: ~10.8 million parameters.

---

## Code Examples

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

# Hyperparameters (final scaled model)
batch_size    = 64
block_size    = 256
n_embed       = 384
n_head        = 6
n_layer       = 6
dropout       = 0.2
learning_rate = 3e-4
device        = "cuda" if torch.cuda.is_available() else "cpu"

# Verify head_size is integer
assert n_embed % n_head == 0
head_size = n_embed // n_head   # 64
print(f"head_size: {head_size}")   # 64

# Check parameter count
# (After defining all classes as above)
model = GPTLanguageModel().to(device)
num_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {num_params:,}")   # ~10,788,929

# Dropout behavior check
model.train()
# nn.Dropout is active — some neurons randomly zeroed
model.eval()
# nn.Dropout is inactive — all neurons active at full scale
```

---

## Mermaid Diagrams

### Full scaled architecture

```mermaid
flowchart TD
    IDX["idx: [B=64, T=256]"] --> TEMB["token_embedding\n[65, 384]"]
    IDX --> PEMB["position_embedding\n[256, 384]"]
    TEMB & PEMB --> ADD["+ → x: [64, 256, 384]"]
    ADD --> B1["Block 1\n(MHA + FFN + residuals + LN)"]
    B1 --> B2["Block 2"]
    B2 --> B3["Block 3"]
    B3 --> B4["Block 4"]
    B4 --> B5["Block 5"]
    B5 --> B6["Block 6"]
    B6 --> LNF["LayerNorm_f\n[64, 256, 384]"]
    LNF --> LMH["lm_head: Linear(384, 65)\n[64, 256, 65]"]
    LMH --> LOSS["cross_entropy\nscalar loss"]

    style B1 fill:#4a90d9,color:#fff
    style B6 fill:#4a90d9,color:#fff
```

### Dropout positions in a block

```mermaid
flowchart TD
    X["x: [B, T, n_embed]"] --> LN1["LayerNorm"]
    LN1 --> MHA["MultiHeadAttention\n(Dropout in attention weights\nDropout after proj)"]
    X & MHA --> ADD1["+"]

    ADD1 --> LN2["LayerNorm"]
    LN2 --> FFN["FeedForward\n(Dropout after contraction)"]
    ADD1 & FFN --> ADD2["+"]
    ADD2 --> OUT["x: [B, T, n_embed]"]

    style MHA fill:#e8a838,color:#fff
    style FFN fill:#27ae60,color:#fff
```

---

## Debugging Notes

- **`model.eval()` not called before generate**: if you forget to call `model.eval()`, dropout is active during generation. Each token is predicted with random neurons disabled, producing noisier and lower-quality text. Always call `model.eval()` before inference.
- **`torch.no_grad()` not used during generate**: forgetting `@torch.no_grad()` or `with torch.no_grad():` during generation wastes memory storing intermediate activations for a backward pass that never happens.
- **`n_embed % n_head != 0`**: if the division isn't exact, `head_size = n_embed // n_head` truncates. The concatenated output of all heads would then be smaller than `n_embed`, causing a shape mismatch in the projection layer.
- **Out of GPU memory**: if you get `CUDA out of memory`, reduce `batch_size` first (simplest fix), then `block_size`, then `n_embed`.
- **CPU training too slow**: with `block_size=256, n_embed=384, n_layer=6` on CPU, each iteration takes seconds. Reduce to `block_size=64, n_embed=64, n_layer=2` for CPU training.

---

## Practical Takeaways

1. Scale model size with named variables at the top of the script — never hardcode dimensions inside class bodies.
2. `dropout = 0.2` is a safe default for models of this size. Set it to 0.0 for small models or when debugging.
3. Add dropout in 3 places: after attention weights (pre-aggregation), after the multi-head projection, and after the FFN contraction.
4. Always call `model.eval()` before inference and `model.train()` before the next training step. `nn.Dropout` is the primary layer affected.
5. A 10M parameter model on Tiny Shakespeare reaches val loss 1.48 in ~15 minutes on an A100. Scale expectations accordingly for your hardware.

---

## Further Work

- Implement weight decay: in `AdamW`, set `weight_decay=0.1`. Regularise only the weight matrices, not biases or embedding weights (same as GPT-2).
- Implement gradient clipping: `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` before `optimizer.step()`. How does this help stability?
- Implement a cosine learning rate schedule with warmup. Compare convergence vs. fixed learning rate.
- Train the same architecture without dropout (dropout=0.0) and compare train vs. val loss divergence. Is overfitting more pronounced without dropout?
