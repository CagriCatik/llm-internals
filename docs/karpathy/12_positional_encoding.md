# Chapter 12: Positional Encoding

---

## Purpose

This chapter adds positional embeddings to the model. Since the self-attention mechanism (coming next) is permutation-invariant — it treats the input as a set with no inherent ordering — it needs explicit positional information injected into the token representations. Karpathy adds a learned positional embedding table and adds it elementwise to the token embeddings. The result, `x = tok_emb + pos_emb`, is the input that will be passed to self-attention.

---

## Core Concepts

### The position-blindness problem

Self-attention operates on a **set** of vectors. If you shuffle the tokens, the attention weights change (because key-query dot products change), but the *mechanism itself* has no notion of which token is "first" or "fifth". Without positional information, the model cannot distinguish "the cat sat on the mat" from "mat the on sat cat the".

To give the model positional awareness, each token's embedding is augmented with a positional embedding: a learned vector that encodes the token's position in the sequence.

### Learned vs sinusoidal positional embeddings

The original "Attention Is All You Need" paper used fixed sinusoidal positional encodings (deterministic functions of position and dimension). GPT-2 and GPT-3 use **learned positional embeddings** — a second embedding table where each row corresponds to a position index.

Karpathy uses the GPT-2 approach: a second `nn.Embedding(block_size, n_embed)` table. Position 0 gets one learned vector, position 1 gets another, and so on, up to position `block_size - 1`.

Advantages of learned positional embeddings:

- More flexible — the model can learn whatever positional encoding is most useful.
- Simple to implement (just another `nn.Embedding`).

Disadvantages:

- Cannot generalise to sequences longer than `block_size` — positions beyond `block_size - 1` have no embedding.
- Requires slightly more parameters.

### The addition

Token embedding + positional embedding are added elementwise:

$$x[b, t, :] = \text{tok\_emb}[b, t, :] + \text{pos\_emb}[t, :]$$

`tok_emb` has shape `[B, T, n_embed]`. `pos_emb` has shape `[T, n_embed]` (the same positional embeddings apply to all batch elements). PyTorch broadcasts the addition: `pos_emb` gets an implicit batch dimension of 1, expanded to B.

The result `x` has shape `[B, T, n_embed]` and now encodes both the token identity and its position.

---

## Technical Background

### Why add rather than concatenate?

Adding (rather than concatenating) keeps the dimension constant at `n_embed`. Concatenation would double the dimension, increasing all subsequent computation. Addition works because the model can learn to use different "channels" of the `n_embed`-dimensional vector for token identity vs. positional information — or to mix them in any way that is useful.

Empirically, addition works at least as well as concatenation for this purpose.

### Broadcasting semantics

`tok_emb + pos_emb`:

- `tok_emb`: `[B, T, n_embed]`
- `pos_emb`: `[T, n_embed]`
- Broadcasting: `pos_emb` treated as `[1, T, n_embed]`, broadcast to `[B, T, n_embed]`.
- Result: `[B, T, n_embed]`

This is correct: each token at position `t` in every batch element gets the same positional embedding added.

### Context window truncation in generate

Since the positional embedding table has only `block_size` entries, the model cannot accept inputs longer than `block_size`. Karpathy adds a truncation step in `generate`:

```python
idx_cond = idx[:, -block_size:]   # take only the last block_size tokens
```

Without this, when the generated sequence grows beyond `block_size`, indexing the positional embedding table would go out of bounds.

### Parameter count

The positional embedding table adds `block_size × n_embed` parameters. For `block_size=256, n_embed=384`: 256 × 384 = 98,304 parameters — comparable to the token embedding table (`65 × 384 = 24,960` params).

---

## Code Walkthrough

### Adding the positional embedding table

```python
class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Token embedding: each of the 65 tokens → n_embed-dim vector
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embed)
        # Positional embedding: each of the block_size positions → n_embed-dim vector
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        # Language model head: n_embed → vocab_size logits
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # Token embedding: [B, T, n_embed]
        tok_emb = self.token_embedding_table(idx)

        # Positional embedding: positions 0..T-1
        # torch.arange(T, device=device): [T]
        # position_embedding_table output: [T, n_embed]
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=device)
        )   # [T, n_embed]

        # Add: [B, T, n_embed] + [T, n_embed] → [B, T, n_embed]
        x = tok_emb + pos_emb   # [B, T, n_embed]

        # Project to logits: [B, T, vocab_size]
        logits = self.lm_head(x)

        # Loss (same as before)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits  = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss    = F.cross_entropy(logits, targets)

        return logits, loss
```

### Context truncation in generate

```python
def generate(self, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        # Crop to last block_size tokens to not exceed position embedding range
        idx_cond = idx[:, -block_size:]       # [B, min(T, block_size)]
        logits, _ = self(idx_cond)            # forward on cropped context
        logits = logits[:, -1, :]             # [B, vocab_size]
        probs  = F.softmax(logits, dim=-1)    # [B, vocab_size]
        idx_next = torch.multinomial(probs, 1) # [B, 1]
        idx = torch.cat([idx, idx_next], dim=1) # [B, T+1]
    return idx
```

---

## Implementation Details

- **`torch.arange(T, device=device)`**: creates integers `[0, 1, ..., T-1]` on the correct device. Must be on the same device as the model parameters. If `device` is not specified, the position indices would be on CPU while the embedding table is on GPU — causing a device mismatch.
- **`T <= block_size` assumption**: inside `forward`, `T = idx.shape[1]`. This must always be `<= block_size` because the position embedding table only has `block_size` rows. The `generate` method enforces this via the `idx_cond` crop.
- **`pos_emb` is shared across batch**: the same positional embedding is added to every sequence in the batch. This is correct — position 5 has the same meaning regardless of which batch element it is in.
- **Gradient flow**: positional embeddings are trainable parameters (rows of `nn.Embedding`). Gradients flow back through the addition and update both the token and positional embeddings.
- **`n_embed` consistency**: `tok_emb` and `pos_emb` must have the same last dimension (`n_embed`) for the addition to work. They both use the same `n_embed` in their respective `nn.Embedding` calls.

---

## Code Examples

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

vocab_size  = 65
n_embed     = 32
block_size  = 8
device = "cuda" if torch.cuda.is_available() else "cpu"

class GPTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embed)
        # [vocab_size, n_embed] = [65, 32]

        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        # [block_size, n_embed] = [8, 32]

        self.lm_head = nn.Linear(n_embed, vocab_size)
        # weight: [vocab_size, n_embed] = [65, 32]

    def forward(self, idx, targets=None):
        B, T = idx.shape                               # T <= block_size

        tok_emb = self.token_embedding_table(idx)      # [B, T, 32]
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=device)
        )                                              # [T, 32]

        x      = tok_emb + pos_emb                    # [B, T, 32]
        logits = self.lm_head(x)                       # [B, T, 65]

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits  = logits.view(B * T, C)            # [B*T, 65]
            targets = targets.view(B * T)              # [B*T]
            loss    = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond  = idx[:, -block_size:]           # [B, ≤ block_size]
            logits, _ = self(idx_cond)                 # [B, T, 65]
            logits    = logits[:, -1, :]               # [B, 65]
            probs     = F.softmax(logits, dim=-1)      # [B, 65]
            idx_next  = torch.multinomial(probs, 1)    # [B, 1]
            idx       = torch.cat([idx, idx_next], 1)  # [B, T+1]
        return idx
```

---

## Mermaid Diagrams

### Positional encoding addition

```mermaid
flowchart TD
    A["idx: [B, T]"] --> B["token_embedding_table\n[vocab_size, n_embed]"]
    B --> C["tok_emb: [B, T, n_embed]"]

    D["torch.arange(T)\n[T] = [0,1,...,T-1]"] --> E["position_embedding_table\n[block_size, n_embed]"]
    E --> F["pos_emb: [T, n_embed]"]

    C & F --> G["+ (elementwise add\nbroadcast over B)"]
    G --> H["x: [B, T, n_embed]\ntoken identity + position"]
    H --> I["Self-attention, feedforward,\nlm_head etc."]
```

### Context truncation in generate

```mermaid
flowchart LR
    A["idx: [B, T]\ngrowing sequence"] --> B{"T > block_size?"}
    B -->|Yes| C["idx[:, -block_size:]\n[B, block_size]"]
    B -->|No| D["idx unchanged\n[B, T]"]
    C & D --> E["forward(idx_cond)\nlogits: [B, ≤block_size, C]"]
    E --> F["logits[:, -1, :]\n[B, vocab_size]"]
```

---

## Debugging Notes

- **IndexError in position embedding**: if `T > block_size` when calling `forward`, the position indices `[0, ..., T-1]` will exceed the embedding table range. Fix: always crop to `block_size` in `generate` and ensure `get_batch` uses `block_size`.
- **Device mismatch for `torch.arange`**: `torch.arange(T)` without `device=device` creates a CPU tensor. If the model is on CUDA, the embedding lookup fails with a device mismatch. Always specify `device=device` in `torch.arange`.
- **Forgetting the context crop in generate**: without `idx[:, -block_size:]`, the growing sequence eventually causes an out-of-bounds access to the positional embedding table at positions `block_size, block_size+1, ...`.
- **`pos_emb` shape**: `[T, n_embed]`, not `[B, T, n_embed]`. The batch dimension is handled by broadcasting. If you accidentally add a batch dimension to `pos_emb`, the shapes may still match (due to broadcasting), but you'd be doing extra work.
- **Learning rate**: after adding positional embeddings, the model has more parameters. If the learning rate is too high, training may become unstable. Karpathy notes this is currently not an issue at this scale.

---

## Practical Takeaways

1. Positional embeddings inject sequence order information that self-attention cannot discover on its own.
2. Learned positional embeddings (a second `nn.Embedding` table) are the GPT-2/3 approach and are simpler to implement than sinusoidal encodings.
3. The addition `x = tok_emb + pos_emb` uses broadcasting to share positional embeddings across all batch elements.
4. The context crop `idx[:, -block_size:]` in `generate` is mandatory — without it, sequence generation breaks as soon as the sequence exceeds `block_size`.
5. `torch.arange(T, device=device)` — always specify the device; otherwise you will get device mismatch errors on CUDA.

---

## Further Work

- Implement sinusoidal positional encoding (as in the original "Attention Is All You Need" paper) and compare training curves. Do learned and sinusoidal encodings give similar performance on Tiny Shakespeare?
- Inspect the learned positional embedding vectors after training: are nearby positions (e.g., 0 and 1) more similar to each other than distant positions (e.g., 0 and 7)?
- Implement Rotary Position Embeddings (RoPE), used by LLaMA. How does this differ from the additive approach?
- What happens if you set all positional embeddings to zero and train? What does the model learn without positional information?
