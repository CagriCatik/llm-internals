# Chapter 11: Minor Code Cleanup

---

## Purpose

Before adding the self-attention mechanism to the model, Karpathy performs a series of small but important refactoring steps on the `BigramLanguageModel` class. These changes do not affect behaviour at this stage but set up the correct architecture for what follows: introducing an intermediate embedding dimension `n_embed`, a separate language modelling head, and the positional embedding table. This chapter is about structural hygiene — making the code extensible.

---

## Core Concepts

### Removing the vocab_size argument

The original `BigramLanguageModel.__init__(self, vocab_size)` takes `vocab_size` as an argument. Karpathy observes that `vocab_size` is already defined as a global variable in the script, so passing it as an argument is redundant. He removes it.

This is a minor simplification. In production code, avoiding global dependencies is usually preferred — but for a pedagogical script this simplification is acceptable.

### Introducing n_embed

The embedding dimension `n_embed` (number of embedding dimensions) is introduced. In the original bigram model, the embedding table had shape `[vocab_size, vocab_size]` — the embedding dimension and the vocabulary size were the same. This allowed the embedding output to be used directly as logits.

Now:

- The embedding table has shape `[vocab_size, n_embed]` — each token maps to an `n_embed`-dimensional vector.
- A separate linear layer (the "language modelling head") maps from `n_embed` to `vocab_size` to produce the logits.

`n_embed = 32` is chosen (GitHub Copilot suggestion, as Karpathy notes).

This is the separation of concerns that all real models use: the embedding dimension is an internal representation dimension (tunable), while the vocabulary size is fixed by the data.

### The language modelling head

```python
self.lm_head = nn.Linear(n_embed, vocab_size)
```

This is a linear projection from the `n_embed`-dimensional hidden state to `vocab_size` logits. It has no bias in some implementations, but Karpathy uses the default (bias=True).

The forward pass becomes:
```python
tok_emb = self.token_embedding_table(idx)    # [B, T, n_embed]
logits  = self.lm_head(tok_emb)              # [B, T, vocab_size]
```

At this point, this adds a useless linear layer on top of the embedding (it introduces an intermediate dimension but otherwise the model is equivalent). The layer becomes meaningful when self-attention and other components are inserted between the embedding and the head.

### Naming variable C correctly

Karpathy notes that after separating n_embed from vocab_size, the dimension `C` in `logits.shape = [B, T, C]` is now `n_embed`, not `vocab_size`. When computing the loss, the final logits (after `lm_head`) have `C = vocab_size`. The intermediate representations have `C = n_embed`. This distinction matters as the architecture grows.

---

## Technical Background

### nn.Linear as a projection

`nn.Linear(in_features, out_features)` applies the transformation:

$$\text{output} = \text{input} \cdot W^T + b$$

where $W$ has shape `[out_features, in_features]` and $b$ has shape `[out_features]`. For `nn.Linear(n_embed, vocab_size)`:

- Input: `[B, T, n_embed]`
- Weight: `[vocab_size, n_embed]`
- Output: `[B, T, vocab_size]`

PyTorch applies the linear transformation to the last dimension, broadcasting over all preceding dimensions.

### Why n_embed = 32

The embedding dimension `n_embed` is a hyperparameter that controls:

- The capacity of the token representation.
- The size of all intermediate computations (attention key/query/value dimensions are typically fractions of `n_embed`).
- Memory usage (proportional to `n_embed`).

Starting with `n_embed = 32` is a reasonable small value for the pedagogical Shakespeare model. The final scaled-up model uses `n_embed = 384`.

---

## Code Walkthrough

### Before cleanup (Chapter 04)

```python
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
        # output: [B, T, vocab_size] — used directly as logits

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)   # [B, T, vocab_size]
        # ...
```

### After cleanup

```python
n_embed   = 32   # embedding dimension (hyperparameter)
vocab_size = 65  # from data

class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Token embedding: [vocab_size, n_embed]
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        # Language model head: [n_embed, vocab_size]
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        # idx: [B, T]
        tok_emb = self.token_embedding_table(idx)   # [B, T, n_embed]
        logits  = self.lm_head(tok_emb)             # [B, T, vocab_size]

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape   # C = vocab_size here
            logits  = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss
```

The `generate` method is unchanged.

### Parameter count

- Before: `nn.Embedding(65, 65)` → 4,225 parameters.
- After: `nn.Embedding(65, 32)` + `nn.Linear(32, 65)` → 2,080 + 2,080 = 4,160 parameters (slightly fewer due to the factorisation).

---

## Implementation Details

- **`n_embed` as a global**: Karpathy accesses `n_embed` from the global scope inside the class definition. In production code, pass it as an `__init__` argument.
- **`nn.Linear` default bias**: `nn.Linear(n_embed, vocab_size)` includes a bias vector of shape `[vocab_size]`. This adds 65 extra parameters. It makes no functional difference at this stage.
- **`C = vocab_size` in the loss reshaping**: after `lm_head`, `logits.shape = [B, T, vocab_size]`. The `C` extracted via `B, T, C = logits.shape` is `vocab_size = 65`, which is correct for `F.cross_entropy`.
- **The intermediate `tok_emb` variable**: `tok_emb` has shape `[B, T, n_embed]` and represents the token embeddings before any transformation. The variable name makes the two-stage pipeline explicit: embed → project to logits.
- **No change to generation**: the `generate` method uses `logits[:, -1, :]` which correctly gets the last time step from the `[B, T, vocab_size]` output of `lm_head`.

---

## Code Examples

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

# Global hyperparameters
vocab_size = 65
n_embed    = 32

class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        # shape: [65, 32]
        self.lm_head = nn.Linear(n_embed, vocab_size)
        # weight shape: [65, 32], bias shape: [65]

    def forward(self, idx, targets=None):
        # idx: [B, T] — integer token indices
        tok_emb = self.token_embedding_table(idx)   # [B, T, 32]
        logits  = self.lm_head(tok_emb)             # [B, T, 65]

        loss = None
        if targets is not None:
            B, T, C = logits.shape                  # C = 65
            logits  = logits.view(B * T, C)         # [B*T, 65]
            targets = targets.view(B * T)            # [B*T]
            loss = F.cross_entropy(logits, targets)  # scalar

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)                    # [B, T, 65]
            logits = logits[:, -1, :]                # [B, 65]
            probs  = F.softmax(logits, dim=-1)       # [B, 65]
            idx_next = torch.multinomial(probs, 1)   # [B, 1]
            idx = torch.cat([idx, idx_next], dim=1)  # [B, T+1]
        return idx

# Verify parameter count
model = BigramLanguageModel()
total = sum(p.numel() for p in model.parameters())
print(f"Parameters: {total:,}")   # 4,160
```

---

## Mermaid Diagrams

### Architecture before and after cleanup

```mermaid
flowchart TD
    subgraph "Before (Chapter 04)"
        A1["idx: [B, T]"] --> B1["nn.Embedding(65, 65)\n[65, 65]"]
        B1 --> C1["logits: [B, T, 65]\n= logits directly"]
    end

    subgraph "After (Chapter 11)"
        A2["idx: [B, T]"] --> B2["nn.Embedding(65, 32)\n[65, 32]"]
        B2 --> C2["tok_emb: [B, T, 32]"]
        C2 --> D2["nn.Linear(32, 65)"]
        D2 --> E2["logits: [B, T, 65]"]
    end

    note["Space between embedding\nand logits will be filled\nby: self-attention,\nfeedforward, etc."]
```

---

## Debugging Notes

- **Shape mismatch in lm_head**: if `tok_emb` has shape `[B, T, n_embed]` but `lm_head` expects a different input dimension, you get a matrix dimension error. Verify `n_embed` matches between the embedding and the linear layer.
- **`C = vocab_size` assumption in loss**: after adding self-attention (Chapter 20), the intermediate tensor `x` will have `C = n_embed`. But the loss reshape uses `C` from `logits.shape` which is after `lm_head`, so `C = vocab_size`. Do not confuse the two.
- **Global `n_embed` vs argument**: using globals is fine for the script but creates subtle bugs if you instantiate multiple models with different `n_embed`. Use `self.n_embed` and pass through `__init__` for reusable code.
- **Forgetting to update `model = BigramLanguageModel()`**: after removing the `vocab_size` argument, the constructor call must also be updated to `BigramLanguageModel()`.

---

## Practical Takeaways

1. Separating the embedding dimension (`n_embed`) from the vocabulary size (`vocab_size`) is a standard architectural decision. They are distinct: one is a model hyperparameter, the other is a data property.
2. The `lm_head` linear layer creates the "vocabulary projection" — mapping from the hidden state to logit scores over the vocabulary. It is the final layer of every GPT-style model.
3. The space between `tok_emb` and `lm_head` (currently empty) is where all the Transformer computation will be inserted: self-attention, feedforward, residual connections, layer norm.
4. `n_embed` controls model capacity. Everything that follows (attention head sizes, feedforward inner dimension) is expressed as a multiple or fraction of `n_embed`.
5. These cleanup steps have zero effect on model behaviour at this stage — they are purely structural preparation.

---

## Further Work

- Print the model's parameter count before and after the cleanup. Why are there fewer parameters after?
- Add `n_embed` and `vocab_size` as arguments to `__init__` instead of using globals. What changes in the constructor call and the training script?
- Verify that training the cleaned-up model gives the same loss curve as the original bigram model.
- What would happen if you set `n_embed = vocab_size = 65`? Would the model be equivalent to the original bigram model?
