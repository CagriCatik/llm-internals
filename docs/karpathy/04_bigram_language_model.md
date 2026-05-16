# Chapter 04: Simplest Baseline — Bigram Language Model, Loss, Generation

---

## Purpose

This chapter implements the first neural network: the bigram language model. It is the simplest possible language model — each prediction depends only on the immediately preceding token, with no memory of anything further back. Despite its simplicity, it establishes the full PyTorch scaffolding (forward pass, loss computation, generation loop) that the Transformer will later plug into. Every interface contract defined here is preserved when self-attention is added.

---

## Core Concepts

### The bigram model

A **bigram model** predicts the next token based only on the current token. It learns a table of conditional probabilities:

$$P(\text{next} = j \mid \text{current} = i)$$

for every pair $(i, j)$ in the vocabulary. With `vocab_size = 65`, this is a 65×65 table. In the neural network formulation, this table is the weight matrix of an `nn.Embedding(vocab_size, vocab_size)` layer. Each row is the vector of logits (unnormalised log-probabilities) for what comes next given the current token.

### nn.Embedding as a lookup table

`nn.Embedding(vocab_size, vocab_size)` stores a weight matrix of shape `[65, 65]`. When it receives an integer index (or a batch of them), it returns the corresponding row(s). This is the "pluck out a row" operation. PyTorch implements this as an efficient index operation, not a matrix multiply.

In the bigram model, the embedding size equals `vocab_size` because the output of the embedding *is* the logit vector for the next token. This will change in Chapter 12 when an intermediate embedding dimension `n_embed` is introduced.

### Cross-entropy loss and PyTorch shape conventions

`F.cross_entropy(logits, targets)` computes the mean negative log-likelihood. PyTorch's cross-entropy has a strict convention for multi-dimensional inputs:
- **logits shape expected**: `[N, C]` where `N` is the number of examples and `C` is the number of classes.
- **targets shape expected**: `[N]` of integer class indices.

Since the raw logits from the forward pass have shape `[B, T, C]`, they must be reshaped to `[B*T, C]`, and targets `[B, T]` must be reshaped to `[B*T]` before calling `F.cross_entropy`.

### Generation

The `generate(idx, max_new_tokens)` method implements autoregressive text generation:
1. Call `forward(idx)` to get logits `[B, T, C]`.
2. Take only the last time step: `logits[:, -1, :]` → shape `[B, C]`.
3. Apply softmax to convert logits to probabilities.
4. Sample one token per batch element using `torch.multinomial`.
5. Append the sampled token to `idx` and repeat.

The method is written in its most general form: it takes the full growing context as input each time. For the bigram model this is wasteful (only the last token matters), but the same function works correctly for the self-attention model later.

### Targets as optional

The forward function accepts `targets=None` to support generation mode. When targets are provided, loss is computed. When they are not, only logits are returned. This design makes a single `forward` method serve both training and inference.

---

## Technical Background

### Cross-entropy baseline

For a random model with `vocab_size = 65`, the expected cross-entropy loss is:

$$\mathcal{L}_{random} = -\log\left(\frac{1}{65}\right) = \log(65) \approx 4.174$$

The untrained bigram model produces loss ≈ 4.87, slightly above this baseline, because `nn.Embedding` weights are initialised with a small non-zero variance (default: standard normal), creating a slightly uneven initial distribution.

### Softmax and multinomial sampling

Softmax converts logits to a probability distribution:

$$p_i = \frac{e^{l_i}}{\sum_j e^{l_j}}$$

`torch.multinomial(probs, num_samples=1)` draws one sample from the categorical distribution defined by `probs`. This introduces randomness — each call can return a different token, which is why generation is non-deterministic.

### Shape arithmetic

| Tensor | Shape | Description |
|---|---|---|
| `idx` (input) | `[B, T]` | Integer token indices |
| `logits` (raw) | `[B, T, C]` | C = vocab_size = 65 |
| `logits` (reshaped) | `[B*T, C]` | For cross_entropy |
| `targets` (reshaped) | `[B*T]` | For cross_entropy |
| `logits[:, -1, :]` | `[B, C]` | Last-step logits for generation |
| `probs` | `[B, C]` | Softmax of last-step logits |
| `idx_next` | `[B, 1]` | One sampled token per batch row |

---

## Code Walkthrough

### BigramLanguageModel class

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        # token_embedding_table: [vocab_size, vocab_size]
        # Each row i = logits for what comes after token i
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx:    [B, T]  — input token indices
        # logits: [B, T, C]  — C = vocab_size
        logits = self.token_embedding_table(idx)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            # Reshape for cross_entropy: [B*T, C] and [B*T]
            logits  = logits.view(B * T, C)     # [B*T, C]
            targets = targets.view(B * T)        # [B*T]
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx: [B, T] — current context
        for _ in range(max_new_tokens):
            # Forward pass — logits: [B, T, C]
            logits, loss = self(idx)

            # Focus on last time step: [B, C]
            logits = logits[:, -1, :]

            # Probabilities: [B, C]
            probs = F.softmax(logits, dim=-1)

            # Sample next token: [B, 1]
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append to context: [B, T+1]
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
```

### Instantiation and forward pass

```python
m = BigramLanguageModel(vocab_size)
# For a sanity check with a single batch:
xb, yb = get_batch("train")    # xb: [4, 8], yb: [4, 8]
logits, loss = m(xb, yb)

print(logits.shape)  # [32, 65] — reshaped inside forward
print(loss)          # tensor(4.87...)
```

### Generating text before training

```python
# Start from a single newline character (token 0)
context = torch.zeros((1, 1), dtype=torch.long, device=device)  # [1, 1]
generated = m.generate(context, max_new_tokens=100)              # [1, 101]

print(decode(generated[0].tolist()))
# → random garbage (untrained model)
```

---

## Implementation Details

- **`nn.Embedding` vs `nn.Linear`**: embedding is an index operation (row lookup), not a matrix multiply. It is equivalent to a linear layer with a one-hot input, but much more efficient.
- **`logits.view(B*T, C)`**: `.view()` requires the tensor to be contiguous in memory. If it is not (after certain transpose operations), use `.reshape()` instead.
- **`targets=None` pattern**: this is a standard PyTorch design pattern. The forward function is called with targets during training and without them during inference/generation.
- **`dim=-1` in softmax**: applies softmax over the last dimension (the class/vocabulary dimension), which is `C`. Using `dim=0` or `dim=1` would give incorrect results.
- **`generate` is not `@torch.no_grad()`**: in this chapter, generation calls the full forward pass including gradient tracking. In the script version, generation is wrapped in `torch.no_grad()` for memory efficiency.
- **Single batch element for generation**: `context = torch.zeros((1, 1), ...)` — B=1, T=1. The `.generate()` call extends this to `[1, 1+max_new_tokens]`. Indexing into `[0]` on the result removes the batch dimension.

---

## Code Examples

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

vocab_size = 65
device = "cuda" if torch.cuda.is_available() else "cpu"

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
        # weight: [65, 65]

    def forward(self, idx, targets=None):
        # idx: [B, T]
        logits = self.token_embedding_table(idx)   # [B, T, C=65]
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits  = logits.view(B * T, C)         # [B*T, 65]
            targets = targets.view(B * T)            # [B*T]
            loss = F.cross_entropy(logits, targets)  # scalar
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)                    # [B, T, C]
            logits = logits[:, -1, :]                # [B, C]
            probs = F.softmax(logits, dim=-1)        # [B, C]
            idx_next = torch.multinomial(probs, 1)   # [B, 1]
            idx = torch.cat([idx, idx_next], dim=1)  # [B, T+1]
        return idx

model = BigramLanguageModel(vocab_size).to(device)

# Forward pass
xb, yb = get_batch("train")         # [4, 8], [4, 8]
logits, loss = model(xb, yb)
print(f"logits: {logits.shape}")    # [32, 65]
print(f"loss:   {loss.item():.4f}") # ~4.87

# Generation
ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
out = model.generate(ctx, max_new_tokens=100)[0].tolist()
print(decode(out))
```

---

## Mermaid Diagrams

### Bigram model forward pass

```mermaid
flowchart TD
    A["idx: [B, T]\ntoken indices"] --> B["nn.Embedding\n[vocab_size, vocab_size]\nrow lookup"]
    B --> C["logits: [B, T, C]\nC = vocab_size = 65"]
    C --> D{targets\nprovided?}
    D -->|Yes| E["logits.view(B*T, C)\n[B*T, 65]"]
    D -->|No| H["return logits, None"]
    E --> F["targets.view(B*T)\n[B*T]"]
    E & F --> G["F.cross_entropy\nscalar loss"]
    G --> H2["return logits, loss"]
```

### Generation loop

```mermaid
flowchart LR
    A["idx: [B, T]\nstart token(s)"] --> B["forward(idx)\nlogits: [B, T, C]"]
    B --> C["logits[:, -1, :]\n[B, C] last step only"]
    C --> D["softmax(dim=-1)\nprobs: [B, C]"]
    D --> E["multinomial(probs, 1)\nidx_next: [B, 1]"]
    E --> F["cat([idx, idx_next], dim=1)\n[B, T+1]"]
    F -->|repeat max_new_tokens times| B
    F --> G["final idx: [B, T+max_new_tokens]"]
```

---

## Debugging Notes

- **RuntimeError: Expected input batch_size (B*T) to match target batch_size (B*T)**: occurs if `logits.view(B*T, C)` and `targets.view(B*T)` disagree on the first dimension. Usually caused by a bug in the targets slice in `get_batch`.
- **ValueError: Expected 2D (unbatched) or 3D (batched) input to conv1d**: cross-entropy called with `[B, T, C]` instead of `[B*T, C]`. Always reshape before calling `F.cross_entropy`.
- **`dim` argument in softmax**: `F.softmax(logits, dim=-1)` — must be `-1` (the vocabulary dimension). Using `dim=0` softmaxes over the batch, `dim=1` over time, both wrong.
- **Generating from wrong context shape**: `generate` expects `[B, T]`. Passing a 1D tensor `[T]` causes shape errors downstream. Always start with `torch.zeros((1, 1), dtype=torch.long)`.
- **Loss higher than 4.174**: expected for an untrained model. Loss of exactly 4.174 would indicate perfectly uniform initial predictions, which is not the case with default weight initialisation.
- **Model output after `.view()`**: the return value of `forward` is the reshaped `logits` of shape `[B*T, C]` when targets are provided. The calling training loop should be aware of this shape change.

---

## Practical Takeaways

1. The bigram model is an `nn.Embedding(vocab_size, vocab_size)` — a lookup table where each row is the logit vector for what follows the corresponding token.
2. PyTorch's `F.cross_entropy` requires shape `[N, C]` for logits and `[N]` for targets. Always reshape from `[B, T, C]` before calling it.
3. The `generate` function is written in its final form here — it will not change as self-attention is added. Only the underlying `forward` method changes.
4. `torch.multinomial(probs, num_samples=1)` provides stochastic sampling. Replace with `torch.argmax(probs, dim=-1, keepdim=True)` for greedy decoding.
5. The untrained model has loss ~4.87 (slightly above the random baseline of 4.17) due to non-uniform weight initialisation. After training, the bigram model reaches ~2.5.

---

## Further Work

- Replace the `nn.Embedding` lookup with an explicit matrix multiply using a one-hot encoding. Verify that the outputs are identical (they should be).
- Implement greedy generation (`argmax` instead of `multinomial`) and compare output quality vs. sampling.
- Implement temperature scaling: divide logits by temperature `τ` before softmax. What happens at `τ → 0` (greedy) and `τ → ∞` (uniform random)?
- Extend the bigram model to a trigram model: use the two most recent tokens to predict the next one. How does this change the embedding table dimensions?
