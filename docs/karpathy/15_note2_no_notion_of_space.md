# Chapter 15: Note 2 — Attention Has No Notion of Space, Operates Over Sets

---

## Purpose

This note clarifies a fundamental property of attention that distinguishes it from convolution: attention treats its inputs as an **unordered set of vectors**, not as a spatially arranged sequence. This is why positional encodings must be added explicitly — without them, attention is permutation-invariant and cannot distinguish token positions.

---

## Core Concepts

### Attention is permutation-invariant

If you shuffle the tokens in the input sequence before passing them through a self-attention layer, and apply the same permutation to the positional embeddings, the output is the same. More precisely: without positional embeddings, if you permute the input tokens, the attention mechanism simply permutes its outputs in the same way — it has no intrinsic notion of which token is "first" or "last".

This is because the query-key dot product only measures compatibility between token content — it has no spatial bias. A token at position 7 and a token at position 1 are treated identically by the attention mechanism if their content vectors are the same.

### Contrast with convolution

A convolutional kernel is applied at a specific spatial location with a fixed offset pattern:

```
output[t] = Σ_{k=-r}^{r} w_k · input[t + k]
```

The kernel weights `w_k` are indexed by offset `k`, so there is an explicit notion of spatial relationship. The kernel always gives weight `w_{-1}` to the token one position to the left, regardless of content.

Attention has no such spatial structure:

```
output[t] = Σ_{s} softmax(q_t · k_s / √d) · v_s
```

The weight assigned to token `s` depends on the content of both `t` and `s`, not on their relative positions.

### Positional encoding is the fix

Since attention operates on sets, positional information must be injected externally. This is exactly what the positional embedding table does (Chapter 12): it adds a position-specific vector to each token embedding before attention is applied.

With positional embeddings:
- The content of the embedding at position `t` is `tok_emb[t] + pos_emb[t]`.
- `pos_emb[t]` is unique to position `t` and is learned during training.
- The attention mechanism can now use positional information because it is encoded in the vectors being attended to.

### Implications for architecture

The set-nature of attention has several practical implications:
1. **Arbitrary input order**: attention can handle inputs in any order, as long as positional embeddings are applied. This enables architectures like BERT that process text bidirectionally.
2. **Variable sequence length**: since there is no fixed spatial structure, attention naturally handles sequences of different lengths (up to `block_size`).
3. **Non-sequential inputs**: attention can be applied to sets that are not sequences at all — images (ViT treats image patches as a set), graphs (attention over graph nodes), etc.

---

## Technical Background

### Formal permutation-invariance

Let $P$ be a permutation matrix (a square matrix that rearranges rows). For a set of token vectors $X \in \mathbb{R}^{T \times d}$:

Without positional encodings:
$$\text{Attention}(PX, PX, PX) = P \cdot \text{Attention}(X, X, X)$$

The attention mechanism is equivariant to permutations of the input — permuting the input permutes the output by the same permutation. This means the mechanism cannot distinguish the position of a token from its content.

With positional encodings $E$:
$$\text{Attention}(PX + PE, PX + PE, PX + PE) \neq P \cdot \text{Attention}(X + E, X + E, X + E)$$

Because $PE \neq P(E)$ in general — the positional encodings break the permutation symmetry.

### Why this is unlike RNNs

RNNs process tokens sequentially: $h_t = f(h_{t-1}, x_t)$. Position is implicitly encoded in the order of processing. Attention has no such sequential processing — all tokens are processed simultaneously, so position must be made explicit.

---

## Code Walkthrough

No new code is added in this note. To demonstrate the permutation-invariance property:

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

n_embed   = 32
head_size = 16
block_size = 8

class HeadNoPosEnc(nn.Module):
    """Self-attention without positional encodings — demonstrates permutation invariance."""
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * head_size**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        v   = self.value(x)
        return wei @ v

# Create a head and a random input
head = HeadNoPosEnc(head_size)
torch.manual_seed(42)
x    = torch.randn(1, 4, n_embed)   # [1, 4, 32]

# Permutation: swap positions 1 and 2
perm = [0, 2, 1, 3]
x_perm = x[:, perm, :]             # [1, 4, 32] with positions swapped

out      = head(x)                  # [1, 4, 16]
out_perm = head(x_perm)             # [1, 4, 16]

# Output is permuted in the same way (equivariance, not strict invariance)
print(torch.allclose(out[:, perm, :], out_perm, atol=1e-5))
# Note: due to the causal mask, this is not perfectly symmetric
# (the mask breaks equivariance asymmetrically)
# But without the causal mask (encoder attention), equivariance holds exactly.
```

---

## Implementation Details

- **Causal mask partially breaks equivariance**: the triangular mask in decoder attention introduces an asymmetry — token 0 can only see itself, but token 7 can see all 8 tokens. This means decoder attention is NOT fully permutation-equivariant, even without positional encodings. The set-nature holds in the sense that attention computes dot products over content, but the mask constrains which interactions are allowed.
- **Encoder attention is fully equivariant**: without the causal mask (encoder block), self-attention is strictly permutation-equivariant. Shuffling the input permutes the output by the same permutation.
- **Positional embeddings break equivariance**: once positional embeddings are added, the content of each token's vector depends on its position, so shuffling tokens produces different results.

---

## Code Examples

```python
# Demonstrating that attention sees a SET of vectors, not a sequence
# (simplified, without causal mask)

import torch
import torch.nn as nn

torch.manual_seed(0)
d = 4   # dimension

W_q = nn.Linear(d, d, bias=False)
W_k = nn.Linear(d, d, bias=False)
W_v = nn.Linear(d, d, bias=False)

# Three tokens
x = torch.randn(3, d)   # [3, 4]

# Permutation: [2, 0, 1]
perm = [2, 0, 1]
x_p  = x[perm]          # [3, 4]

def attend(x):
    """Encoder (full) attention — no mask."""
    q = W_q(x)     # [3, 4]
    k = W_k(x)     # [3, 4]
    v = W_v(x)     # [3, 4]
    w = torch.softmax(q @ k.T / d**0.5, dim=-1)   # [3, 3]
    return w @ v   # [3, 4]

out   = attend(x)         # [3, 4]
out_p = attend(x_p)       # [3, 4]

# The permuted output equals the permuted original output
print(torch.allclose(out[perm], out_p, atol=1e-6))   # True
```

---

## Mermaid Diagrams

### Attention vs convolution: spatial awareness

```mermaid
flowchart LR
    subgraph "Convolution"
        C1["Fixed kernel\nw_{-1}, w_0, w_1\napplied at each position"]
        C2["Spatial offsets\nare hardcoded"]
        C3["Token at t-1\nalways gets weight w_{-1}"]
    end

    subgraph "Attention (without pos enc)"
        A1["Weights computed\nfrom content\nq_t · k_s / √d"]
        A2["No spatial structure\ntreats as a SET"]
        A3["Token at s gets weight\nbased on its KEY,\nregardless of position"]
    end

    P["Positional\nEncoding"] --> A1
    P --> A3
    note["Without positional encoding:\nattention cannot tell position 0 from position 7"]
```

### Set nature of attention

```mermaid
flowchart TD
    subgraph "Input (permutation-invariant view)"
        V1["vector_A\n[d]"]
        V2["vector_B\n[d]"]
        V3["vector_C\n[d]"]
    end

    V1 & V2 & V3 --> ATT["Self-Attention\n(no positional info)"]
    ATT --> O1["out_A\n[d]"]
    ATT --> O2["out_B\n[d]"]
    ATT --> O3["out_C\n[d]"]

    note["Which output corresponds to which\ninput depends only on content,\nnot on input order"]
```

---

## Debugging Notes

- **Confusing equivariance with invariance**: attention is equivariant to permutations (output permutes the same way as input), not invariant (output unchanged regardless of permutation). Global pooling (e.g., mean over tokens) is invariant.
- **Positional embedding not added**: if you forget to add `pos_emb` to `tok_emb`, the model processes tokens as a set with no positional information. Training may still work to some extent (the model might still learn token co-occurrence patterns), but the model cannot learn positional dependencies like "the verb tends to follow the subject at distance 2".
- **Causal mask and permutation**: in decoder attention, the causal mask means the attention is NOT equivariant to arbitrary permutations (only to permutations that preserve the order). Do not test permutation equivariance with the causal mask enabled.

---

## Practical Takeaways

1. Self-attention is an operation over a set of vectors — it has no built-in notion of order or position.
2. Positional encodings are essential to give the model positional awareness. Without them, the model cannot distinguish which position a token is in.
3. The set-nature is a feature, not a bug: it enables attention to be applied to any set of objects (image patches, graph nodes, etc.).
4. Convolution is spatially biased (fixed kernel offsets). Attention is content-based (data-dependent weights). They are complementary, not identical.
5. Encoder attention (no causal mask) is fully permutation-equivariant. Decoder attention (causal mask) breaks this symmetry.

---

## Further Work

- Implement absolute positional encoding (the sinusoidal version) and plot the positional embedding vectors. What pattern emerges?
- Implement a model without any positional encoding and train it on Tiny Shakespeare. How much worse is the validation loss? Can it still produce coherent text?
- Read about Relative Positional Encoding (RPE) and ALiBi. How do they differ from the additive positional embedding approach?
- Try applying self-attention to an image: reshape a 8×8 image into 64 pixel patches (each treated as a token) and apply a self-attention head. Visualise the attention weights.
