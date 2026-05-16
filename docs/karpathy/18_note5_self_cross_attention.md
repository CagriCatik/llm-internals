# Chapter 18: Note 5 — Attention vs. Self-Attention vs. Cross-Attention

---

## Purpose

This note clarifies the terminology around different variants of the attention mechanism. "Attention" is the general mechanism. "Self-attention" is the specific case where queries, keys, and values all come from the same source. "Cross-attention" is when queries come from one source and keys/values come from a different source. Understanding this distinction is essential for reading papers and building encoder-decoder models.

---

## Core Concepts

### Self-attention: same source for Q, K, V

In self-attention, the three projections (query, key, value) are all computed from the same input `x`:

```python
k = self.key(x)    # x → key
q = self.query(x)  # x → query
v = self.value(x)  # x → value
```

The nodes are "looking at each other" — each token attends to other tokens in the same sequence. This is the attention type implemented in the lecture.

### Cross-attention: separate source for K, V

In cross-attention, the queries come from one set of tokens (`x`, the "receiver"), but the keys and values come from a different set of tokens (`context`, the "source"):

```python
k = self.key(context)    # context → key
q = self.query(x)        # x → query
v = self.value(context)  # context → value
```

This allows one set of tokens to "read information from" a completely separate set of tokens. The receivers (`x`) determine what they are looking for (queries), and the sources (`context`) provide what they contain (keys) and what they communicate (values).

### Application in encoder-decoder Transformers

In the original Transformer for machine translation:

- The **encoder** processes the French input with self-attention. No causal mask. Output: a sequence of context vectors.
- The **decoder** generates English tokens with:
  - Self-attention (causal) over the tokens generated so far.
  - **Cross-attention** to the encoder's output — queries from the decoder's current state, keys and values from the encoder's output.

The cross-attention allows the decoder to "consult" the encoded French sentence at every step of English generation.

### This lecture: self-attention only

The lecture implements a decoder-only model (no encoder, no conditioning). The self-attention blocks use `x` as the source for all of Q, K, V. There is no cross-attention because there is nothing to cross-attend to.

---

## Technical Background

### Formal definitions

**General attention**:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

Where Q, K, V can come from any sources.

**Self-attention**:
$$Q = xW_Q, \quad K = xW_K, \quad V = xW_V$$
Same source `x` for all three.

**Cross-attention**:
$$Q = x_{\text{decoder}} W_Q, \quad K = x_{\text{encoder}} W_K, \quad V = x_{\text{encoder}} W_V$$
Different sources for Q vs. K/V.

### Sequence lengths in cross-attention

In cross-attention:

- Q has shape `[B, T_dec, head_size]` — one query per decoder token.
- K has shape `[B, T_enc, head_size]` — one key per encoder token.
- V has shape `[B, T_enc, head_size]` — one value per encoder token.
- Attention matrix: `Q @ K.T` → `[B, T_dec, T_enc]` — not square!
- Output: `[B, T_dec, T_enc] @ [B, T_enc, head_size]` → `[B, T_dec, head_size]`.

The decoder tokens (rows) can attend to any encoder token (columns). No causal mask is needed because the encoder output is fully available.

---

## Code Walkthrough

### Self-attention (current implementation)

```python
class Head(nn.Module):
    def forward(self, x):
        B, T, C = x.shape
        # ALL projections from the same source x
        k = self.key(x)     # [B, T, head_size]
        q = self.query(x)   # [B, T, head_size]
        v = self.value(x)   # [B, T, head_size]

        wei = q @ k.transpose(-2, -1) * C**-0.5   # [B, T, T]
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        return wei @ v   # [B, T, head_size]
```

### Cross-attention (hypothetical extension)

```python
class CrossAttentionHead(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        # No tril needed — cross-attention is not causal

    def forward(self, x, context):
        # x: [B, T_dec, n_embed] — decoder tokens (queries)
        # context: [B, T_enc, n_embed] — encoder output (keys + values)
        B, T_dec, _ = x.shape
        T_enc        = context.shape[1]

        q = self.query(x)          # [B, T_dec, head_size]
        k = self.key(context)      # [B, T_enc, head_size]
        v = self.value(context)    # [B, T_enc, head_size]

        # [B, T_dec, hs] @ [B, hs, T_enc] → [B, T_dec, T_enc]
        wei = q @ k.transpose(-2, -1) * (k.shape[-1]**-0.5)
        # No causal mask — cross-attention sees all encoder positions
        wei = F.softmax(wei, dim=-1)

        return wei @ v   # [B, T_dec, T_enc] @ [B, T_enc, hs] → [B, T_dec, hs]
```

---

## Implementation Details

- **No causal mask in cross-attention**: the decoder token at position `t` can attend to any encoder position (including those that correspond to "future" source tokens). The encoder has already processed the full source sequence.
- **Source tokens can have different length**: `T_enc` and `T_dec` can differ. This is common in translation: a French sentence of 12 tokens may translate to an English sentence of 9 tokens.
- **Cross-attention in the encoder-decoder Transformer**: in the original paper, each decoder block has 3 sublayers:
  1. Masked self-attention (causal, over decoder tokens).
  2. Cross-attention (to encoder output).
  3. Feedforward network.
- **This lecture**: only sublayers 1 and 3 are implemented. Sublayer 2 (cross-attention) is omitted because there is no encoder.

---

## Code Examples

```python
# Illustrate self-attention vs cross-attention shapes

import torch

B, T_dec, T_enc, C, hs = 2, 6, 8, 32, 16

import torch.nn as nn
W_q = nn.Linear(C, hs, bias=False)
W_k = nn.Linear(C, hs, bias=False)
W_v = nn.Linear(C, hs, bias=False)

# Self-attention: same source
x = torch.randn(B, T_dec, C)
q = W_q(x)   # [B, T_dec, hs]
k = W_k(x)   # [B, T_dec, hs]
v = W_v(x)   # [B, T_dec, hs]
wei = q @ k.transpose(-2, -1)   # [B, T_dec, T_dec] — SQUARE
print("Self-attention wei shape:", wei.shape)   # [2, 6, 6]

# Cross-attention: different sources
context = torch.randn(B, T_enc, C)
q_cross = W_q(x)         # [B, T_dec, hs] — from decoder
k_cross = W_k(context)   # [B, T_enc, hs] — from encoder
v_cross = W_v(context)   # [B, T_enc, hs] — from encoder
wei_cross = q_cross @ k_cross.transpose(-2, -1)   # [B, T_dec, T_enc] — RECTANGULAR
out_cross = wei_cross @ v_cross   # [B, T_dec, T_enc] @ [B, T_enc, hs] → [B, T_dec, hs]
print("Cross-attention wei shape:", wei_cross.shape)   # [2, 6, 8]
print("Cross-attention output:", out_cross.shape)      # [2, 6, 16]
```

---

## Mermaid Diagrams

### Self-attention vs cross-attention data flow

```mermaid
flowchart TD
    subgraph "Self-Attention"
        X1["x: [B, T, n_embed]"] --> Q1["W_q → q: [B, T, hs]"]
        X1 --> K1["W_k → k: [B, T, hs]"]
        X1 --> V1["W_v → v: [B, T, hs]"]
        Q1 & K1 --> W1["wei = q@k.T\n[B, T, T] (square)"]
        W1 & V1 --> O1["out: [B, T, hs]"]
    end

    subgraph "Cross-Attention"
        XD["x_decoder: [B, T_dec, n_embed]"] --> Q2["W_q → q: [B, T_dec, hs]"]
        XE["x_encoder: [B, T_enc, n_embed]"] --> K2["W_k → k: [B, T_enc, hs]"]
        XE --> V2["W_v → v: [B, T_enc, hs]"]
        Q2 & K2 --> W2["wei = q@k.T\n[B, T_dec, T_enc] (rectangular)"]
        W2 & V2 --> O2["out: [B, T_dec, hs]"]
    end
```

---

## Debugging Notes

- **Cross-attention with causal mask**: in an encoder-decoder model, the cross-attention block should NOT use a causal mask (the encoder output is fully available). Only the self-attention within the decoder is causal. Accidentally applying the causal mask to cross-attention would prevent decoder tokens from attending to most encoder positions.
- **Wrong source for K in cross-attention**: if you accidentally use `x_decoder` for keys instead of `x_encoder`, you get self-attention, not cross-attention. Check that `k = self.key(context)` uses `context`, not `x`.
- **Shape mismatch in cross-attention**: `wei` has shape `[B, T_dec, T_enc]`. If `T_dec != T_enc`, a causal mask of shape `[T, T]` cannot be applied directly. For cross-attention, do not apply a causal mask.
- **Forgetting to pass `context` to cross-attention**: if the forward signature is `forward(self, x)` but you need `forward(self, x, context)`, the call will fail with a wrong number of arguments.

---

## Practical Takeaways

1. Self-attention: Q, K, V all from the same source (`x`). Tokens look at each other.
2. Cross-attention: Q from decoder, K and V from encoder. Decoder tokens look at encoder tokens.
3. Cross-attention attention matrix is rectangular `[B, T_dec, T_enc]`, not square.
4. Cross-attention does not use a causal mask — the encoder output is fully available to all decoder positions.
5. The lecture implements only self-attention (no encoder, no cross-attention). This is the decoder-only GPT architecture.

---

## Further Work

- Implement an encoder-decoder model for character-level translation: train a model to translate lowercase text to uppercase text using an encoder (self-attention) + decoder (self-attention + cross-attention).
- Read the original "Attention Is All You Need" paper's Figure 1 in detail. Identify which blocks use self-attention and which use cross-attention.
- What is the parameter count of a cross-attention head vs. a self-attention head with the same head_size? (They are the same — the three linear layers have the same sizes.)
- When might you use cross-attention even without an encoder? (Hint: imagine conditioning image generation on a text caption.)
