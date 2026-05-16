# Chapter 17: Note 4 — Encoder Blocks vs. Decoder Blocks

---

## Purpose

This note explains the difference between encoder and decoder Transformer blocks, specifically the role of the causal mask. The distinction is simple: encoder blocks allow all tokens to attend to all other tokens (no mask), while decoder blocks enforce causal masking (no future tokens visible). This single line of code determines whether the model can be used for language generation or only for understanding/encoding tasks.

---

## Core Concepts

### The causal mask defines the block type

The `masked_fill` operation that sets future attention scores to `-inf`:

```python
wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
```

is the line that makes the block a **decoder block**. Remove this line and it becomes an **encoder block**.

### Decoder blocks

Decoder blocks use a causal (autoregressive) mask:

- Each token can only attend to itself and tokens that came before it.
- This ensures that during generation, each token is predicted using only information from the past.
- Required for language modelling and text generation.
- Used in: GPT, GPT-2, GPT-3, ChatGPT, nanoGPT.

The causal mask is also called the "autoregressive mask" or "look-ahead mask" in various papers.

### Encoder blocks

Encoder blocks have no causal mask — all tokens can attend to all other tokens:

- Token 0 can attend to tokens 1, 2, 3, ... (future, from a generation perspective).
- Token 7 can attend to tokens 0, 1, 2, ... (past).
- Every token has full bidirectional context.
- Cannot be used for autoregressive generation (the model has already "seen" the answer).
- Used for: classification, encoding, understanding tasks.
- Used in: BERT, T5's encoder, RoBERTa.

### Use cases

| Block type | Mask | Direction | Use case | Example models |
|---|---|---|---|---|
| Decoder | Causal (lower tri) | Left-to-right only | Language generation | GPT-2/3, ChatGPT |
| Encoder | None (full) | Bidirectional | Classification, encoding | BERT, RoBERTa |
| Both | Both | Encoder: full; Decoder: causal + cross | Seq-to-seq | T5, original Transformer |

### The lecture's choice

The lecture implements a **decoder-only** Transformer because the task is language generation (predict the next character). There is no external conditioning and no separate encoder. This matches GPT-2 and GPT-3 architecturally.

---

## Technical Background

### Why bidirectional attention cannot generate text

Suppose you want to generate token `t+1` given tokens `0..t`. In an encoder block, when generating token `t+1`, the model has already seen token `t+1` (as input to the encoder). This means the model cannot be used autoregressively — it would be predicting something it already has access to, making the task trivial and the training signal meaningless.

For generation, you must use a causal mask: each token can only see its past, not its future. This forces the model to make genuine predictions.

### BERT's masked language modelling workaround

BERT-style models are encoders (bidirectional). They solve the "you can see the answer" problem by **masking** a subset of tokens in the input (replacing them with a `[MASK]` token) and training the model to predict the masked tokens using context from both directions. This is a different training objective from next-token prediction.

---

## Code Walkthrough

### Decoder block (current implementation)

```python
class Head(nn.Module):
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
        wei = q @ k.transpose(-2, -1) * C**-0.5   # [B, T, T]
        # ── This line makes it a DECODER block: ──────────────────────
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        # ─────────────────────────────────────────────────────────────
        wei = F.softmax(wei, dim=-1)
        v   = self.value(x)
        return wei @ v
```

### Encoder block (hypothetical)

```python
class EncoderHead(nn.Module):
    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * C**-0.5   # [B, T, T]
        # ── No causal mask — encoder block: ──────────────────────────
        # (line removed)
        # ─────────────────────────────────────────────────────────────
        wei = F.softmax(wei, dim=-1)   # full attention
        v   = self.value(x)
        return wei @ v
```

---

## Implementation Details

- **One line difference**: the only code difference between an encoder and decoder attention block is the `masked_fill` line.
- **Buffer vs no buffer**: if you remove the `masked_fill`, the `tril` buffer becomes unused. You can also remove the `register_buffer` call.
- **Encoder attention weight matrix**: without masking, `wei` after softmax is a full `[B, T, T]` probability matrix where every row sums to 1 and all entries are non-negative. Every token attends to every other token.
- **Cannot generate autoregressively with encoder**: if you try to use an encoder block in a generation loop, each step of generation would see the future tokens that haven't been generated yet (from the context window), making generation semantically incorrect.

---

## Code Examples

```python
import torch
from torch.nn import functional as F

B, T, C = 1, 4, 8

# Toy attention weight matrix before masking
q = torch.randn(B, T, C)
k = torch.randn(B, T, C)

wei_full = q @ k.transpose(-2, -1) * C**-0.5  # [1, 4, 4]

# ── Decoder: causal mask ─────────────────────────────────────────────
tril     = torch.tril(torch.ones(T, T))
wei_dec  = wei_full.clone()
wei_dec  = wei_dec.masked_fill(tril == 0, float("-inf"))
wei_dec  = F.softmax(wei_dec, dim=-1)
print("Decoder attention (causal):")
print(wei_dec[0])
# Row 0: [1, 0, 0, 0]  ← only sees self
# Row 3: [p1, p2, p3, p4] ← sees all

# ── Encoder: no mask ─────────────────────────────────────────────────
wei_enc  = F.softmax(wei_full, dim=-1)
print("\nEncoder attention (bidirectional):")
print(wei_enc[0])
# All rows: [p1, p2, p3, p4] ← all tokens attend to all tokens
```

---

## Mermaid Diagrams

### Encoder vs. decoder attention

```mermaid
flowchart TD
    subgraph "Decoder Block (our model)"
        D1["wei = q @ k.T / √d\n[B, T, T]"]
        D2["masked_fill upper tri → -inf\n[B, T, T]"]
        D3["softmax(dim=-1)\n[B, T, T] causal"]
        D1 --> D2 --> D3
        note_d["ONLY past tokens visible\nUsed for generation"]
    end

    subgraph "Encoder Block (BERT-style)"
        E1["wei = q @ k.T / √d\n[B, T, T]"]
        E2["(no masking)"]
        E3["softmax(dim=-1)\n[B, T, T] full"]
        E1 --> E2 --> E3
        note_e["ALL tokens visible\nUsed for encoding/classification"]
    end
```

### Attention patterns

```mermaid
flowchart LR
    subgraph "Decoder attention matrix [4×4]"
        DC["■ □ □ □\n■ ■ □ □\n■ ■ ■ □\n■ ■ ■ ■\n(■ = attended, □ = masked)"]
    end
    subgraph "Encoder attention matrix [4×4]"
        EC["■ ■ ■ ■\n■ ■ ■ ■\n■ ■ ■ ■\n■ ■ ■ ■\n(all attend to all)"]
    end
```

---

## Debugging Notes

- **Encoder mask left in by mistake**: if you have a classification model (encoder) but forgot to remove the causal mask, tokens can only use left-context. The model will perform poorly on tasks requiring right-context (e.g., predicting sentiment from a word that depends on words that follow it).
- **Decoder without mask (accidentally)**: if you remove the causal mask from a language model, training seems to work fine (the model can predict next tokens easily since it can see them). But at generation time, the model will produce incoherent text because it was trained with full attention but must generate without seeing future tokens.
- **Sequence-to-sequence confusion**: in the original Transformer (encoder-decoder), the encoder uses full attention AND the decoder uses causal attention PLUS cross-attention to the encoder. Do not confuse the three block types.

---

## Practical Takeaways

1. The causal mask (`masked_fill`) is the single line of code that distinguishes a decoder block from an encoder block.
2. Decoder blocks are used for autoregressive generation (GPT-style). Encoder blocks are used for bidirectional understanding (BERT-style).
3. If you want to build a sequence-to-sequence model, you need both: an encoder (no mask) to process the input, and a decoder (causal mask + cross-attention) to generate the output.
4. You cannot use an encoder block for autoregressive text generation — the model would see future tokens and the training signal would be trivially easy.
5. The lecture uses a decoder-only Transformer — there is no encoder and no cross-attention. This is the GPT/nanoGPT architecture.

---

## Further Work

- Convert the `Head` class to an encoder head by removing the `masked_fill`. Train it on Tiny Shakespeare with a masked language modelling objective (randomly mask 15% of tokens, predict them). How does it compare to the decoder?
- Implement a simple sequence-to-sequence model with a 2-layer encoder and 2-layer decoder. What additional connections are needed?
- Read the BERT paper to understand how masked language modelling works. What are the differences from next-token prediction?
- Why can't you use a decoder-only model for bidirectional text understanding? Give a concrete example where left-context alone is insufficient.
