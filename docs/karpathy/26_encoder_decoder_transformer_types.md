# Chapter 26: Encoder vs. Decoder vs. Both — Transformer Types

---

## Purpose

Now that the programming is complete, Karpathy explains why the architecture diagram in the "Attention Is All You Need" paper looks so different from what was built. The lecture's model is a **decoder-only Transformer** — it has no encoder, no cross-attention, and no conditioning on an external source. This chapter places the built model in the broader context of encoder-decoder, encoder-only, and decoder-only architectures.

---

## Core Concepts

### What the paper's diagram shows

The original "Attention Is All You Need" Transformer has two separate towers:

- **Encoder** (left): processes the source sequence (e.g., French) with full bidirectional attention. No causal mask.
- **Decoder** (right): generates the target sequence (e.g., English) with:
  1. Causal self-attention (cannot see future target tokens).
  2. **Cross-attention** to the encoder's output.
  3. Feedforward network.

The paper uses this architecture for machine translation — conditioned generation (translate this French sentence into English).

### What the lecture builds

The lecture builds a **decoder-only** Transformer:

- No encoder.
- No cross-attention.
- Causal self-attention only.
- The model is not conditioned on any external input — it just generates text from nothing.

This matches GPT-1, GPT-2, GPT-3, and ChatGPT's underlying architecture.

### Why decoder-only for language modelling

The task is: given a sequence of characters, predict the next character. This is **unconditioned generation** — there is no external context to condition on. There is no French sentence being translated. The model simply needs to model the distribution of text and sample from it.

A decoder-only model is sufficient because:

- The causal mask provides the right training signal (predict next token from past tokens).
- No external conditioning is needed.
- Simplicity: 2 sublayers per block instead of 3.

### Encoder-decoder for sequence-to-sequence

If you want to translate text, generate summaries, or answer questions based on a context passage (where the context is different from the generated output), you need an encoder-decoder model:

1. The encoder reads the input (context, source sentence) with full bidirectional attention.
2. The decoder generates the output, attending to its own past (causal self-attention) AND to the encoder's output (cross-attention).

The cross-attention block in the decoder is what Karpathy calls the "third in-between piece" — it is what connects the decoder to the encoder.

### Encoder-only models

BERT and its variants use only the encoder:

- All tokens attend to all other tokens (bidirectional).
- Not used for generation (cannot be autoregressive).
- Used for classification, token tagging, question answering where you need full context.

---

## Technical Background

### Three Transformer types

| Type | Mask | Architecture | Training objective | Example models |
|---|---|---|---|---|
| Decoder-only | Causal | Self-attention + FFN | Next-token prediction | GPT-1/2/3, ChatGPT, nanoGPT |
| Encoder-only | None (full) | Self-attention + FFN | Masked LM, NSP | BERT, RoBERTa |
| Encoder-decoder | Encoder: full; Decoder: causal | Encoder: self-attn + FFN; Decoder: self-attn + cross-attn + FFN | Conditional LM (seq2seq) | T5, original Transformer, BART |

### The encoder output as conditioning

In the encoder-decoder architecture, the encoder processes the full source sequence and produces a sequence of context vectors. Each decoder block's cross-attention module attends to these vectors:

- Queries: from the decoder's current hidden state.
- Keys + Values: from the encoder's output (fixed for the entire decoding process).

This allows every step of decoding to "look at" any part of the encoded source sequence. The decoder's self-attention provides causal context from the target sequence so far.

### Why GPT is decoder-only

The GPT series (Generative Pre-trained Transformer) was designed for general-purpose language modelling:

- Pre-train on a massive corpus (next-token prediction).
- Fine-tune on specific tasks.

For generation tasks (writing, chatting), decoder-only is sufficient. For tasks requiring understanding of a separate context (translation, summarisation), encoder-decoder is more natural — but decoder-only models can be adapted for these tasks too (by prepending the context as tokens).

---

## Code Walkthrough

### The decoder-only block (what was built)

```python
class Block(nn.Module):
    """Decoder-only block: masked self-attention + feedforward."""

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_head, head_size)   # causal self-attention
        self.ffwd = FeedForward(n_embd)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))     # masked self-attention
        x = x + self.ffwd(self.ln2(x))   # feedforward
        return x
```

### What an encoder-decoder block would add

```python
class FullBlock(nn.Module):
    """Encoder-decoder block: the 'full' architecture from the paper."""

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        # 1. Causal self-attention (decoder's own context)
        self.self_attn  = MultiHeadAttention(n_head, head_size)
        # 2. Cross-attention to encoder output (not implemented in lecture)
        self.cross_attn = CrossAttentionHead(head_size)  # hypothetical
        # 3. Feedforward
        self.ffwd       = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ln3 = nn.LayerNorm(n_embd)

    def forward(self, x, encoder_output):
        x = x + self.self_attn(self.ln1(x))                      # 1. causal self-attn
        x = x + self.cross_attn(self.ln2(x), encoder_output)     # 2. cross-attn
        x = x + self.ffwd(self.ln3(x))                           # 3. FFN
        return x
```

---

## Implementation Details

- **The missing piece**: the lecture's decoder block is missing the cross-attention sublayer. This is explicitly noted by Karpathy as the difference from the paper diagram.
- **"Decoder-only" in practice**: modern language models (GPT-2, GPT-3, LLaMA, Mistral, Gemma) are all decoder-only. The encoder-decoder architecture is common in translation models (T5, BART) and audio models (Whisper).
- **The causal mask makes it a decoder**: without the `tril` masking, the block would be an encoder block. The presence of the causal mask is what makes the block suitable for autoregressive generation.
- **Cross-attention is optional conditioning**: in an encoder-decoder model, the cross-attention allows the decoder to condition its generation on an arbitrary external sequence. Without it, generation is unconditioned (or only conditioned on a prompt encoded as tokens in the decoder itself).

---

## Code Examples

```python
# Demonstrate the difference with a simple flag

class AdaptiveBlock(nn.Module):
    """Can be encoder or decoder depending on use_causal_mask."""

    def __init__(self, n_embd, n_head, use_causal_mask=True):
        super().__init__()
        head_size = n_embd // n_head
        self.use_causal_mask = use_causal_mask

        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k   = self.key(x)
        q   = self.query(x)
        wei = q @ k.transpose(-2, -1) * C**-0.5

        if self.use_causal_mask:
            # DECODER: mask future tokens
            wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        wei = F.softmax(wei, dim=-1)
        v   = self.value(x)
        return wei @ v

# Decoder block (language generation)
decoder_head = AdaptiveBlock(32, 4, use_causal_mask=True)

# Encoder block (BERT-style encoding)
encoder_head = AdaptiveBlock(32, 4, use_causal_mask=False)
```

---

## Mermaid Diagrams

### Three Transformer architectures

```mermaid
flowchart TD
    subgraph "Decoder-only (GPT)"
        D1["Token + Position Embedding"]
        D2["Masked Self-Attention"]
        D3["FeedForward"]
        D1 --> D2 --> D3
        note_d["× N blocks\nGenerates text autoregressively"]
    end

    subgraph "Encoder-only (BERT)"
        E1["Token + Position Embedding"]
        E2["Full Self-Attention (no mask)"]
        E3["FeedForward"]
        E1 --> E2 --> E3
        note_e["× N blocks\nBidirectional understanding"]
    end

    subgraph "Encoder-Decoder (T5, original Transformer)"
        ENC["Encoder:\nFull Self-Attention\n× N blocks"]
        DEC_SA["Decoder:\nMasked Self-Attention"]
        DEC_CA["Decoder:\nCross-Attention (to encoder)"]
        DEC_FF["Decoder:\nFeedForward"]
        ENC --> DEC_CA
        DEC_SA --> DEC_CA --> DEC_FF
        note_ed["Conditional generation\n(translation, summarisation)"]
    end
```

---

## Debugging Notes

- **Confusing the lecture's model with the paper's diagram**: the paper's diagram shows 3 sublayers per decoder block. The lecture implements 2 sublayers (no cross-attention). This is intentional — the lecture builds a decoder-only model.
- **Encoder-only model trying to generate**: if you remove the causal mask from the lecture's model (making it encoder-only), generation becomes problematic — the model has seen future tokens during training and generates incoherently at test time without that context.
- **Cross-attention without conditioning**: if you add a cross-attention block to the decoder but have no encoder, you need to provide the `encoder_output` argument. Without an encoder, there is nothing to cross-attend to.

---

## Practical Takeaways

1. The lecture builds a decoder-only Transformer — no encoder, no cross-attention.
2. The causal mask (triangular masking) is the defining feature of a decoder block. Remove it and it becomes an encoder block.
3. Decoder-only models are used for language generation (GPT, ChatGPT, nanoGPT). Encoder-only models are used for understanding (BERT). Encoder-decoder models are used for conditional generation (T5, machine translation).
4. The "third block" (cross-attention) in the original paper's decoder is what connects the decoder to the encoder. Without it, the decoder generates independently.
5. Modern LLMs (LLaMA, Mistral, Gemma, GPT-4) are all decoder-only architectures — the pattern established in this lecture.

---

## Further Work

- Implement a simple encoder-decoder model for a toy task (e.g., reversing a string). The encoder encodes the input string; the decoder generates the reversed string using cross-attention to the encoder.
- Read the T5 paper ("Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer"). How does T5 frame all NLP tasks as text-to-text? Why does this require an encoder-decoder?
- Compare BERT (encoder-only) and GPT-2 (decoder-only) on a sentiment classification task. What adaptations are needed for each?
- Is there a way to use a decoder-only model for machine translation without an encoder? (Yes: prepend the source sentence as context and use a separator token. This is the "prompt-based" approach.)
