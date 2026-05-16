# Chapter 29: Conclusions

---

## Purpose

The final chapter summarises everything built, contextualises it within the broader GPT/ChatGPT ecosystem, and points towards further work. Karpathy reflects on what was accomplished, what was left out, and provides exercises for viewers to deepen their understanding.

---

## Core Concepts

### What was built

A complete, working **decoder-only Transformer** — a GPT — trained from scratch on Tiny Shakespeare. The model:

- Uses character-level tokenisation (vocab size 65).
- Has ~10.8M parameters.
- Achieves validation loss ~1.48 after ~15 minutes of GPU training.
- Generates coherent Shakespeare-like text character by character.

The entire training code is approximately 200 lines of Python. The architecture is architecturally identical to GPT-2/GPT-3, just smaller.

### What architecture was implemented

The final model contains:

1. **Token embedding table**: `[vocab_size, n_embed]`
2. **Positional embedding table**: `[block_size, n_embed]`
3. **N Transformer blocks**, each containing:
   - Pre-LayerNorm
   - Multi-head causal self-attention (with Q/K/V projections, scaling, masking, softmax, dropout)
   - Residual connection
   - Pre-LayerNorm
   - Feedforward network (expand 4×, ReLU, contract, dropout)
   - Residual connection
4. **Final LayerNorm**
5. **Language modelling head**: `Linear(n_embed, vocab_size)`

This matches the GPT-2 decoder architecture.

### What was NOT covered

Karpathy explicitly lists what was omitted:

1. **Fine-tuning stages**: SFT and RLHF (the stages that make ChatGPT an assistant).
2. **Reward model training**: the separate network that scores response quality.
3. **Advanced tokenisation**: the lecture uses character-level tokens; real GPTs use BPE.
4. **Distributed training**: multi-GPU training (DDP, tensor/pipeline parallelism).
5. **Mixed precision**: bfloat16/float16 training.
6. **Advanced optimisation**: cosine LR schedule, gradient clipping, weight decay per-parameter.

All of the above are present in nanoGPT's `train.py`.

### The connection to ChatGPT

The lecture started with ChatGPT and ends by closing the loop: the model built here is architecturally equivalent to the GPT-3 that underlies ChatGPT. The differences are:

- Scale: 10M vs 175B parameters; 300K vs 300B tokens.
- Post-training: the lecture model has no SFT/RLHF.
- Tokenisation: characters vs BPE subwords.

Everything else — the attention mechanism, residual connections, layer norms, positional embeddings, feedforward networks — is identical.

### Suggested exercises

Karpathy provides four exercises in the video description:

**EX1**: Combine `Head` and `MultiHeadAttention` into one class that processes all heads as a batch dimension. (The nanoGPT approach from Chapter 27.)

**EX2**: Train on a different dataset. Possibilities include arbitrary text, or a mathematics task (adding two numbers, predicting digits of the sum in reverse order).

**EX3**: Pretrain on a large dataset, then fine-tune on Tiny Shakespeare with a lower learning rate. Does pretraining help?

**EX4**: Read Transformer papers and implement one additional feature (e.g., rotary position embeddings, SwiGLU, grouped-query attention). Does it improve performance?

---

## Technical Background

### Summary of components and their purpose

| Component | Purpose | Chapter introduced |
|---|---|---|
| Character tokeniser | Convert text ↔ integers | 02 |
| `get_batch` | Sample random training batches | 03 |
| `estimate_loss` | Evaluate train/val loss stably | 06 |
| Token embedding | Map token index → dense vector | 04, 11 |
| Position embedding | Inject positional information | 12 |
| Self-attention `Head` | Data-dependent context aggregation | 13 |
| Multi-head attention | Parallel independent communication | 21 |
| Feedforward network | Per-token non-linear computation | 22 |
| Residual connections | Enable deep network training | 23 |
| LayerNorm | Stabilise feature distributions | 24 |
| Dropout | Regularisation for large models | 25 |
| Decoder-only structure | Autoregressive generation | 17, 26 |

### From bigram to GPT: the progression

```
Bigram (2.5 loss)
  + Positional embedding
  + Single attention head (2.4 loss)
  + Multi-head attention (2.28 loss)
  + Feedforward (2.24 loss)
  + Residual connections (2.08 loss)
  + LayerNorm (2.06 loss)
  + Scale up + Dropout (1.48 loss)
```

Each step was motivated and tested. The final model is 50× more parameter-efficient than GPT-3 but architecturally equivalent.

---

## Code Walkthrough

### Complete final model in pseudocode

```python
# ── Final model summary ──────────────────────────────────────────
class GPTLanguageModel(nn.Module):
    layers:
        token_embedding_table:    Embedding(vocab_size, n_embed)
        position_embedding_table: Embedding(block_size, n_embed)
        blocks:                   Sequential(Block × n_layer)
        ln_f:                     LayerNorm(n_embed)
        lm_head:                  Linear(n_embed, vocab_size)

class Block(nn.Module):
    layers:
        ln1:  LayerNorm(n_embed)
        sa:   MultiHeadAttention(n_head, head_size)
        ln2:  LayerNorm(n_embed)
        ffwd: FeedForward(n_embed)
    forward(x):
        x = x + sa(ln1(x))     # residual around attention
        x = x + ffwd(ln2(x))   # residual around FFN
        return x

class MultiHeadAttention(nn.Module):
    layers:
        heads:   ModuleList(Head × n_head)
        proj:    Linear(n_embed, n_embed)
        dropout: Dropout(dropout)
    forward(x):
        out = cat([h(x) for h in heads], dim=-1)
        return dropout(proj(out))

class Head(nn.Module):
    layers:
        key, query, value: Linear(n_embed, head_size, bias=False)
        tril: Buffer(block_size × block_size)
        dropout: Dropout(dropout)
    forward(x):
        k, q, v = key(x), query(x), value(x)
        wei = q @ k.T * head_size**-0.5
        wei = masked_fill(tril, -inf)
        wei = softmax(wei)
        wei = dropout(wei)
        return wei @ v

class FeedForward(nn.Module):
    net: Sequential(Linear(n_embed, 4n_embed), ReLU, Linear(4n_embed, n_embed), Dropout)
```

### Training loop (final)

```python
optimizer = AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train={losses['train']:.4f} val={losses['val']:.4f}")

    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
```

### Generation

```python
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(context, max_new_tokens=10000)[0].tolist()))
```

---

## Implementation Details

- **`model.eval()` for generation**: call before `generate` to disable dropout.
- **`@torch.no_grad()` for generation**: saves memory by not tracking gradients.
- **Context crop**: `idx[:, -block_size:]` in `generate` prevents exceeding position embedding range.
- **Seed for reproducibility**: `torch.manual_seed(1337)` at the top ensures reproducible training.
- **Script is ~200 lines**: all the model code, data loading, training loop, and generation fit in ~200 lines of Python. This is the nanoGPT ethos: simple, readable, complete.

---

## Code Examples

```python
# ── Final script skeleton ────────────────────────────────────────
import torch
import torch.nn as nn
from torch.nn import functional as F

# ── Hyperparameters ─────────────────────────────────────────────
batch_size = 64; block_size = 256; max_iters = 5000
eval_interval = 500; learning_rate = 3e-4
n_embed = 384; n_head = 6; n_layer = 6; dropout = 0.2
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(1337)

# ── Data ────────────────────────────────────────────────────────
# (tokenise, split, get_batch, estimate_loss as developed in chapters 01-06)

# ── Model ────────────────────────────────────────────────────────
# (Head, MultiHeadAttention, FeedForward, Block, GPTLanguageModel
#  as developed in chapters 13-25)

model = GPTLanguageModel().to(device)
print(f"{sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")

# ── Training ─────────────────────────────────────────────────────
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
for iter in range(max_iters):
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train {losses['train']:.4f}, val {losses['val']:.4f}")
    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# ── Generate ─────────────────────────────────────────────────────
model.eval()
with torch.no_grad():
    ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(decode(model.generate(ctx, max_new_tokens=2000)[0].tolist()))
```

---

## Mermaid Diagrams

### Complete GPT architecture (final)

```mermaid
flowchart TD
    IDX["idx: [B, T]"] --> TEMB["token_embedding\n[vocab, n_embed]"]
    IDX --> PEMB["position_embedding\n[block_size, n_embed]"]
    TEMB & PEMB --> SUM["+ → x: [B, T, n_embed]"]

    SUM --> BLK1["Block 1\nLN → MHA (residual)\nLN → FFN (residual)"]
    BLK1 --> BLKS["Block 2 ... Block N"]
    BLKS --> LNF["LayerNorm_f"]
    LNF --> LMH["lm_head: Linear(n_embed, vocab)"]
    LMH --> LOGITS["logits: [B, T, vocab]"]
    LOGITS --> LOSS["cross_entropy loss"]

    style SUM fill:#4a90d9,color:#fff
    style BLK1 fill:#27ae60,color:#fff
    style LOGITS fill:#e8a838,color:#fff
```

### Journey from bigram to GPT

```mermaid
xychart-beta
    title "Validation Loss Progression"
    x-axis ["Bigram", "+Attn 1H", "+MHA", "+FFN", "+Residual", "+LayerNorm", "+Scale+DO"]
    y-axis "Val Loss" 1.0 --> 3.0
    line [2.5, 2.4, 2.28, 2.24, 2.08, 2.06, 1.48]
```

---

## Debugging Notes

This chapter is conceptual. The most important takeaways for debugging the complete system:

- **Verify the full stack by checking loss at each addition**: if adding a new component doesn't improve (or worsens) validation loss, isolate the issue before proceeding.
- **Check `model.eval()` / `model.train()` transitions**: the most common source of silent bugs in deployed models.
- **Parameter count sanity check**: after adding components, always print `sum(p.numel() for p in model.parameters())`. Unexpected parameter counts reveal architectural mistakes.
- **GPU memory tracking**: use `torch.cuda.memory_allocated()` and `torch.cuda.memory_reserved()` to track memory. If OOM occurs, reduce `batch_size` first.

---

## Practical Takeaways

1. The entire GPT architecture is implemented in ~200 lines of PyTorch. Complexity comes from understanding the principles, not from the amount of code.
2. Every component added in this lecture was motivated by a specific problem and tested with a measurable loss improvement.
3. The lecture model is architecturally identical to GPT-2/GPT-3. The only differences are scale and post-training (RLHF).
4. ChatGPT = pretrained GPT + SFT + RLHF. The pretraining step is what this lecture implements.
5. The four exercises (batched heads, custom dataset, pretraining→finetuning, reading papers) represent the natural next steps after completing the lecture.

---

## Further Work (Karpathy's Suggested Exercises)

**EX1**: Combine `Head` and `MultiHeadAttention` into one batched class (nanoGPT style). Treat heads as a batch dimension.

**EX2**: Train on your own dataset. Try: Wikipedia, code (GitHub), a book, or a mathematical addition task (`a + b = c`, predicting `c` in reverse digit order, with cross-entropy masked at input positions).

**EX3**: Pretrain on a large dataset where train/val loss gap is negligible. Then fine-tune on Tiny Shakespeare at lower learning rate. Does the pretrained initialisation help final Shakespeare quality?

**EX4**: Read one of the following and implement one change:

- "ALiBi: Train Short, Test Long" — replace positional embeddings with attention biases.
- "LLaMA: Open and Efficient Foundation Language Models" — RMSNorm, SwiGLU, RoPE.
- "Mixture of Experts" (MoE) — sparse feedforward networks.
- "Flash Attention" — memory-efficient attention via IO-aware tiling.

Measure whether your change improves validation loss on Tiny Shakespeare.
