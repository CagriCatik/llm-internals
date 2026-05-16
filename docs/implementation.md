---
icon: lucide/flask-conical
---

# From Scratch: GPT Pretraining and SFT

End-to-end implementation of a decoder-only character-level language model —
from raw text to a supervised fine-tuned instruction model — using only PyTorch
and four Python files.

---

## Overview

| File | Role |
| --- | --- |
| `gpt.py` | Pretraining: build and train the GPT architecture on Tiny Shakespeare |
| `generate.py` | Inference: interactive text completion from any saved checkpoint |
| `dataset.py` | SFT data: 20 labeled question/answer pairs in Shakespeare's vocabulary |
| `sft.py` | Fine-tuning: load pretrained weights, apply answer-only loss masking |

The pipeline mirrors what production LLM labs do, compressed to a scale that
runs in under 10 minutes on a consumer GPU:

```
Raw text (1 MB)
    ↓  gpt.py
Pretrained model — 10.79 M parameters
    ↓  sft.py
SFT model — instruction-following in Shakespeare's style
    ↓  generate.py
Interactive generation
```

---

## 1 — Pretraining (`gpt.py`)

### 1.1 Data

The dataset is **Tiny Shakespeare**: a 1 MB flat concatenation of all
Shakespeare plays (~1,115,394 characters). No labels, no annotation —
the supervision signal is the text itself.

**Character-level tokenisation** maps each distinct character to an integer.
Tiny Shakespeare contains exactly 65 distinct characters:

```python
chars      = sorted(list(set(text)))   # deterministic ordering
vocab_size = len(chars)                # 65
stoi       = {ch: i for i, ch in enumerate(chars)}
itos       = {i: ch for i, ch in enumerate(chars)}
```

The full dataset is encoded once into a `torch.long` tensor of shape
`[1_115_394]` and split 90 / 10 into train and validation.

**`get_batch`** samples random windows of length `block_size` from the chosen
split. Input `x` and target `y` are the same window shifted by one position —
every token predicts the next:

```python
x = data[i     : i + block_size]     # context
y = data[i + 1 : i + block_size + 1] # target (next token at every position)
```

### 1.2 Architecture

A decoder-only Transformer with the following components, assembled bottom-up:

#### Self-Attention Head

Each token produces three vectors via learned linear projections:

- **Query** $q_t$ — "what information am I looking for?"
- **Key** $k_s$ — "what information do I contain?"
- **Value** $v_s$ — "what will I send if attended to?"

Attention weights between position $t$ and $s$:

$$w_{ts} = \frac{q_t \cdot k_s}{\sqrt{d_k}}$$

Dividing by $\sqrt{d_k}$ (where $d_k$ is `head_size`) keeps the dot-product
variance stable regardless of head size, preventing softmax from saturating
to a one-hot distribution (see [Note 6: Scaled Attention](karpathy/19_note6_scaled_attention.md)).

A lower-triangular causal mask sets future positions to $-\infty$ before
softmax, enforcing that token $t$ can only attend to positions $\leq t$:

$$\hat{w}_{ts} = \begin{cases} w_{ts} & s \leq t \\ -\infty & s > t \end{cases}$$

$$\text{attn}(t) = \text{softmax}(\hat{w}_{t,\cdot}) \cdot V$$

#### Multi-Head Attention

`n_head = 6` independent heads run in parallel, each with
`head_size = n_embd // n_head = 64`. Their outputs are concatenated and
projected back to `n_embd`:

```python
out = torch.cat([h(x) for h in self.heads], dim=-1)   # (B, T, n_embd)
out = self.dropout(self.proj(out))
```

Multiple heads let the model attend to different aspects of the context
simultaneously — one head may track syntax, another semantic similarity.

#### Feedforward Block

After attention (tokens communicate), each token independently processes
its aggregated information through a position-wise MLP with a 4× expansion:

$$\text{FFN}(x) = \text{Dropout}(W_2 \cdot \text{ReLU}(W_1 x + b_1) + b_2)$$

where $W_1 \in \mathbb{R}^{4d \times d}$ and $W_2 \in \mathbb{R}^{d \times 4d}$.
The 4× expansion factor comes from the original Transformer paper
(Vaswani et al., 2017, §3.3).

#### Transformer Block

Each block applies attention then feedforward, both wrapped in residual
connections and preceded by LayerNorm (pre-norm formulation):

```python
x = x + self.sa(self.ln1(x))    # residual around attention
x = x + self.ffwd(self.ln2(x))  # residual around feedforward
```

Residual connections provide a direct gradient path from the output back
to the embedding layer, allowing very deep networks to train stably
(He et al., 2016 — ResNet). Pre-norm (LN before sub-layer rather than after)
is more stable at large scale and is used by all modern LLMs.

#### Full Model

```
token ids  →  Embedding [vocab_size, n_embd]
               +
positions  →  Embedding [block_size, n_embd]
               ↓
           Block × 6  (attention + FFN + residuals + LayerNorm)
               ↓
           LayerNorm (final)
               ↓
           Linear [n_embd, vocab_size]  →  logits
```

The **language model head** projects each token's residual-stream vector
to `vocab_size` logits. No softmax is applied here — `F.cross_entropy`
expects raw logits.

#### Hyperparameters (final scaled model)

| Parameter | Value | Meaning |
| --- | --- | --- |
| `n_embd` | 384 | Residual stream width |
| `n_head` | 6 | Attention heads (head_size = 64) |
| `n_layer` | 6 | Stacked transformer blocks |
| `block_size` | 256 | Maximum context length |
| `batch_size` | 64 | Sequences per forward pass |
| `dropout` | 0.2 | Fraction of activations zeroed during training |
| `learning_rate` | 3e-4 | AdamW step size |
| `max_iters` | 5000 | Gradient update steps |
| **Total params** | **10.79 M** | |

### 1.3 Loss Function

Cross-entropy over the full vocabulary at every position:

$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \ln p_{\theta}(y_i \mid x_{<i})$$

**Baseline**: a random model predicting uniformly over 65 characters achieves
$\mathcal{L} = \ln(65) \approx 4.17$.

### 1.4 Training Loop

```
for each step:
    sample random batch  (x, y)  from train_data
    forward pass  →  logits, loss
    backward pass  →  gradients
    AdamW step  →  update weights
    every 500 steps:
        evaluate on train + val  (no gradient)
        log loss, perplexity, gap, status
        save checkpoint
```

**`estimate_loss`** averages over 200 random batches with `model.eval()`
to disable dropout, giving a stable estimate rather than a single noisy sample.

### 1.5 Metrics

| Metric | Formula | Target |
| --- | --- | --- |
| Train loss | cross-entropy on train split | decreasing |
| Val loss | cross-entropy on val split | decreasing, close to train |
| Perplexity | $e^{\text{val loss}}$ | < 5 |
| Gap | val loss − train loss | < 0.2 |

**Interpreting the gap:**

- **Gap > 0.3** → overfitting: model memorises training sequences.
  `dropout = 0.2` is the primary defence in this model.
- **Both losses high** → underfitting: insufficient capacity or training time.
- **Gap < 0.2, val loss < 1.6** → well-trained.

Expected trajectory on an RTX 3080 (≈ 8 minutes):

| Step | Train loss | Val loss | Status |
| --- | --- | --- | --- |
| 0 | ~4.22 | ~4.19 | underfitting |
| 500 | ~2.10 | ~2.07 | learning |
| 2000 | ~1.60 | ~1.70 | learning |
| 5000 | ~1.32 | **~1.48** | good |

### 1.6 Generation

Autoregressive sampling at inference time:

```python
for _ in range(max_new_tokens):
    idx_cond  = idx[:, -block_size:]        # crop — position table is finite
    logits, _ = model(idx_cond)
    logits    = logits[:, -1, :] / temperature
    probs     = F.softmax(logits, dim=-1)
    idx_next  = torch.multinomial(probs, 1)  # sample — not argmax
    idx       = torch.cat([idx, idx_next], dim=1)
```

**Temperature** scales the logits before softmax:

- $T < 1$: sharper distribution, more repetitive / predictable
- $T = 1$: unchanged (default)
- $T > 1$: flatter distribution, more varied / chaotic

---

## 2 — Inference (`generate.py`)

`generate.py` loads any saved checkpoint and runs an interactive completion loop.
The model and vocabulary are reconstructed from the checkpoint alone — no
hyperparameters need to be set manually.

```powershell
python generate.py                                    # loads sft_checkpoint.pt
python generate.py --checkpoint gpt_checkpoint.pt     # base model
python generate.py --tokens 300 --temperature 0.8
```

The `\n` escape in prompts is expanded so the user can type `HAMLET:\n`
at the terminal to inject a real newline into the prompt.

---

## 3 — Supervised Fine-Tuning (`dataset.py` + `sft.py`)

### 3.1 What SFT Does

Pretraining produces a model that completes text fluently in its training
domain. SFT teaches it to respond to a specific instruction template by
showing it labeled (input, output) pairs and training only on the output tokens.

This is the same process OpenAI applied to GPT-3 to produce InstructGPT
(Ouyang et al., 2022), and subsequently ChatGPT.

### 3.2 Dataset

`dataset.py` contains 20 hand-written question/answer pairs covering
Shakespeare characters, themes, and quotes. All text uses only characters
present in the Tiny Shakespeare vocabulary so the pretrained tokeniser
handles every character without modification.

**Template** (uses only in-vocabulary characters):

```
QUESTION: Who is Hamlet?
ANSWER: Hamlet is Prince of Denmark, a noble soul tormented by grief...
```

Examples are concatenated with double newlines into a single training corpus.

### 3.3 Answer-Only Loss Masking

The key technical difference from pretraining: **the loss is computed only
on answer tokens**, not on question tokens.

```
Full sequence:  QUESTION: Who is Hamlet? \n ANSWER: Hamlet is Prince...
Loss mask:      0  0  0  0  0  0  0  0  0  0  0  0  1  1  1  1  1  1
                ←────── no gradient ──────────────→  ←─ learn this ─→
```

Implementation: per-token cross-entropy, zeroed out for question positions,
then averaged only over answer positions:

```python
per_token = F.cross_entropy(logits_2d, targets_1d, reduction="none")
loss = (per_token * mask_1d).sum() / mask_1d.sum().clamp(min=1)
```

Without masking the model wastes capacity trying to predict question text —
a pattern it will never be asked to generate at inference time.

### 3.4 SFT Hyperparameters

| Parameter | Pretrain | SFT | Reason |
| --- | --- | --- | --- |
| Learning rate | 3e-4 | **1e-4** | Avoid catastrophic forgetting |
| Steps | 5000 | **300** | Tiny dataset — overfit risk |
| Batch size | 64 | **4** | Only 20 examples |
| Dropout | 0.2 | **0.1** | Dataset too small for heavy regularisation |
| Loss scope | all tokens | **answer only** | Core SFT mechanic |

### 3.5 Results and Limitations

The fine-tuned model responds to the `QUESTION: / ANSWER:` template and
generates Shakespeare-style prose. However, it **mixes knowledge across
examples** — an answer about Hamlet may contain references to Macbeth or
Oberon. This is expected given the constraints:

| Constraint | This model | InstructGPT (GPT-3) |
| --- | --- | --- |
| Pretrain parameters | 10.79 M | 175 B |
| Pretrain tokens | ~1 M | ~300 B |
| SFT examples | 20 | ~13,000 |
| SFT steps | 300 | — |

The knowledge mixing demonstrates two well-known phenomena:

**Insufficient binding capacity** — the model cannot store 20 distinct
(question → specific answer) associations because each association requires
dedicated parameter capacity. At 10M parameters with 20 examples of ~200
tokens each, the model sees fewer than 4,000 unique (q, a) tokens — not
enough signal to cleanly partition the answer space.

**Catastrophic interference** — when fine-tuning updates weights to improve
one example, adjacent examples' stored patterns are partially overwritten.
The standard mitigations are freezing early layers (which hold general
language patterns) and only training the final blocks (which hold
task-specific behaviour).

### 3.6 What Would Make It Work Better

1. **More examples** — 500+ pairs minimum; 5,000+ for reliable instruction following.
2. **Larger pretrain** — 117M parameters (GPT-2 small) is the practical minimum for clean SFT.
3. **Layer freezing** — freeze blocks 0–3, train only blocks 4–5 and the LM head.
4. **Diverse pretrain data** — the model can only answer about what it has read. A Shakespeare-only corpus caps the domain at Shakespeare.

---

## 4 — Checkpoint Format

Both `gpt.py` and `sft.py` save self-contained checkpoints:

```python
torch.save({
    "model_state_dict": model.state_dict(),
    "config": {
        "vocab_size": 65, "n_embd": 384, "n_head": 6,
        "n_layer": 6,     "block_size": 256, "dropout": 0.2,
    },
    "stoi": stoi,   # char → int
    "itos": itos,   # int → char
}, "gpt_checkpoint.pt")
```

Loading reconstructs the full model and vocabulary with no external config:

```python
ckpt  = torch.load("sft_checkpoint.pt", map_location=device)
# patch hyperparams, instantiate GPT(), load_state_dict, model.eval()
```

---

## 5 — Key Concepts Summary

| Concept | Where it appears | Why it matters |
| --- | --- | --- |
| Self-supervised learning | Pretraining | No labels needed — text predicts itself |
| Scaled dot-product attention | `Head.forward` | $1/\sqrt{d_k}$ prevents softmax saturation |
| Causal mask | `Head.__init__` | Decoder-only: no future token leakage |
| Residual connections | `Block.forward` | Gradient highway through deep networks |
| Pre-norm LayerNorm | `Block.forward` | Training stability at depth |
| Dropout | `Head`, `MultiHeadAttention`, `FeedForward` | Regularisation against overfitting |
| Temperature sampling | `generate()` | Controls output diversity |
| Answer-only loss masking | `sft.py GPT.forward` | Core SFT mechanic |
| Catastrophic forgetting | SFT observations | Why SFT LR must be lower than pretrain LR |

---

## 6 — File Reference

```shell
llm-internals/
├── gpt.py              # Pretrain: architecture + training loop + checkpoint save
├── generate.py         # Inference: checkpoint load + interactive completion loop
├── dataset.py          # SFT data: 20 Q&A pairs + template formatter
├── sft.py              # SFT: load pretrain → fine-tune with loss masking → save
├── requirements.txt
├── input.txt           # Tiny Shakespeare (fetched separately)
├── gpt_checkpoint.pt   # saved after gpt.py finishes
├── sft_checkpoint.pt   # saved after sft.py finishes
├── training.log        # tab-separated: step, train, val, ppl, gap, status
└── sft.log             # tab-separated: step, loss, ppl, status
```
