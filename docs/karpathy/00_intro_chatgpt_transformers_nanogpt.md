# Chapter 00: Intro — ChatGPT, Transformers, nanoGPT, Shakespeare

---

## Purpose

This chapter sets the scene for the entire video. Karpathy establishes what ChatGPT is at a high level, what neural architecture powers it (the Transformer), and what the lecture will build: a character-level GPT trained on Tiny Shakespeare, implemented from scratch in PyTorch. It motivates every design decision that follows and gives the viewer a preview of the finished product.

---

## Core Concepts

### ChatGPT as a probabilistic language model

Karpathy opens by demonstrating ChatGPT live. He prompts it to write a haiku about AI prosperity, runs it twice, and gets two slightly different outputs. This demonstrates the core property: ChatGPT is a **probabilistic** system. For any prompt it can produce multiple distinct answers, because at each token position it samples from a probability distribution rather than picking the single most likely token.

The underlying task is **sequence completion**: given a prefix of text, predict what comes next. The model has learned statistical regularities of language during training, and generation is the act of extending a sequence one token at a time.

### The Transformer paper

The neural network responsible for ChatGPT comes from "Attention Is All You Need" (Vaswani et al., 2017). Karpathy notes that when the paper was written, the authors did not anticipate the impact the architecture would have. It was positioned as a machine translation paper. Within five years, the architecture had propagated into essentially every area of AI.

**GPT** stands for **Generatively Pre-trained Transformer**. The Transformer is the neural network that does the heavy lifting; the "generatively pre-trained" part describes the training recipe (next-token prediction on large text corpora).

### Tokens vs. characters

ChatGPT operates at the **subword token** level using Byte-Pair Encoding (BPE). A vocabulary of roughly 50,257 tokens covers common English words and word fragments. The lecture simplifies this to a **character-level** model with a vocabulary of 65 characters (the distinct characters in Tiny Shakespeare). This reduces the vocabulary size to something pedagogically tractable while keeping the architecture identical.

The trade-off: smaller vocabulary → longer token sequences. The same text that GPT-2 represents as ~300,000 tokens takes ~1 million characters at the character level.

### nanoGPT

Karpathy mentions his own open-source repository **nanoGPT** (github.com/karpathy/nanoGPT). It is:

- Two files of roughly 300 lines each
- `model.py`: the GPT model and Transformer
- `train.py`: the training loop

He trained it on OpenWebText and reproduced the published perplexity of GPT-2 (124M parameter variant). The video will build essentially the same codebase from scratch, commit by commit, explaining every line.

### Tiny Shakespeare

The training dataset is Tiny Shakespeare: a single concatenated file of all Shakespeare plays, roughly 1 MB / ~1 million characters. It is small enough to train on a laptop CPU (at small scale) and generates legible, Shakespeare-flavored output quickly. Karpathy gives a preview: the finished model generates text like "Verily my lord the sites have left the again…" — not real Shakespeare, but structurally similar.

---

## Technical Background

### Language modelling as next-token prediction

Formally, a language model defines a probability distribution over sequences. For a sequence of tokens $(t_1, t_2, \ldots, t_T)$ it factorises the joint probability autoregressively:

$$P(t_1, t_2, \ldots, t_T) = \prod_{i=1}^{T} P(t_i \mid t_1, \ldots, t_{i-1})$$

Training minimises the negative log-likelihood of the training data under this factorisation, which is equivalent to the cross-entropy loss over next-token predictions.

### Autoregressive generation

At inference time, generation is a loop:

1. Feed the current context into the model.
2. Get a probability distribution over the vocabulary for the next token.
3. Sample from that distribution (or take the argmax for greedy decoding).
4. Append the sampled token to the context.
5. Repeat.

This is how ChatGPT produces text "left to right" — each word is a new sample from the model conditioned on everything that came before it.

### The Transformer at a glance

The Transformer replaces recurrence (RNNs, LSTMs) with **self-attention**: a mechanism that lets every token attend to every other token in the context window in a single parallelisable operation. This enables training on much longer sequences than RNNs could handle and achieves much better GPU utilisation.

---

## Code Walkthrough

No code is written in this chapter. The chapter is purely conceptual framing.

Karpathy does demonstrate:

- Navigating to the nanoGPT GitHub repository
- The two-file structure (`model.py`, `train.py`)
- The training curve showing GPT-2 validation loss reproduction

---

## Implementation Details

Not applicable for this chapter. The architecture decisions explained here are:

- **Vocabulary size**: 65 (characters in Tiny Shakespeare)
- **Dataset size**: ~1 million characters
- **Framework**: PyTorch
- **Training target**: character-level next-token prediction
- **Final model**: decoder-only Transformer (no encoder, no cross-attention)

---

## Code Examples

No code in this chapter. The overall pipeline being built is:

```python
# Conceptual pipeline — not yet written in this chapter
text = open("input.txt").read()           # ~1M chars of Shakespeare
tokens = encode(text)                     # list[int], len ~1M
data = torch.tensor(tokens, dtype=torch.long)

# Sample mini-batch
xb, yb = get_batch("train")               # xb: [B, T], yb: [B, T]

# Forward pass
logits, loss = model(xb, yb)             # logits: [B, T, vocab_size]

# Generate
idx = model.generate(idx, max_new_tokens=500)  # idx: [B, T+500]
```

---

## Mermaid Diagrams

### Overall GPT training pipeline

```mermaid
flowchart TD
    A[Raw text file\ninput.txt ~1MB] --> B[Character tokenizer\nvocab_size = 65]
    B --> C[Integer sequence\ntorch.tensor shape: 1M]
    C --> D[Train / Val split\n90% / 10%]
    D --> E[Data loader\nget_batch: xb,yb shape B×T]
    E --> F[Transformer\nDecoder-only GPT]
    F --> G[logits: B×T×V\nloss: scalar]
    G --> H[AdamW optimizer\nbackward + step]
    H --> E

    F --> I[generate\nautoregressive loop]
    I --> J[Decoded Shakespeare text]

    style F fill:#4a90d9,color:#fff
    style G fill:#e8a838,color:#fff
```

### Transformer vs. RNN high-level comparison

```mermaid
flowchart LR
    subgraph RNN
        R1[token t1] --> RH1[hidden]
        RH1 --> R2[token t2]
        R2 --> RH2[hidden]
        RH2 --> R3[token t3]
    end
    subgraph Transformer
        T1[token t1]
        T2[token t2]
        T3[token t3]
        T1 & T2 & T3 --> SA[Self-Attention\nall pairs simultaneously]
        SA --> O1 & O2 & O3
    end
```

---

## Debugging Notes

Since no code is written here, there are no code bugs. Conceptual misunderstandings to avoid:

- **Confusing "token" with "character"**: In this lecture, a token IS a character. In ChatGPT, a token is a BPE subword unit (average ~4 characters long).
- **Confusing "generate" with "train"**: During training the model sees ground-truth targets. During generation it uses its own previous outputs as context — no ground truth.
- **Assuming the model "knows" it is generating Shakespeare**: The model has no symbolic knowledge. It has learned statistical patterns from the training data. Outputs that look like Shakespeare emerge from those statistics.
- **Expecting deterministic outputs**: The generation uses `torch.multinomial` (sampling), not argmax. Two runs of the same prompt will produce different text.

---

## Practical Takeaways

1. A language model is fundamentally a next-token predictor trained with cross-entropy loss.
2. ChatGPT is a Transformer — the same architecture this lecture builds from scratch.
3. Character-level tokenisation is pedagogically simpler than BPE but architecturally identical.
4. nanoGPT (the target of this lecture) is ~200-300 lines of PyTorch. Complexity comes from understanding, not from line count.
5. The Transformer replaced RNNs because self-attention is parallelisable — every token attends to every other token simultaneously, enabling efficient GPU computation.

---

## Further Work

- Read "Attention Is All You Need" (Vaswani et al., 2017) — Abstract, Introduction, and Section 3 before the next chapter.
- Install `tiktoken` and compare BPE encoding vs. character encoding on the same Shakespeare passage: how many tokens does each produce?
- Clone the nanoGPT repo and browse `model.py` — do not worry about understanding it yet, just note what classes exist.
- Count the unique characters in `input.txt` manually: `len(set(open("input.txt").read()))`. Verify it is 65.
