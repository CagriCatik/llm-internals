# Chapter 02: Tokenization, Train/Val Split

---

## Purpose

This chapter builds the two foundational pieces needed before any neural network training can begin: a **tokeniser** (functions to convert between characters and integers) and a **train/val split** (separating data into the portion used for gradient updates and the portion used to measure generalisation). Every model in the lecture uses these functions directly.

---

## Core Concepts

### Tokenisation

"Tokenise" means: convert raw text (a string) into a sequence of integers according to some vocabulary. Karpathy builds the simplest possible tokeniser:

- **Encode**: map each character to its index in the sorted vocabulary list.
- **Decode**: map each index back to its character, then join into a string.

This is a **character-level tokeniser** with a vocabulary of 65 symbols. There are no special tokens (`<PAD>`, `<BOS>`, `<EOS>`), no byte-fallback, no subword merging.

### Alternative tokenisers

Karpathy briefly mentions two production-grade alternatives:

- **SentencePiece** (Google): subword tokeniser used by LLaMA, T5. Vocabulary typically 32,000–64,000.
- **tiktoken** (OpenAI): BPE tokeniser used by GPT-2/3/4. Vocabulary of 50,257 for GPT-2.

He demonstrates tiktoken encoding "hi there":

- Character-level: `[46, 47, 1, 58, 46, 43, 56, 43]` — 8 integers, values 0–64.
- tiktoken GPT-2: `[5303, 612]` — 3 integers, values 0–50,256. (Actually 3 tokens for "hi there".)

The trade-off: **larger vocabulary → shorter sequences, smaller vocabulary → longer sequences**. For the lecture, simplicity wins.

### Train/val split

The full dataset (1,115,394 characters / integers) is split:

- **Training set**: first 90% — used for gradient descent.
- **Validation set**: last 10% — never seen during weight updates, used only for loss estimation.

This split is done by simple integer slicing on the tokenised tensor. No shuffling, no stratification — the split is positional.

The validation set serves as a proxy for generalisation: if train loss keeps falling but val loss stagnates or rises, the model is memorising rather than learning.

---

## Technical Background

### Integer encoding as a lookup table

The encode function builds a dictionary `stoi` (string → int) once at startup and uses it for all subsequent encoding:

```python
stoi = {ch: i for i, ch in enumerate(chars)}
```

Dictionary lookup is O(1). For 65 characters, this is trivially fast. For BPE with 50,000 tokens, the lookup involves a trie or merge table and is more complex.

### torch.tensor and dtype

The tokenised dataset is stored as a `torch.tensor` with `dtype=torch.long` (64-bit signed integer). This is required because PyTorch embedding tables (`nn.Embedding`) index their rows using integer tensors and specifically expect `torch.long`.

Using `dtype=torch.int32` would cause a runtime error: `Expected object of scalar type Long but got scalar type Int`.

### 90/10 split

The 90% threshold is a convention. For a 1M character dataset:

- Train: 1,003,854 characters
- Val: 111,540 characters

Both are large enough for stable loss estimates. Karpathy uses a simple slice:

```python
n = int(0.9 * len(data))
train_data = data[:n]
val_data   = data[n:]
```

No random seed is needed here because the split is deterministic by position.

---

## Code Walkthrough

### Encoder and decoder

```python
# chars is the sorted list of 65 unique characters
stoi = {ch: i for i, ch in enumerate(chars)}   # char → int
itos = {i: ch for i, ch in enumerate(chars)}   # int → char

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])

# Test
print(encode("hi there"))          # [46, 47, 1, 58, 46, 43, 56, 43]
print(decode(encode("hi there")))  # "hi there"
```

`encode` is a list comprehension over characters; `decode` is a join over the reverse mapping. Both are O(n) in the length of the input.

### Tokenising the full dataset

```python
import torch

data = torch.tensor(encode(text), dtype=torch.long)
# data: shape [1115394], dtype=torch.long

print(data.shape, data.dtype)   # torch.Size([1115394]) torch.int64
print(data[:1000])              # first 1000 token integers
```

### Train/val split

```python
n = int(0.9 * len(data))

train_data = data[:n]    # shape [1003854]
val_data   = data[n:]    # shape [111540]
```

---

## Implementation Details

- **dtype=torch.long**: mandatory for `nn.Embedding` indexing. Using float or int32 will error.
- **Memory**: 1,115,394 × 8 bytes (int64) ≈ 8.9 MB — trivial for CPU memory.
- **No special tokens**: the vocabulary has no `<PAD>` or `<EOS>`. Generation is stopped by a fixed `max_new_tokens` count, not by a stop token.
- **Encode/decode symmetry**: `decode(encode(s)) == s` is guaranteed by construction — the mappings are exact inverses for any string composed of vocabulary characters.
- **Out-of-vocabulary characters**: if `encode` is called on a character not in `stoi`, it raises a `KeyError`. There is no OOV handling in this simple tokeniser.
- **Split position**: the split is deterministic and positional. There is no shuffling or cross-validation.

---

## Code Examples

```python
import torch

# ── Vocabulary ──────────────────────────────────────────────────
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)                      # 65

# ── Tokeniser ───────────────────────────────────────────────────
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])

# ── Encode full dataset ─────────────────────────────────────────
data = torch.tensor(encode(text), dtype=torch.long)
# data: [1115394]

# ── Train / Val split ───────────────────────────────────────────
n = int(0.9 * len(data))
train_data = data[:n]   # [1003854]
val_data   = data[n:]   # [111540]

# ── Sanity checks ───────────────────────────────────────────────
assert decode(encode("To be or not to be")) == "To be or not to be"
assert train_data.dtype == torch.long
print(f"Train: {len(train_data):,}  Val: {len(val_data):,}")
# Train: 1,003,854  Val: 111,540
```

---

## Mermaid Diagrams

### Tokeniser encode/decode flow

```mermaid
flowchart LR
    subgraph Encode
        A["raw string\n'hi there'"] --> B["iterate chars\n'h','i',' ','t','h','e','r','e'"]
        B --> C["stoi lookup\n{h:46, i:47, ' ':1, ...}"]
        C --> D["list[int]\n[46,47,1,58,46,43,56,43]"]
    end
    subgraph Decode
        E["list[int]\n[46,47,1,58,46,43,56,43]"] --> F["itos lookup\n{46:'h', 47:'i', ...}"]
        F --> G["join chars\n'hi there'"]
    end
    D -.->|round-trip| E
```

### Dataset split

```mermaid
flowchart LR
    A["data tensor\n[1115394]"] --> B["n = int(0.9 × 1115394)\n= 1003854"]
    B --> C["train_data\ndata[:1003854]\n[1003854]"]
    B --> D["val_data\ndata[1003854:]\n[111540]"]
    C --> E[Gradient updates]
    D --> F[Loss estimation only]
```

---

## Debugging Notes

- **KeyError in encode**: happens when input text contains a character outside the vocabulary (e.g., a Unicode em-dash '—' that did not appear in Tiny Shakespeare). Fix: either extend the vocabulary or replace unknown characters before encoding.
- **Wrong dtype for embedding**: `nn.Embedding(vocab_size, n_embed)` requires indices of type `torch.long`. If you pass `torch.int32` or `torch.float`, you get `RuntimeError: Expected object of scalar type Long`. Fix: always tokenise with `dtype=torch.long`.
- **Encode returns a Python list, not a tensor**: `encode(s)` returns `list[int]`. Wrap in `torch.tensor(..., dtype=torch.long)` before passing to the model.
- **Split proportion**: `int(0.9 * len(data))` truncates toward zero. For some dataset sizes, this loses one character to rounding. Not a problem in practice.
- **Forgetting to decode before printing**: if you print `data[:10]` you see integers, not characters. Use `decode(data[:10].tolist())` to see the actual text.

---

## Practical Takeaways

1. A tokeniser is just a pair of functions: `encode: str → list[int]` and `decode: list[int] → str`.
2. `dtype=torch.long` is mandatory for all token index tensors — embedding layers require it.
3. The 90/10 train/val split is done once by slicing the tokenised tensor. No shuffling is needed at this stage because the data loader will sample random positions.
4. Validation loss is your primary signal for overfitting. If it diverges from train loss, the model is memorising.
5. The vocabulary size (65 here) must match the embedding table size and the output linear layer size. Any mismatch causes a runtime shape error.

---

## Further Work

- Implement a `SpecialTokenEncoder` that adds `<BOS>` and `<EOS>` tokens to the vocabulary and prepends/appends them during encoding.
- Compare `encode("First Citizen:\nBefore we proceed...")` with tiktoken GPT-2 encoding of the same string. Measure the compression ratio (characters per token).
- Experiment with different split ratios (80/20, 95/5). How does the amount of validation data affect the reliability of loss estimates?
- Implement a `k`-fold cross-validation wrapper for the train/val split and measure variance in final validation loss across folds.
