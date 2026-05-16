# Chapter 01: Reading and Exploring the Data

---

## Purpose

This chapter covers the very first step of any language modelling project: loading the raw text, inspecting it, and characterising its vocabulary. The dataset is Tiny Shakespeare — a flat concatenation of all Shakespeare plays — read into a Python string; the set of unique characters is extracted to form the model's fixed vocabulary. Every subsequent architectural decision — vocabulary size, embedding table dimensions, output logit dimensions — flows from this exploration.

---

## Core Concepts

### Tiny Shakespeare

Tiny Shakespeare is a single flat text file (`input.txt`) containing the concatenation of all Shakespeare plays — approximately 1 MB and ~1 million characters. It is fetched once (e.g. `wget` or `curl`) and read with standard Python file I/O. The file is available at the [nanoGPT repository](https://github.com/karpathy/nanoGPT) and via the Hugging Face datasets hub (`karpathy/tiny_shakespeare`).

Key properties:
- **Size**: ~1,115,394 characters
- **Content**: dialogue, stage directions, character names — all in plain text
- **No special markup**: no HTML, no JSON, just raw characters separated by newlines

### Vocabulary extraction

A character-level language model requires a fixed, finite vocabulary: the set of symbols the model can read and generate. Karpathy constructs this by:

1. Calling `set()` on the text string — Python returns an unordered set of all distinct characters.
2. Calling `list()` to convert it to an indexable sequence.
3. Calling `sorted()` to impose a deterministic ordering.

This produces a list of 65 characters: a newline, punctuation, digits, uppercase and lowercase letters, and a space. The length of this list is `vocab_size = 65`.

### Why vocabulary size matters

`vocab_size` is not a tunable hyperparameter — it is determined by the data. It directly controls:
- The number of rows in the token embedding table (`vocab_size × n_embed`)
- The number of output neurons in the language modelling head (`n_embed → vocab_size`)
- The cross-entropy loss denominator: a random model should achieve loss $\ln(65) \approx 4.17$

---

## Technical Background

### Character sets and Unicode

Python strings are sequences of Unicode code points. `set(text)` will capture every distinct Unicode character in the file. For Tiny Shakespeare this is only 65 ASCII characters, but in general a dataset could contain thousands of distinct Unicode characters. This is one reason practitioners prefer BPE tokenisers (which compress the vocabulary to a fixed size regardless of the raw character set).

### Sorting for reproducibility

`sorted()` on a list of characters sorts by ASCII/Unicode code point value. This ordering is deterministic across Python versions and platforms — important because the mapping from character to integer must be consistent between training and inference.

### Vocabulary size and loss interpretation

For a uniform random model predicting one of `V` equally probable classes, the expected cross-entropy loss is:

$$\mathcal{L} = -\ln\!\left(\frac{1}{V}\right) = \ln(V)$$

For $V = 65$: $\ln(65) \approx 4.174$. This serves as a sanity check: the untrained bigram model produces loss ≈ 4.87, which is slightly higher than the theoretical floor, confirming the weight initialisation is close to but not exactly uniform.

---

## Code Walkthrough

### Loading the text

```python
# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

print("length of dataset in characters:", len(text))
# → 1115394

print(text[:1000])  # first 1000 characters of Shakespeare
```

`text` is a plain Python `str`. It is the entire dataset. No batching, no preprocessing yet.

### Vocabulary extraction

```python
chars = sorted(list(set(text)))
vocab_size = len(chars)

print("".join(chars))  # prints all 65 chars in ASCII order
print(vocab_size)      # → 65
```

`set(text)` iterates over the string character by character and deduplicates. `sorted(list(...))` imposes canonical ordering. The result is a list like:

```
['\n', ' ', '!', '$', '&', "'", ',', '-', '.', '3', ':', ';', '?',
 'A', 'B', ..., 'Z', 'a', 'b', ..., 'z']
```

---

## Implementation Details

- `text` is held in CPU memory as a Python `str` object. At ~1 MB, this is trivial.
- `vocab_size = 65` is used as a global constant throughout the script. It is accessed by the embedding table and the final linear layer.
- No file streaming is needed at this scale. The entire dataset is loaded once and kept in memory.
- The encoding `utf-8` is specified explicitly to avoid locale-dependent behaviour on Windows.
- `sorted()` is stable and deterministic for the ASCII subset used here.

---

## Code Examples

```python
# Full data exploration from the transcript
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Dataset size
print(f"Length: {len(text):,} characters")   # 1,115,394

# Preview
print(text[:500])

# Vocabulary
chars = sorted(list(set(text)))
vocab_size = len(chars)

print(f"Vocabulary size: {vocab_size}")       # 65
print(f"Characters: {''.join(chars)!r}")
# → '\n !"$&\',-.:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
```

---

## Mermaid Diagrams

### Data loading and vocabulary extraction flow

```mermaid
flowchart TD
    A["input.txt<br/>~1 MB on disk"] --> B["open().read()<br/>Python str, 1,115,394 chars"]
    B --> C["set(text)<br/>unordered set of chars"]
    C --> D["sorted(list(...))<br/>ordered list, 65 items"]
    D --> E["vocab_size = len(chars)<br/>vocab_size = 65"]
    E --> F["Used by: embedding table<br/>n_embed rows = 65"]
    E --> G["Used by: LM head<br/>output neurons = 65"]
    E --> H["Sanity check:<br/>ln(65) ≈ 4.17 expected loss"]
```

---

## Debugging Notes

- **Wrong `vocab_size`**: If you load a different text file, `vocab_size` will be different. All model dimensions that depend on it must be recalculated. Forgetting to update `vocab_size` causes a shape mismatch in the embedding table at runtime.
- **Encoding errors**: On Windows, opening a file without `encoding="utf-8"` can use the system default (cp1252), which may cause `UnicodeDecodeError` for some Shakespeare files. Always specify `encoding="utf-8"`.
- **Non-deterministic sort**: Do not use `set()` alone as your vocabulary — sets are unordered in Python, and the mapping from character to integer would differ across runs, making saved models incompatible with later encode/decode calls.
- **Off-by-one in preview**: `text[:1000]` prints the first 1000 characters (indices 0–999). This is inclusive of index 0. No off-by-one issues since Python slicing is end-exclusive.

---

## Practical Takeaways

1. Always inspect your data before modelling. Check size, print a sample, extract the vocabulary.
2. `vocab_size` is a property of the dataset, not a hyperparameter you choose.
3. The expected loss of a random model ($\ln(\text{vocab\_size})$) gives you the baseline: if your trained model does not significantly beat this, something is wrong.
4. Sorting the vocabulary list is a small but crucial step for reproducibility — it ensures the character-to-integer mapping is stable across runs and machines.
5. For character-level models, vocabulary extraction is trivial. For real-world models (BPE), tokeniser training is a separate, non-trivial step.

---

## Further Work

- Try different text files (e.g., Project Gutenberg books) — how does `vocab_size` change?
- What happens if the test text contains a character not in the training vocabulary? Design a fallback strategy (e.g., `<UNK>` token).
- Compare the character distribution (character frequency histogram) to the uniform baseline. Which characters are most common in Shakespeare?
- Compute $\ln(\text{vocab\_size})$ for BPE vocabulary sizes used by GPT-2 (50,257) and GPT-4o (100,277). How does this affect the expected random loss?
