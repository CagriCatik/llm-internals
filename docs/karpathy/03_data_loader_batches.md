# Chapter 03: Data Loader — Batches of Chunks of Data

---

## Purpose

This chapter introduces the data loading mechanism that feeds the Transformer during training. Karpathy explains why you cannot feed the entire dataset into the model at once, defines the two key hyperparameters `block_size` (context length) and `batch_size` (parallelism), and shows how a single chunk of text contains multiple independent training examples. The `get_batch` function written here is used unchanged for the rest of the lecture.

---

## Core Concepts

### Why chunks, not the full sequence

Training a Transformer on the entire 1-million-character sequence at once is computationally impossible — the self-attention mechanism scales quadratically in sequence length (O(T²) memory). Instead, training uses random **chunks** of length `block_size`, also called the **context window** or **context length**.

`block_size = 8` initially (later scaled to 256 for the final model). Each chunk of `block_size` characters is one training window.

### Multiple examples per chunk

A chunk of `block_size + 1` characters (e.g., 9 characters) contains **`block_size` independent training examples**, one for each prefix length. If the chunk is `[18, 47, 56, 57, 58, 1, 15, 47, 58]`:

| Context (input x) | Target (y) |
|---|---|
| `[18]` | `47` |
| `[18, 47]` | `56` |
| `[18, 47, 56]` | `57` |
| … | … |
| `[18, 47, 56, 57, 58, 1, 15, 47]` | `58` |

This is not just an efficiency trick. Karpathy explicitly states: training on all context lengths from 1 to `block_size` makes the Transformer robust to short contexts at inference time. During generation, the first token is predicted from a context of length 1 (just the `<newline>` start token), and the model must handle that gracefully.

### Batch dimension

GPUs are optimised for parallel computation. Instead of processing one chunk at a time, we stack `batch_size` independently sampled chunks into a single tensor. These chunks are processed **completely independently** — they never see each other's tokens. The batch dimension is purely for computational efficiency.

`batch_size = 4` initially (later 32, then 64 in the final script).

### get_batch function

The `get_batch(split)` function:

1. Selects the data array (`train_data` or `val_data`) based on the `split` argument.
2. Generates `batch_size` random start indices.
3. Slices out a chunk of length `block_size` at each start index (the inputs `x`).
4. Slices out the next `block_size` characters offset by 1 (the targets `y`).
5. Stacks all chunks into tensors of shape `[B, T]`.
6. Moves them to the compute device (CPU or CUDA).

---

## Technical Background

### Random sampling without replacement (approximately)

`torch.randint(0, len(data) - block_size, (batch_size,))` draws `batch_size` start positions uniformly at random. These positions can theoretically overlap (sampling with replacement), but for large datasets this is negligible. The offset `len(data) - block_size` ensures the slice `data[i : i+block_size+1]` never goes out of bounds.

### Tensor stacking

`torch.stack([t1, t2, t3, t4], dim=0)` creates a new leading dimension. Each `ti` has shape `[T]`; the result has shape `[4, T]` = `[B, T]`.

### Device placement

The device string is typically `"cuda"` or `"cpu"`, determined at script startup:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

Tensors must be on the same device as model parameters. Moving to device inside `get_batch` (rather than inside the model) is the standard pattern.

### Information content of a batch

A single batch with `B=4`, `T=8` contains `4 × 8 = 32` training examples. Each example has a different context length and a different position in the dataset. The cross-entropy loss is averaged over all 32 examples in the batch.

---

## Code Walkthrough

### Setting up hyperparameters

```python
torch.manual_seed(1337)   # reproducibility for demo

batch_size = 4    # B: independent sequences per forward pass
block_size = 8    # T: maximum context length
```

### The get_batch function

```python
def get_batch(split):
    # Select data split
    data = train_data if split == "train" else val_data

    # Sample random starting positions
    # ix: [B] — B random integers in [0, len(data)-block_size)
    ix = torch.randint(len(data) - block_size, (batch_size,))

    # Stack chunks into tensors
    # x: [B, T] — input sequences
    x = torch.stack([data[i:i+block_size] for i in ix])

    # y: [B, T] — targets (shifted by 1)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])

    # Move to compute device
    x, y = x.to(device), y.to(device)
    return x, y
```

### Using get_batch

```python
xb, yb = get_batch("train")

print(xb.shape)   # torch.Size([4, 8])
print(yb.shape)   # torch.Size([4, 8])
print(xb.dtype)   # torch.int64 (long)
```

### Manual unpacking of examples

Karpathy shows all 32 examples in a 4×8 batch explicitly:

```python
for b in range(batch_size):       # batch dimension
    for t in range(block_size):   # time dimension
        context = xb[b, :t+1]    # xb[b, 0:t+1] — shape [t+1]
        target  = yb[b, t]       # scalar
        print(f"input: {context.tolist()} → target: {target.item()}")
```

This confirms that the 4×8 tensor contains 32 independent (context, target) pairs.

---

## Implementation Details

- **xb shape**: `[B, T]` = `[batch_size, block_size]`, dtype `torch.long`
- **yb shape**: `[B, T]` = `[batch_size, block_size]`, dtype `torch.long`
- **Offset**: `y = data[i+1 : i+block_size+1]` — yb is xb shifted forward by one position. For every position `t`, `y[b, t]` is the character that follows `x[b, t]` in the original text.
- **Independence**: chunks in different batch slots never share information inside a forward pass. The batch dimension is a parallelism axis, not a communication axis.
- **Seed**: `torch.manual_seed(1337)` is set before calling `get_batch` for the first time to make the demo reproducible. In the training loop, the seed is not reset — batches are sampled randomly.
- **Memory**: a batch of shape `[4, 8]` in `torch.long` occupies 4×8×8 bytes = 256 bytes. Even at `B=64, T=256`, it is 64×256×8 = 131,072 bytes ≈ 128 KB — negligible.
- **Boundary handling**: `torch.randint(0, len(data) - block_size, ...)` ensures `i + block_size + 1 <= len(data)`, so no out-of-bounds access.

---

## Code Examples

```python
import torch

torch.manual_seed(1337)

batch_size = 4
block_size = 8
device = "cuda" if torch.cuda.is_available() else "cpu"

# train_data and val_data assumed from previous chapter
def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i+block_size]   for i in ix])  # [B, T]
    y = torch.stack([data[i+1 : i+block_size+1] for i in ix])  # [B, T]
    x, y = x.to(device), y.to(device)
    return x, y

xb, yb = get_batch("train")

# Enumerate all 32 examples
for b in range(batch_size):
    for t in range(block_size):
        context = xb[b, :t+1].tolist()
        target  = yb[b, t].item()
        print(f"b={b} t={t}: context={context} → target={target}")
```

---

## Mermaid Diagrams

### Data loader batch sampling

```mermaid
flowchart TD
    A["train_data\n[1003854]"] --> B["torch.randint\nB random start indices\nix: [B]"]
    B --> C["data[i : i+block_size]\nfor each i in ix"]
    C --> D["torch.stack\nx: [B, T]"]
    B --> E["data[i+1 : i+block_size+1]\nfor each i in ix"]
    E --> F["torch.stack\ny: [B, T]"]
    D & F --> G[".to(device)\nmove to GPU/CPU"]
    G --> H["(xb, yb)\nboth: [B, T] torch.long"]

    style D fill:#4a90d9,color:#fff
    style F fill:#e8a838,color:#fff
```

### Examples packed inside one chunk

```mermaid
flowchart LR
    subgraph "chunk of 9 chars [18,47,56,57,58,1,15,47,58]"
        E1["[18] → 47"]
        E2["[18,47] → 56"]
        E3["[18,47,56] → 57"]
        E4["[18,47,56,57] → 58"]
        E5["[18,47,56,57,58] → 1"]
        E6["[18,47,56,57,58,1] → 15"]
        E7["[18,47,56,57,58,1,15] → 47"]
        E8["[18,47,56,57,58,1,15,47] → 58"]
    end
    note["8 examples\npacked in\n9 characters"]
```

---

## Debugging Notes

- **Shape mismatch in stack**: if `data[i:i+block_size]` returns a tensor of length less than `block_size` (e.g., because `i` was sampled too close to the end), `torch.stack` will raise a size mismatch error. Fix: ensure `ix = torch.randint(0, len(data) - block_size, ...)`.
- **`x` and `y` on different devices**: if `x` is on CPU and the model is on CUDA, the forward pass raises `RuntimeError: Expected all tensors to be on the same device`. Always move `x, y` to `device` inside `get_batch`.
- **Forgetting `+1` in y-slice**: the target for position `t` is the character *after* position `t`. If you slice `y = data[i:i+block_size]` (no `+1`), `y[b, t]` equals `x[b, t]` — you'd be predicting the current character, not the next one. The loss would be trivially low and the model would learn nothing useful.
- **batch_size vs block_size confusion**: `batch_size` = how many sequences in parallel (B). `block_size` = how long each sequence is (T). These are independent axes of the tensor.
- **Using `torch.randint` without upper bound correction**: `torch.randint(0, len(data), ...)` would allow `i + block_size >= len(data)`, causing an out-of-bounds slice that returns a shorter tensor and breaks `torch.stack`.

---

## Practical Takeaways

1. `get_batch` is the entry point for all training data. Keep it clean and fast — it is called once per training step.
2. `block_size` (context length) is a true hyperparameter: larger values give the model more context but increase memory and compute quadratically (due to self-attention).
3. A batch of `[B, T]` contains `B × T` independent training examples. The cross-entropy loss is averaged over all of them.
4. Training on all context lengths 1 to `block_size` (not just `block_size`) makes the model robust to variable-length prompts at inference time.
5. Always move input tensors to the device inside `get_batch`, not in the training loop — it keeps the calling code clean.

---

## Further Work

- Implement a version of `get_batch` that returns full contiguous windows (no random sampling) — a sequential data loader. Compare training dynamics.
- Profile `get_batch` with `torch.utils.benchmark`. How does it scale with `batch_size` and `block_size`?
- Implement a `DataLoader` class using PyTorch's `IterableDataset` that wraps this logic. What does this enable?
- Experiment with what happens when `block_size = 1`: the model can only see the current character and must predict the next one with no history. This reduces to the bigram model.
