# Chapter 06: Port Our Code to a Script

---

## Purpose

Karpathy consolidates everything built in the notebook into a standalone Python script (`bigram.py`). This chapter is primarily about software hygiene: collecting all hyperparameters at the top, adding GPU support, implementing a proper `estimate_loss` function with `torch.no_grad()` and model eval/train mode switching, and packaging the training loop cleanly. The script serves as the base that every subsequent improvement will be applied to.

---

## Core Concepts

### Script organisation

The script is ~120 lines and follows a predictable top-to-bottom structure:

1. **Hyperparameters** — all tunable constants at the top, in one place.
2. **Device detection** — `"cuda"` if available, else `"cpu"`.
3. **Data loading** — read file, tokenise, split.
4. **`get_batch`** — data loader function.
5. **`estimate_loss`** — evaluation function.
6. **Model definition** — `BigramLanguageModel`.
7. **Training loop** — optimiser, iterations, logging.
8. **Generation** — sample from the trained model.

### GPU support

Karpathy adds one-line device detection:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

Three places must be device-aware:

1. **Model**: `model.to(device)` — moves all parameter tensors to the device.
2. **Data**: `x.to(device), y.to(device)` inside `get_batch`.
3. **Generation context**: `torch.zeros((1, 1), dtype=torch.long, device=device)`.

### estimate_loss

The training loop's `loss.item()` is noisy — each mini-batch is a random sample, so the instantaneous loss fluctuates. `estimate_loss()` averages loss over `eval_iters = 200` batches for both splits:

```python
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out
```

Key practices introduced here:

- **`model.eval()` / `model.train()`**: switches between evaluation and training modes. Although the bigram model has no dropout or batch norm (so it makes no difference here), this is a required pattern for all non-trivial models.
- **`@torch.no_grad()`**: disables gradient computation inside the function, reducing memory usage and speeding up inference. This is standard for any evaluation or generation call.
- **Averaging over `eval_iters`**: reduces noise. 200 batches gives a stable estimate.

### Training loop improvements

The loop in the script:

1. Calls `estimate_loss` every `eval_interval` steps (e.g., 300 iterations).
2. Prints formatted train and val loss.
3. Uses `batch_size = 32` by default.

---

## Technical Background

### eval() vs train() mode in PyTorch

`model.eval()` and `model.train()` set a flag on the module that affects certain layer types:

- **`nn.Dropout`**: disabled during eval (all neurons active).
- **`nn.BatchNorm1d`/`nn.BatchNorm2d`**: uses running statistics during eval instead of batch statistics.

For the bigram model (embedding only), there is no behavioural difference — but the pattern is important to establish for the Transformer, which will use both dropout and layer norm.

### `@torch.no_grad()`

Inside `torch.no_grad()`, all operations do not create computation graph nodes. This means:

- No memory for intermediate activations stored (no backward pass possible).
- Tensors do not have `.requires_grad = True` propagated.
- Significant memory savings for large models during evaluation.

The decorator form `@torch.no_grad()` applies the context manager to the entire function.

### Script as a baseline

The script is named `bigram.py` in the lecture. It is the reference baseline. When Karpathy adds self-attention, he modifies this script directly, committing each step. This matches the nanoGPT development history.

---

## Code Walkthrough

### Full script structure

```python
# ── Hyperparameters ─────────────────────────────────────────────
batch_size   = 32
block_size   = 8
max_iters    = 5000
eval_interval = 300
learning_rate = 1e-3
device = "cuda" if torch.cuda.is_available() else "cpu"
eval_iters   = 200
# ────────────────────────────────────────────────────────────────

torch.manual_seed(1337)

# ── Data ────────────────────────────────────────────────────────
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data   = data[n:]

# ── Data Loader ─────────────────────────────────────────────────
def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size]     for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

# ── Evaluation ──────────────────────────────────────────────────
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# ── Model ────────────────────────────────────────────────────────
# (BigramLanguageModel definition from Chapter 04)
model = BigramLanguageModel(vocab_size)
m = model.to(device)

# ── Training ─────────────────────────────────────────────────────
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, "
              f"val loss {losses['val']:.4f}")

    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# ── Generation ───────────────────────────────────────────────────
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(context, max_new_tokens=500)[0].tolist()))
```

### Typical training output

```
step 0:    train loss 4.4435, val loss 4.4452
step 300:  train loss 2.8115, val loss 2.8206
step 3000: train loss 2.5103, val loss 2.5078
```

---

## Implementation Details

- **`eval_iters = 200`**: averaging over 200 batches × 32 samples = 6,400 examples. This is enough for stable loss estimates at this scale.
- **`eval_interval = 300`**: evaluation is expensive (200 forward passes). Running it every 300 training steps is a reasonable trade-off.
- **Model variable shadowing**: Karpathy creates `m = model.to(device)`. In PyTorch, `.to(device)` moves the model *in-place* and returns the same object. `m` and `model` are the same object. The separate variable `m` is not needed (Karpathy uses it briefly for clarity).
- **`torch.manual_seed(1337)`**: ensures reproducibility of the training run across machines. The seed must be set before model creation and before the first `get_batch` call.
- **`losses = torch.zeros(eval_iters)`**: pre-allocating the loss buffer avoids dynamic list appends. `.mean()` on a tensor is more efficient than Python `sum(list)/len(list)`.
- **Script name `bigram.py`**: this is the "b.py" Karpathy references. It becomes the scaffold that grows into the final Transformer script over the next chapters.

---

## Code Examples

```python
# Minimal reproduction of the estimate_loss function
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()   # disable dropout, use running stats for BN
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)   # [eval_iters]
        for k in range(eval_iters):
            X, Y = get_batch(split)        # [B, T], [B, T]
            _, loss = model(X, Y)          # scalar
            losses[k] = loss.item()        # Python float → stored in tensor
        out[split] = losses.mean().item()  # average over 200 batches
    model.train()  # re-enable training behaviour
    return out     # {"train": float, "val": float}
```

---

## Mermaid Diagrams

### Script execution flow

```mermaid
flowchart TD
    A[Load hyperparameters] --> B[Load & tokenise data]
    B --> C[Define get_batch]
    C --> D[Define estimate_loss]
    D --> E[Instantiate model\n.to device]
    E --> F[Create AdamW optimizer]
    F --> G{iter % eval_interval == 0?}
    G -->|Yes| H[estimate_loss\n200 batches each split]
    H --> I[Print train+val loss]
    I --> J[get_batch train]
    G -->|No| J
    J --> K[forward → loss]
    K --> L[zero_grad → backward → step]
    L --> M{iter < max_iters?}
    M -->|Yes| G
    M -->|No| N[generate 500 chars\nprint output]
```

### estimate_loss internals

```mermaid
flowchart LR
    A["model.eval()"] --> B[split = 'train']
    B --> C["get_batch\n[B, T]"]
    C --> D["model(X,Y)\nscalar loss"]
    D --> E["losses[k] = loss.item()"]
    E --> F{k < eval_iters?}
    F -->|Yes| C
    F -->|No| G["out['train'] = losses.mean()"]
    G --> H[split = 'val']
    H --> C2["get_batch\n[B, T]"]
    C2 --> D2["model(X,Y)\nscalar loss"]
    D2 --> E2["losses[k] = loss.item()"]
    E2 --> F2{k < eval_iters?}
    F2 -->|Yes| C2
    F2 -->|No| G2["out['val'] = losses.mean()"]
    G2 --> I["model.train()"]
    I --> J["return out"]
```

---

## Debugging Notes

- **Forgetting `model.train()` after `estimate_loss`**: if you call `estimate_loss` inside the training loop but forget to call `model.train()` at the end, the model remains in eval mode. Dropout is disabled, batch norm uses running stats. Training dynamics change silently.
- **`@torch.no_grad()` on a function that creates parameters**: if you decorate a function that initialises parameters with `@torch.no_grad()`, the parameters are created without gradient tracking. Do not use this decorator on `__init__`.
- **Printing `loss` not `loss.item()`**: printing the tensor shows the computation graph metadata. Logging `loss.item()` is cleaner and avoids accidental graph references.
- **All hyperparameters at the top**: if any hyperparameter is defined inside a function or class, you lose the ability to see and change all of them in one place. The script pattern enforces this discipline.
- **Device mismatch for context tensor**: `torch.zeros((1, 1), dtype=torch.long)` without `device=device` creates a CPU tensor. If the model is on CUDA, the forward pass fails with a device mismatch.

---

## Practical Takeaways

1. Always put all hyperparameters at the top of the script. Never bury magic numbers inside function bodies.
2. `estimate_loss` is the correct way to measure model performance — average over many batches in eval mode with `torch.no_grad()`.
3. `model.eval()` / `model.train()` is mandatory for models with dropout or batch norm. Build the habit now even when using the bigram model.
4. GPU support requires three changes: device string, model `.to(device)`, data `.to(device)`.
5. The script structure (hyperparams → data → loader → eval → model → train → generate) is a template you will use for every project.

---

## Further Work

- Add a command-line argument parser (`argparse`) so hyperparameters can be set from the command line without editing the script.
- Add model checkpointing: save `model.state_dict()` every `eval_interval` steps to a `.pt` file. Implement checkpoint loading to resume training.
- Implement a `wandb` logging integration: replace the `print` statement with `wandb.log({"train_loss": ..., "val_loss": ...})`.
- Profile the script with `torch.profiler` and identify where time is spent (data loading, forward pass, backward pass).
