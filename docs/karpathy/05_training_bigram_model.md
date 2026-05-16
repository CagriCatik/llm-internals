# Chapter 05: Training the Bigram Model

---

## Purpose

This chapter adds the standard PyTorch training loop to the bigram model. Karpathy introduces the AdamW optimiser, runs the training loop for 10,000 steps, and observes the loss drop from ~4.87 to ~2.5. The training loop structure defined here is reused without modification when the Transformer replaces the bigram model.

---

## Core Concepts

### The training loop

The training loop in PyTorch follows a fixed four-step pattern per iteration:

1. **Sample a batch**: call `get_batch("train")` to get `(xb, yb)`.
2. **Forward pass**: call `model(xb, yb)` to get `(logits, loss)`.
3. **Zero gradients**: call `optimizer.zero_grad(set_to_none=True)` to clear accumulated gradients from the previous step.
4. **Backward + update**: call `loss.backward()` to compute gradients, then `optimizer.step()` to update weights.

### AdamW optimiser

Karpathy uses `torch.optim.AdamW` rather than SGD. AdamW is the standard choice for Transformer training. It:

- Maintains per-parameter first and second moment estimates of the gradient (adaptive learning rates).
- Applies weight decay directly to the weights (decoupled from the gradient update).
- Converges much faster than SGD for the typical Transformer loss landscape.

For very small networks like the bigram model, large learning rates (e.g., `1e-3`) are stable. For large Transformers, learning rates around `3e-4` are standard.

### Batch size during training

The demo uses `batch_size = 32` for training (up from 4 in the data loader demo). Larger batches provide lower-variance gradient estimates but use more memory.

### Loss trajectory

Starting loss: ~4.87 (random model).
After 10,000 steps with `lr=1e-3, batch_size=32`: loss ≈ 2.5.
This confirms optimisation is working. The model is learning that certain characters follow other characters with non-uniform probability.

---

## Technical Background

### AdamW update rule

For parameter $\theta$ at step $t$:

1. $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$ (first moment / momentum)
2. $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$ (second moment / adaptive scale)
3. $\hat{m}_t = m_t / (1-\beta_1^t)$ (bias-corrected)
4. $\hat{v}_t = v_t / (1-\beta_2^t)$ (bias-corrected)
5. $\theta_t = \theta_{t-1} - \alpha \cdot \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon) - \alpha \lambda \theta_{t-1}$

Default PyTorch values: $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$, $\lambda=0.01$.

### Why `zero_grad` before `backward`

PyTorch accumulates gradients by default — calling `loss.backward()` adds to any existing `.grad` values. Without zeroing first, gradients from previous batches corrupt the current update. `set_to_none=True` is slightly more memory-efficient than setting gradients to zero tensors.

### Loss at 2.5 — what does it mean?

Cross-entropy loss of 2.5 means the model assigns average probability $e^{-2.5} \approx 0.082$ to the correct next character. Since chance is $1/65 \approx 0.015$, the model has learned something useful — but it is still very weak because it cannot use context beyond the current token.

---

## Code Walkthrough

### Optimizer creation

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
```

`model.parameters()` returns an iterator over all trainable parameters. For the bigram model, this is just the embedding weight of shape `[65, 65]` (4,225 parameters).

### Training loop

```python
batch_size = 32

for steps in range(10000):
    # 1. Sample batch
    xb, yb = get_batch("train")     # xb: [32, 8], yb: [32, 8]

    # 2. Forward pass
    logits, loss = model(xb, yb)    # logits: [256, 65], loss: scalar

    # 3. Zero gradients
    optimizer.zero_grad(set_to_none=True)

    # 4. Backward + update
    loss.backward()
    optimizer.step()

print(loss.item())   # ~2.5 after 10000 steps
```

### Checking progress

```python
# Generate after training
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(context, max_new_tokens=300)[0].tolist()))
```

Output is still not real Shakespeare but is noticeably less random — the model has learned basic character co-occurrence patterns (e.g., vowels tend to follow consonants, spaces tend to follow words).

---

## Implementation Details

- **`lr=1e-3`**: higher than typical Transformer training rate (3e-4). This is fine for the tiny bigram model but must be reduced when self-attention is added.
- **`steps=10000`**: arbitrary; Karpathy experiments with 100, then 10,000. More steps give lower loss up to the model's capacity limit.
- **`set_to_none=True`**: saves memory allocation — instead of filling `.grad` with zeros, it sets `.grad = None`. On the next `backward()`, PyTorch allocates fresh gradient tensors.
- **`loss.item()`**: converts the scalar tensor to a Python float. Without `.item()`, printing `loss` shows extra PyTorch metadata.
- **No learning rate schedule**: the learning rate is constant throughout training. Real training runs use warmup + cosine decay schedules.
- **No validation check during training**: Karpathy observes only the final training loss. The `estimate_loss` function (introduced in the script chapter) adds proper train/val loss estimation.

---

## Code Examples

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

# Assumes: model, get_batch, decode are defined from previous chapters
# model = BigramLanguageModel(vocab_size).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
batch_size = 32

for step in range(10000):
    xb, yb = get_batch("train")            # [B, T]
    logits, loss = model(xb, yb)           # [B*T, C], scalar
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if step % 1000 == 0:
        print(f"step {step}: loss = {loss.item():.4f}")

# Step 0:    loss = 4.8664
# Step 1000: loss = 3.2...
# Step 9000: loss = 2.5...

# Sample from trained model
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(context, max_new_tokens=300)[0].tolist()))
```

---

## Mermaid Diagrams

### Training loop flow

```mermaid
flowchart TD
    A[Start: step = 0] --> B["get_batch('train')\nxb: [B,T]  yb: [B,T]"]
    B --> C["model(xb, yb)\nlogits: [B*T,C]  loss: scalar"]
    C --> D["optimizer.zero_grad()"]
    D --> E["loss.backward()\ncompute gradients"]
    E --> F["optimizer.step()\nupdate weights"]
    F --> G{step < max_steps?}
    G -->|Yes| B
    G -->|No| H["Print final loss\nGenerate sample text"]

    style C fill:#4a90d9,color:#fff
    style E fill:#e8a838,color:#fff
```

### Loss curve (conceptual)

```mermaid
xychart-beta
    title "Bigram Training Loss"
    x-axis [0, 1000, 2000, 5000, 10000]
    y-axis "Cross-entropy loss" 2 --> 5
    line [4.87, 3.8, 3.2, 2.7, 2.5]
```

---

## Debugging Notes

- **Loss not decreasing**: check that `optimizer.zero_grad()` is called *before* `loss.backward()`, not after. Reversed order leaves stale gradients in place.
- **Loss NaN or Inf**: usually caused by too-high a learning rate. Lower `lr` by 10×. Also check for NaN in the input data (e.g., from incorrect tokenisation).
- **`loss.backward()` called on non-scalar**: if `forward()` returns a tensor instead of a scalar loss (e.g., when `targets` is not passed), `backward()` will raise an error. Make sure `targets=yb` is passed to the model.
- **Memory grows over iterations**: if you store `loss` in a list as a tensor (not `.item()`), PyTorch holds the entire computation graph in memory. Always call `.item()` when logging.
- **`set_to_none=True` compatibility**: older PyTorch versions may not support this kwarg. If you get a TypeError, use `optimizer.zero_grad()` without arguments.
- **Forgetting `.to(device)`**: if the model is on CUDA but inputs are on CPU (or vice versa), the forward pass raises a device mismatch error. `get_batch` moves data to `device`; the model must also be on `device` via `model.to(device)`.

---

## Practical Takeaways

1. The PyTorch training loop is always: get batch → forward → zero grad → backward → step. Order matters.
2. Use `AdamW` for Transformer training. Learning rate `1e-3` works for small models; use `3e-4` for larger ones.
3. `loss.item()` is essential for logging — it detaches the scalar from the computation graph and prevents memory leaks.
4. The bigram model trains quickly to ~2.5 loss but cannot improve further because it has no way to use context beyond one token.
5. Monitor both train and val loss in real training runs (done in Chapter 06's script). Just tracking train loss can be misleading if the model overfits.

---

## Further Work

- Plot the full loss curve (store `loss.item()` at every step) and observe the shape. Is it convex? Are there plateaus?
- Experiment with different optimisers: SGD, RMSProp, Adam (without weight decay). Which converges fastest for the bigram model?
- Implement a simple learning rate schedule: halve the learning rate every 2,500 steps. Does it help final loss?
- Run training with `batch_size=1` vs `batch_size=256`. How does gradient variance affect convergence speed?
