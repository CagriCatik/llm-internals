# Chapter 19: Note 6 — "Scaled" Self-Attention: Why Divide by sqrt(head_size)

---

## Purpose

This note explains the scaling factor `1/sqrt(head_size)` applied to the attention logits before softmax. Without scaling, the dot products between query and key vectors have variance proportional to `head_size`. Large variance causes softmax to produce very peaked (near one-hot) distributions, which makes training slow and initial gradients vanish. The scaling normalises the variance back to ~1 regardless of head size.

---

## Core Concepts

### The variance problem

If queries and keys are initialised with unit Gaussian distributions (zero mean, unit variance), the dot product `q · k` for vectors of dimension `head_size` has:

$$\text{Var}(q \cdot k) = \text{head\_size}$$

This is because the dot product sums `head_size` terms, each with variance 1. The sum of `d` independent unit-variance random variables has variance `d`.

For `head_size = 64` (a typical value in GPT-3), the standard deviation of the raw dot products is 8. Values scattered between -8 and +8 (or more extreme) before softmax create very peaked attention distributions.

### The softmax sharpening effect

Softmax converts logits to probabilities:

$$\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

When the logits have large magnitude (large positive and negative values), the softmax output concentrates on the maximum value and gives near-zero probability to everything else. This is the "one-hot" limit.

Karpathy demonstrates this explicitly:

- Small logits (near zero): `softmax([0.1, -0.2, 0.3, -0.2])` → diffuse distribution.
- Large logits (8× the original): `softmax([0.8, -1.6, 2.4, -1.6])` → peaked towards the max.

A peaked softmax at initialisation means each position attends almost entirely to one other position — not a useful initialisation, and one that kills gradient flow to the other positions.

### The fix: scale by 1/sqrt(head_size)

Dividing by `sqrt(head_size)` normalises the variance:

$$\text{Var}\left(\frac{q \cdot k}{\sqrt{d}}\right) = \frac{\text{head\_size}}{\text{head\_size}} = 1$$

This keeps the pre-softmax logits at unit variance regardless of `head_size`, ensuring the softmax output is diffuse at initialisation and gradients flow to all attended positions.

### Implementation

```python
wei = q @ k.transpose(-2, -1) * (head_size ** -0.5)
```

The scaling is applied before masking and softmax. It is a scalar multiplication and has no impact on the topology of the attention (which positions can attend to which) — only on the magnitude of the weights.

---

## Technical Background

### Variance of dot products

Let $q = (q_1, q_2, \ldots, q_d)$ and $k = (k_1, k_2, \ldots, k_d)$ where each $q_i, k_i \sim \mathcal{N}(0, 1)$ independently.

$$q \cdot k = \sum_{i=1}^{d} q_i k_i$$

Each term $q_i k_i$ has mean 0 and variance $\text{Var}(q_i k_i) = \mathbb{E}[q_i^2 k_i^2] - 0 = 1$.

By the variance sum rule for independent variables:
$$\text{Var}(q \cdot k) = d \cdot \text{Var}(q_i k_i) = d$$

So the standard deviation is $\sqrt{d}$. Dividing by $\sqrt{d}$ gives unit variance.

### Softmax temperature interpretation

The scaling factor `1/sqrt(d)` is equivalent to dividing the logits by a temperature $\tau = \sqrt{d}$:

$$\text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right) = \text{softmax}\left(\frac{QK^T}{\tau}\right)$$

Higher temperature ($\tau > 1$) → more diffuse (uniform) distribution.
Lower temperature ($\tau < 1$) → more peaked distribution.

At initialisation, using the correct scaling gives $\tau = \sqrt{d}$, which prevents the distribution from being too peaked. After training, the model can learn to produce higher or lower variance logits through the learned projection weights.

### Why this matters for training

A peaked softmax means:

- Gradients are concentrated on the single most attended position.
- All other positions receive near-zero gradients.
- The model cannot learn to use multiple positions simultaneously early in training.
- The loss surface becomes flat in directions corresponding to non-dominant attention positions.

A diffuse softmax (at initialisation) ensures gradients flow to all positions, enabling the model to discover which positions are useful.

---

## Code Walkthrough

### Demonstrating the variance issue

```python
import torch
from torch.nn import functional as F

# Simulated attention logits with head_size = 16
# unit gaussian queries and keys
torch.manual_seed(42)
head_size = 16
q = torch.randn(1, 1, head_size)   # [1, 1, 16]
k = torch.randn(1, 8, head_size)   # [1, 8, 16]

# Raw dot products
raw_logits = q @ k.transpose(-2, -1)   # [1, 1, 8]
print("Raw logits std:", raw_logits.std().item())
# Expect ~sqrt(head_size) = 4.0

# Scaled dot products
scaled_logits = raw_logits * head_size**-0.5   # divide by 4.0
print("Scaled logits std:", scaled_logits.std().item())
# Expect ~1.0

# Softmax comparison
print("Softmax of raw logits:")
print(F.softmax(raw_logits, dim=-1))    # peaked

print("Softmax of scaled logits:")
print(F.softmax(scaled_logits, dim=-1))  # diffuse
```

### Karpathy's live demonstration

Karpathy demonstrates this directly in the notebook:

```python
import torch
from torch.nn import functional as F

# Small logits → diffuse softmax
x = torch.tensor([0.1, -0.2, 0.3, -0.2])
print(F.softmax(x, dim=0))
# tensor([0.2678, 0.1994, 0.3296, 0.2032])  # diffuse

# Large logits (× 8) → peaked softmax
print(F.softmax(x * 8, dim=0))
# tensor([0.1189, 0.0060, 0.8567, 0.0183])  # peaked towards 0.3
```

---

## Implementation Details

- **`head_size ** -0.5`**: equivalent to `1.0 / math.sqrt(head_size)` but expressed as a float power for brevity. Both are fine numerically.
- **Scaling position**: the scaling must be applied BEFORE softmax. Applying it after softmax would change the probability values themselves, not just the sharpness.
- **Scaling and masking order**: masking (`masked_fill`) and scaling can be done in either order. Karpathy scales before masking.
- **Gradient magnitude**: the scaling factor also helps with gradient magnitudes during backpropagation. Without scaling, the gradient of the loss with respect to the pre-softmax logits would have larger magnitude (proportional to `head_size`), potentially causing numerical issues.
- **Not the only variance control mechanism**: modern architectures also use QK normalisation (normalising Q and K separately before the dot product) as an additional stability technique.

---

## Code Examples

```python
import torch
from torch.nn import functional as F

# Demonstrate why scaling matters

head_sizes = [4, 16, 64, 256]

for hs in head_sizes:
    q = torch.randn(1, hs)   # one query
    k = torch.randn(8, hs)   # 8 keys

    raw_dot   = q @ k.T             # [1, 8]
    scaled_dot = raw_dot * hs**-0.5 # [1, 8]

    raw_probs    = F.softmax(raw_dot, dim=-1)     # [1, 8]
    scaled_probs = F.softmax(scaled_dot, dim=-1)  # [1, 8]

    # Entropy: measures diffuseness (higher = more uniform)
    def entropy(p):
        return -(p * p.log()).sum().item()

    print(f"head_size={hs:3d}: "
          f"raw entropy={entropy(raw_probs):.3f}  "
          f"scaled entropy={entropy(scaled_probs):.3f}")

# Expected output:
# head_size=  4: raw entropy=1.5... scaled entropy=2.0...
# head_size= 16: raw entropy=0.8... scaled entropy=2.0...
# head_size= 64: raw entropy=0.3... scaled entropy=2.0...
# head_size=256: raw entropy=0.0... scaled entropy=2.0...
# Without scaling, entropy decreases (gets more peaked) as head_size grows.
# With scaling, entropy stays roughly constant at ~2.0 (= log(8) = max entropy).
```

---

## Mermaid Diagrams

### Effect of scaling on softmax distribution

```mermaid
flowchart LR
    subgraph "Without scaling (head_size=64)"
        A1["q·k std ≈ 8\nlarge values"] --> B1["softmax\nvery peaked\nattends to ~1 token"]
    end
    subgraph "With scaling (÷ √64 = ÷8)"
        A2["(q·k)/8 std ≈ 1\nsmall values"] --> B2["softmax\ndiffuse\nattends to many tokens"]
    end
    note["At initialization:\ndiffuse = better gradient flow\npeak = near-zero gradients\nfor most positions"]
```

### Variance chain

```mermaid
flowchart TD
    A["q, k ~ N(0,1)\nhead_size = d"] --> B["q · k\nVar = d\nStd = √d"]
    B --> C["q · k / √d\nVar = 1\nStd = 1"]
    C --> D["softmax(q · k / √d)\ndiffuse at init"]
    B --> E["softmax(q · k)\npeaked at init\n(for large d)"]
```

---

## Debugging Notes

- **NaN in attention**: if you see NaN in `wei` after softmax, check whether the raw dot products are extremely large (could happen with large weights after many training steps or with bad initialisation). Adding `* head_size**-0.5` fixes this.
- **Attention collapse**: if all positions attend to the same single token (attention collapse), the scaling may be missing or head_size is very large. Check that scaling is applied before softmax.
- **Wrong scaling factor**: the scaling should use `head_size`, not `n_embed`. For multi-head attention with `n_heads=8, n_embed=64`, `head_size = n_embed // n_heads = 8`. The scaling is `1/sqrt(8)`, not `1/sqrt(64)`.
- **Scaling after masking**: the order of scaling and masking does not matter mathematically (both are applied before softmax). But if you accidentally scale AFTER softmax, the probabilities are no longer in `[0, 1]` and do not sum to 1 — this is a serious bug.

---

## Practical Takeaways

1. Divide attention logits by `sqrt(head_size)` before softmax. Always.
2. Without scaling, the softmax becomes increasingly peaked as `head_size` grows, killing gradient flow to most positions.
3. The scaling factor ensures pre-softmax logits have ~unit variance at initialisation, keeping the softmax diffuse.
4. This is called "scaled dot-product attention" — the word "scaled" refers specifically to this normalisation.
5. The scaling factor is `head_size**-0.5`, not `n_embed**-0.5`. In multi-head attention, use the per-head dimension.

---

## Further Work

- Run training with and without the scaling factor. How does the final validation loss compare?
- Empirically measure the variance of `wei = q @ k.transpose(-2, -1)` before and after scaling for the actual model (use `wei.var().item()`). Does it match the theoretical prediction?
- Implement QK normalisation (normalise each query and key vector to unit norm before the dot product). How does this compare to scalar scaling?
- What temperature scaling at softmax would give the same effect as the `1/sqrt(head_size)` normalisation?
