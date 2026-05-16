# Chapter 24: LayerNorm (and Its Relationship to BatchNorm)

---

## Purpose

This chapter adds layer normalisation (LayerNorm) to the Transformer blocks. LayerNorm is the second major innovation (alongside residual connections) that makes deep Transformers trainable. Karpathy explains the relationship to batch normalisation (covered in his makemore series), the one-line difference between the two, and a key deviation from the original "Attention Is All You Need" paper: the modern convention of applying LayerNorm **before** the sublayer (pre-norm), not after (post-norm as in the original paper).

---

## Core Concepts

### BatchNorm vs LayerNorm: the one-line difference

**BatchNorm** normalises across the batch dimension for each feature:

- For a feature (column) at position $(b, t, c)$: compute mean/std across all `b` and `t` (the batch).
- Normalises each channel independently across examples and positions.

**LayerNorm** normalises across the feature dimension for each example:

- For a token at position $(b, t)$: compute mean/std across all channels `c`.
- Normalises each token's feature vector independently.

Karpathy implements both in code and shows the only change is which dimension is normalised (0 for batch, 1 for features/channel). He shows the `BatchNorm1d` code from makemore and changes `dim=0` to `dim=1` to get LayerNorm.

### Why LayerNorm for Transformers

BatchNorm has a problem with Transformers:

- During training, it computes batch statistics (mean/std across B) and maintains running averages for inference.
- With variable sequence lengths or small batch sizes, batch statistics are noisy.
- The B and T dimensions both act as batch dimensions in text, making the normalisation semantics ambiguous.

LayerNorm normalises within each example independently:

- No cross-example dependencies.
- Works correctly with batch size 1 (important for inference).
- No running statistics to maintain (same behaviour in train and eval mode).
- Naturally handles variable sequence lengths.

### Pre-norm vs post-norm

The original Transformer paper uses **post-norm**: LayerNorm is applied AFTER the sublayer and the residual addition:

```python
x = layer_norm(x + attention(x))   # post-norm (original paper)
```

Modern practice (and the lecture) uses **pre-norm**: LayerNorm is applied BEFORE the sublayer:

```python
x = x + attention(layer_norm(x))   # pre-norm (modern, GPT-2 style)
```

Pre-norm is more stable at training and gives better results, especially for very deep networks. Karpathy notes this explicitly as "a slight deviation from the original paper but one that is more common now."

There is also a final LayerNorm after all blocks, before the `lm_head`. This is standard in GPT-2.

### The gamma and beta parameters

LayerNorm includes learned scale (`gamma`) and shift (`beta`) parameters. These allow the model to undo the normalisation if needed. They are initialised to 1 and 0 respectively. PyTorch's `nn.LayerNorm` includes these automatically.

---

## Technical Background

### LayerNorm mathematics

For a token vector $x \in \mathbb{R}^C$ (where $C = n\_embed$):

$$\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sigma + \epsilon} + \beta$$

where:

- $\mu = \frac{1}{C} \sum_{c=1}^{C} x_c$ — mean over channels.
- $\sigma = \sqrt{\frac{1}{C} \sum_{c=1}^{C} (x_c - \mu)^2}$ — std over channels.
- $\gamma, \beta \in \mathbb{R}^C$ — learned scale and shift (initialised to 1 and 0).
- $\epsilon \approx 10^{-5}$ — numerical stability term.

Each token's feature vector is independently normalised to zero mean and unit variance, then scaled and shifted by the learned parameters.

### BatchNorm mathematics

For BatchNorm at feature dimension $c$:
$$\text{BatchNorm}(x)_{b,c} = \gamma_c \cdot \frac{x_{b,c} - \mu_c}{\sigma_c + \epsilon} + \beta_c$$

where $\mu_c = \frac{1}{B} \sum_b x_{b,c}$ (mean across batch).

The key difference: BatchNorm normalises across examples (axis 0/batch); LayerNorm normalises across features (axis -1/channel).

### Why pre-norm trains better

In post-norm, the output of each block goes through LayerNorm before being added to the next block. This can cause gradients to vanish because the normalisation constrains the output magnitude. In pre-norm, the residual stream is not normalised — it can grow in scale, which helps gradient flow. Modern research generally confirms pre-norm is more stable.

---

## Code Walkthrough

### Karpathy's BatchNorm → LayerNorm derivation

Starting from his BatchNorm implementation from makemore:

```python
class BatchNorm1d:
    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum
        self.training = True
        self.gamma = torch.ones(dim)   # scale
        self.beta  = torch.zeros(dim)  # shift
        self.running_mean = torch.zeros(dim)
        self.running_var  = torch.ones(dim)

    def __call__(self, x):
        if self.training:
            xmean = x.mean(0, keepdim=True)   # mean over BATCH (dim 0)
            xvar  = x.var(0, keepdim=True)
        else:
            xmean = self.running_mean
            xvar  = self.running_var
        xhat = (x - xmean) / torch.sqrt(xvar + self.eps)
        self.out = self.gamma * xhat + self.beta
        return self.out
```

LayerNorm: change `dim=0` to `dim=1` (normalise over features, not batch):

```python
class LayerNorm1d:
    def __init__(self, dim, eps=1e-5):
        self.eps = eps
        self.gamma = torch.ones(dim)   # scale
        self.beta  = torch.zeros(dim)  # shift
        # No running statistics needed!

    def __call__(self, x):
        xmean = x.mean(1, keepdim=True)   # mean over FEATURES (dim 1)
        xvar  = x.var(1, keepdim=True)
        xhat  = (x - xmean) / torch.sqrt(xvar + self.eps)
        return self.gamma * xhat + self.beta
```

No running statistics, no training/eval distinction — LayerNorm behaves the same in both modes.

### Incorporating PyTorch's nn.LayerNorm

In the Transformer, use `nn.LayerNorm(n_embed)`:

```python
class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        # Layer norms (pre-norm formulation)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)

    def forward(self, x):
        # Pre-norm: LayerNorm BEFORE attention
        x = x + self.sa(self.ln1(x))     # [B, T, n_embed]
        # Pre-norm: LayerNorm BEFORE feedforward
        x = x + self.ffwd(self.ln2(x))   # [B, T, n_embed]
        return x
```

### Final LayerNorm before lm_head

```python
class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        ...
        self.blocks  = nn.Sequential(*[Block(n_embed, n_head=4) for _ in range(n_layer)])
        self.ln_f    = nn.LayerNorm(n_embed)   # ← final layer norm
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        ...
        x = self.blocks(x)    # [B, T, n_embed]
        x = self.ln_f(x)      # [B, T, n_embed] ← normalise before projection
        logits = self.lm_head(x)
```

### Training result

- Before LayerNorm (residual connections only): val loss ~2.08
- After adding LayerNorm: val loss ~2.06

Small improvement, but LayerNorm becomes more impactful with deeper/wider models.

---

## Implementation Details

- **`nn.LayerNorm(n_embed)`**: normalises the last `n_embed` dimensions. For input `[B, T, n_embed]`, it normalises across the last dimension (channel), independently for each `(b, t)` position.
- **`elementwise_affine=True`** (default): includes learnable `gamma` and `beta` parameters. Setting it to `False` would give a purely normalising transform with no learnable parameters.
- **Pre-norm**: `self.sa(self.ln1(x))` — `ln1` is applied to `x` before passing to `sa`, not to the output. This is the pre-norm formulation.
- **Two LayerNorms per block**: `ln1` before attention, `ln2` before FFN.
- **Final LayerNorm `ln_f`**: applied after all blocks, before `lm_head`. Ensures the final representation is normalised before projection to vocabulary logits.
- **No running statistics**: unlike BatchNorm, `nn.LayerNorm` has no running mean/variance buffers. `model.eval()` does not change its behaviour.
- **`gamma` parameter shape**: `[n_embed]` — one scale per channel. Initialised to ones.
- **`beta` parameter shape**: `[n_embed]` — one shift per channel. Initialised to zeros.

---

## Code Examples

```python
import torch
import torch.nn as nn

n_embed = 32

# nn.LayerNorm usage
ln = nn.LayerNorm(n_embed)   # normalises over last dim (size n_embed)

x = torch.randn(4, 8, n_embed)   # [B=4, T=8, C=32]
out = ln(x)                       # [4, 8, 32]

# Verify: each (b, t) vector has mean ≈ 0 and std ≈ 1
print(out[0, 0].mean().item())   # ≈ 0.0
print(out[0, 0].std().item())    # ≈ 1.0 (after gamma/beta which start at 1/0)

# Learnable parameters
print(ln.weight.shape)   # [32] — gamma
print(ln.bias.shape)     # [32] — beta

# Block with pre-norm
class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1  = nn.LayerNorm(n_embd)   # before attention
        self.ln2  = nn.LayerNorm(n_embd)   # before FFN

    def forward(self, x):
        x = x + self.sa(self.ln1(x))    # pre-norm residual attention
        x = x + self.ffwd(self.ln2(x))  # pre-norm residual FFN
        return x
```

---

## Mermaid Diagrams

### LayerNorm position in block (pre-norm)

```mermaid
flowchart TD
    X["x: [B, T, n_embed]\nResidual stream"] --> SKIP1["(skip)"]
    X --> LN1["ln1: LayerNorm\n[B, T, n_embed]"]
    LN1 --> SA["MultiHeadAttention\n[B, T, n_embed]"]
    SA & SKIP1 --> ADD1["+"]
    ADD1 --> X2["x: [B, T, n_embed]"]

    X2 --> SKIP2["(skip)"]
    X2 --> LN2["ln2: LayerNorm\n[B, T, n_embed]"]
    LN2 --> FFW["FeedForward\n[B, T, n_embed]"]
    FFW & SKIP2 --> ADD2["+"]
    ADD2 --> X3["x: [B, T, n_embed]"]

    style LN1 fill:#9b59b6,color:#fff
    style LN2 fill:#9b59b6,color:#fff
```

### BatchNorm vs LayerNorm normalization axes

```mermaid
flowchart LR
    subgraph "Input [B, T, C]"
        BN_note["BatchNorm: mean/std\ncomputed over B and T\nfor each channel c\n(normalise columns)"]
        LN_note["LayerNorm: mean/std\ncomputed over C\nfor each (b, t)\n(normalise rows)"]
    end
```

---

## Debugging Notes

- **Post-norm vs pre-norm confusion**: `x = layer_norm(x + sublayer(x))` (post-norm) applies LayerNorm to the sum. `x = x + sublayer(layer_norm(x))` (pre-norm) applies LayerNorm to the input of the sublayer. They are different. Pre-norm is the modern standard.
- **LayerNorm normalising wrong dimension**: `nn.LayerNorm(n_embed)` normalises the LAST dimension of size `n_embed`. If you pass the wrong `normalized_shape`, it normalises different dimensions. Check the PyTorch docs for the exact semantics of `normalized_shape`.
- **Missing final ln_f**: if the final `nn.LayerNorm` before `lm_head` is omitted, the model loses normalisation at the output of the last block. This is usually a minor issue for small models but matters for large ones.
- **BatchNorm in Transformer**: if you accidentally use `nn.BatchNorm1d` instead of `nn.LayerNorm`, you introduce cross-example dependencies. With sequences of variable length (and even fixed length), the batch statistics are noisy and the model behaves differently in train vs. eval mode.
- **`eps` parameter**: the default `eps=1e-5` in `nn.LayerNorm` prevents division by zero. For very small `n_embed` or degenerate inputs, this might not be enough. Usually not an issue in practice.

---

## Practical Takeaways

1. LayerNorm normalises each token's feature vector independently. BatchNorm normalises each feature across examples. Use LayerNorm for Transformers.
2. Pre-norm (apply LayerNorm before the sublayer) is the modern standard and is more training-stable than post-norm (original paper).
3. Each block needs two LayerNorms: `ln1` before attention and `ln2` before FFN.
4. Add a final `ln_f` after all blocks and before `lm_head`.
5. LayerNorm has no running statistics — it behaves identically in train and eval mode. This is a significant advantage over BatchNorm for sequence models.

---

## Further Work

- Implement the post-norm formulation (`x = ln(x + sublayer(x))`) and compare training dynamics to pre-norm. Which converges faster for 3 and 6 blocks?
- Implement RMSNorm (used in LLaMA): normalise by root-mean-square only (no mean subtraction). How does it compare?
- Inspect the `gamma` (weight) values after training. Are they close to 1 or have they diverged significantly from initialisation?
- Remove all LayerNorms and train. How much does validation loss increase? Plot the loss curves with and without LayerNorm.
