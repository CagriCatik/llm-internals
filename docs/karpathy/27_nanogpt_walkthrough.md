# Chapter 27: Super Quick Walkthrough of nanoGPT — Batched Multi-Headed Self-Attention

---

## Purpose

Karpathy briefly tours the nanoGPT codebase to show how the production version differs from the pedagogical version built in this lecture. The key difference is the implementation of multi-head attention: nanoGPT processes all heads simultaneously in a single batched matrix operation (treating heads as an additional batch dimension), rather than using a Python list of `Head` objects. This is more memory-efficient and faster in practice.

---

## Core Concepts

### nanoGPT structure

nanoGPT consists of two files:

- **`model.py`** (~300 lines): the GPT model definition — almost identical to what the lecture built.
- **`train.py`** (~300 lines): the training loop — more complex, with checkpointing, distributed training, learning rate decay, and weight decay.

The lecture's model is intentionally simpler. The primary architectural difference is in the attention implementation.

### Batched multi-head attention

In the lecture, multi-head attention is implemented as a Python list:

```python
self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
out = torch.cat([h(x) for h in self.heads], dim=-1)
```

This processes each head sequentially in Python (though the PyTorch operations within each head are GPU-parallelised). In nanoGPT, all heads are processed in a single batched matrix operation by introducing a head dimension:

```python
# Q, K, V projections: [B, T, 3 * n_embed]
qkv = self.c_attn(x)
q, k, v = qkv.split(n_embed, dim=2)   # each: [B, T, n_embed]

# Reshape to introduce head dimension
# [B, T, n_embed] → [B, T, n_head, head_size] → [B, n_head, T, head_size]
k = k.view(B, T, n_head, hs).transpose(1, 2)   # [B, n_head, T, hs]
q = q.view(B, T, n_head, hs).transpose(1, 2)   # [B, n_head, T, hs]
v = v.view(B, T, n_head, hs).transpose(1, 2)   # [B, n_head, T, hs]

# Attention: now n_head acts as another batch dimension
att = (q @ k.transpose(-2, -1)) * (hs ** -0.5)  # [B, n_head, T, T]
att = att.masked_fill(bias[:,:,:T,:T] == 0, float("-inf"))
att = F.softmax(att, dim=-1)
att = self.attn_dropout(att)

y = att @ v   # [B, n_head, T, T] @ [B, n_head, T, hs] → [B, n_head, T, hs]

# Reassemble: [B, n_head, T, hs] → [B, T, n_embed]
y = y.transpose(1, 2).contiguous().view(B, T, n_embed)
```

This single block of code replaces the entire `Head` class and `MultiHeadAttention` class from the lecture. It is mathematically equivalent but operates in 4D tensors (`[B, n_head, T, head_size]`) instead of 3D (`[B, T, head_size]` per head).

### GELU instead of ReLU

nanoGPT uses the GELU (Gaussian Error Linear Unit) activation in the feedforward network:

```python
class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu    = nn.GELU()    # ← GELU, not ReLU
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
    ...
```

GELU is used because it matches GPT-2's original implementation and allows loading OpenAI's pretrained weights.

### GPT class in nanoGPT

The top-level `GPT` class is nearly identical to the lecture's model:

- `wte`: word (token) embedding table `[vocab_size, n_embed]`
- `wpe`: positional embedding table `[block_size, n_embed]`
- `h`: `nn.ModuleList` of `Block` objects (the Transformer blocks)
- `ln_f`: final layer norm
- `lm_head`: linear projection to vocabulary

The `generate` function is also very similar.

### What's different in train.py

The training loop in nanoGPT adds:

- **Checkpoint saving/loading**: save `state_dict` and resume training.
- **Learning rate scheduling**: cosine decay with linear warmup.
- **Weight decay**: separate weight groups (only weight matrices, not biases/embeddings, get weight decay).
- **Gradient clipping**: `torch.nn.utils.clip_grad_norm_`.
- **Distributed training**: multi-GPU support with PyTorch DDP.
- **Mixed precision**: `torch.autocast` for bfloat16/float16 training.
- **`torch.compile`**: PyTorch 2.0 model compilation for faster execution.

---

## Technical Background

### Why 4D tensors for batched multi-head attention

In the lecture: each `Head` object has its own Q/K/V weight matrices. Processing heads sequentially in Python has overhead — each iteration of `[h(x) for h in self.heads]` is a separate Python function call, dispatching separate GPU kernels.

In nanoGPT: all heads' Q, K, V projections are computed in a single matrix multiply (Q/K/V combined into `c_attn = nn.Linear(n_embed, 3 * n_embed)`). The head dimension is embedded as a reshape, and all heads' attention operations are batched into a single GEMM call. This is more efficient.

### The `.contiguous()` call

After `y.transpose(1, 2)`, the tensor may not be contiguous in memory (the transpose changes the logical view without physically moving data). `.view(B, T, n_embed)` requires contiguous memory layout. `.contiguous()` forces a memory copy if needed.

### Flash Attention

For very long sequences, the standard attention implementation (`q @ k.T` → softmax → `@ v`) is memory-intensive (O(T²) space for the attention matrix). Flash Attention (Dao et al., 2022) fuses the attention computation to avoid materialising the full `[B, n_head, T, T]` matrix, reducing memory from O(T²) to O(T).

PyTorch 2.0's `F.scaled_dot_product_attention` provides Flash Attention transparently.

---

## Code Walkthrough

### CausalSelfAttention in nanoGPT (simplified)

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # Combined Q, K, V projection
        self.c_attn  = nn.Linear(config.n_embd, 3 * config.n_embd)
        # Output projection
        self.c_proj  = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head  = config.n_head
        self.n_embd  = config.n_embd
        # Causal mask (buffer)
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size)
        )   # [1, 1, T, T] — broadcastable across B and n_head

    def forward(self, x):
        B, T, C = x.size()   # C = n_embd
        hs = C // self.n_head

        # Compute Q, K, V in one projection
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # Each: [B, T, C]

        # Reshape to [B, n_head, T, hs]
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)   # [B, nh, T, hs]
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)   # [B, nh, T, hs]
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)   # [B, nh, T, hs]

        # Attention scores
        att = (q @ k.transpose(-2, -1)) * (hs ** -0.5)     # [B, nh, T, T]
        att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # Aggregate values
        y = att @ v                                          # [B, nh, T, hs]

        # Reassemble heads
        y = y.transpose(1, 2).contiguous().view(B, T, C)    # [B, T, n_embd]
        y = self.resid_dropout(self.c_proj(y))              # [B, T, n_embd]
        return y
```

### Comparison: lecture vs nanoGPT

| Aspect | Lecture | nanoGPT |
|---|---|---|
| Head implementation | `nn.ModuleList([Head(hs) for ...])`| Reshape + batched matmul |
| Q/K/V projection | Separate `nn.Linear` per head per type | Combined `nn.Linear(n_embd, 3*n_embd)` |
| Attention matrix shape | `[B, T, T]` per head | `[B, n_head, T, T]` all heads at once |
| Output reassembly | `torch.cat([h(x) for h], dim=-1)` | `transpose + contiguous + view` |
| Activation | ReLU | GELU |
| Equivalence | Mathematically identical | Same computation |

---

## Implementation Details

- **Combined c_attn**: `nn.Linear(n_embd, 3 * n_embd)` produces Q, K, V simultaneously. Splitting with `.split(n_embd, dim=2)` gives three tensors of shape `[B, T, n_embd]`. This is a single matrix multiply instead of three.
- **Bias registration**: the causal mask in nanoGPT is registered as a buffer with shape `[1, 1, block_size, block_size]` (4D). The leading `[1, 1]` allows broadcasting over both B and n_head.
- **`.contiguous()`**: required after `.transpose(1, 2)` because `.view()` requires contiguous memory. If the tensor is already contiguous, `.contiguous()` is a no-op.
- **Weight decay separation**: in nanoGPT's training loop, weight matrices are separated from biases and embeddings. Only weight matrices get weight decay. This is the standard GPT-2 training practice.

---

## Code Examples

```python
# Minimal batched multi-head attention (nanoGPT style)
import torch
import torch.nn as nn
from torch.nn import functional as F

n_embd     = 384
n_head     = 6
block_size = 256
dropout    = 0.0
hs         = n_embd // n_head   # 64

class BatchedMHA(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.register_buffer("tril",
            torch.tril(torch.ones(block_size, block_size))
            .view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.shape                                  # C = n_embd = 384
        q, k, v = self.c_attn(x).split(n_embd, dim=2)
        # Each: [B, T, n_embd]

        k = k.view(B, T, n_head, hs).transpose(1, 2)      # [B, 6, T, 64]
        q = q.view(B, T, n_head, hs).transpose(1, 2)      # [B, 6, T, 64]
        v = v.view(B, T, n_head, hs).transpose(1, 2)      # [B, 6, T, 64]

        att = (q @ k.transpose(-2, -1)) * hs**-0.5        # [B, 6, T, T]
        att = att.masked_fill(self.tril[:,:,:T,:T]==0, float("-inf"))
        att = F.softmax(att, dim=-1)

        y = att @ v                                        # [B, 6, T, 64]
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # [B, T, 384]
        return self.c_proj(y)                              # [B, T, 384]

# Test
B, T = 2, 16
x = torch.randn(B, T, n_embd)
mha = BatchedMHA()
out = mha(x)
print(out.shape)   # [2, 16, 384]
```

---

## Mermaid Diagrams

### Batched multi-head attention tensor flow

```mermaid
flowchart TD
    X["x: [B, T, C]\nC = n_embd"] --> CATTN["c_attn: Linear(C, 3C)\n[B, T, 3C]"]
    CATTN --> SPLIT["split(C, dim=2)"]
    SPLIT --> Q["q: [B, T, C]"]
    SPLIT --> K["k: [B, T, C]"]
    SPLIT --> V["v: [B, T, C]"]

    Q --> RQ["view + transpose\n[B, n_head, T, hs]"]
    K --> RK["view + transpose\n[B, n_head, T, hs]"]
    V --> RV["view + transpose\n[B, n_head, T, hs]"]

    RQ & RK --> ATT["q @ k.T * scale\n[B, n_head, T, T]"]
    ATT --> MASK["masked_fill + softmax\n[B, n_head, T, T]"]
    MASK & RV --> Y["att @ v\n[B, n_head, T, hs]"]
    Y --> REASSEMBLE["transpose + view\n[B, T, n_embd]"]
    REASSEMBLE --> PROJ["c_proj: Linear(C, C)\n[B, T, n_embd]"]
```

---

## Debugging Notes

- **`.view()` fails on non-contiguous tensor**: after `y.transpose(1, 2)`, call `.contiguous()` before `.view()`. Without it: `RuntimeError: view size is not compatible with input tensor's size and stride`.
- **Wrong split dimension**: `c_attn(x).split(n_embd, dim=2)` — must split along dim=2 (the channel dimension). Using `dim=1` (time) would split the sequence into three parts, which is wrong.
- **Mask broadcast shape**: the `tril` buffer in nanoGPT has shape `[1, 1, block_size, block_size]`. The `[1, 1]` allows broadcasting over both B and n_head when applying `masked_fill`. If the shape is `[block_size, block_size]`, you need to unsqueeze before masked_fill.
- **`hs` vs `C` in scaling**: use `hs = C // n_head` for the scaling factor, not `C`. In batched attention, `C = n_embd` is not the head dimension — `hs = n_embd // n_head` is.

---

## Practical Takeaways

1. nanoGPT's batched multi-head attention is mathematically identical to the lecture's `nn.ModuleList` approach but more GPU-efficient.
2. The key reshape: `[B, T, n_embd] → [B, T, n_head, hs] → [B, n_head, T, hs]`. This exposes the head dimension for batched attention computation.
3. After attention, the inverse reshape: `[B, n_head, T, hs] → [B, T, n_head, hs] → [B, T, n_embd]`. The `.contiguous()` call is required before `.view()`.
4. Combining Q, K, V into a single `nn.Linear(n_embd, 3*n_embd)` reduces the number of matrix multiplies from 3 to 1 (3× fewer kernel launches).
5. nanoGPT's `model.py` is directly readable after this lecture. The architecture is the same; only the attention implementation differs in efficiency.

---

## Further Work

- Rewrite the lecture's `Head` and `MultiHeadAttention` classes using the nanoGPT batched approach. Verify with `torch.allclose` that they give identical results.
- Profile the list-of-heads approach vs. the batched approach for `B=64, T=256, n_head=6, n_embd=384` on GPU. What speedup does the batched approach give?
- Read the nanoGPT `train.py` and understand the learning rate scheduler. How does cosine decay with warmup differ from a constant learning rate?
- Implement `F.scaled_dot_product_attention` (Flash Attention) as a drop-in replacement for the manual `q @ k.T → softmax → @ v` computation. How does it affect memory usage for `T=1024`?
