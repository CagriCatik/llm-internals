# Chapter 15: Multi-Head Latent Attention (MLA)

---

## Purpose

This chapter explains Multi-Head Latent Attention (MLA), introduced in DeepSeek V2.
MLA achieves KV cache reduction through a different mechanism than GQA: instead of
reducing the number of KV heads, it compresses the K and V representations into a
low-dimensional latent vector before caching, and decompresses at attention time.

---

## Core Concepts

### The MLA compression approach

In standard attention (and GQA), the cached K and V have full dimensionality:
```
K_cached: [batch, n_kv_heads, seq_len, head_dim]
V_cached: [batch, n_kv_heads, seq_len, head_dim]
```

MLA introduces a compressed intermediate:
```
c_KV = x @ W_c    # [batch, seq_len, d_c]  — down projection, d_c << n_heads * head_dim
```

The compressed vector `c_KV` is what gets cached. At inference time, K and V are
reconstructed from the cached `c_KV`:
```
K = c_KV @ W_K_up  # up projection to full K
V = c_KV @ W_V_up  # up projection to full V
```

The KV cache stores `c_KV` (shape `[batch, seq_len, d_c]`) instead of separate K and
V tensors.

### KV cache comparison

For a standard 52 GB KV cache example (from the speaker's benchmark):

| Method | KV cache size | Compression |
|--------|--------------|-------------|
| MHA (baseline) | 52 GB | 1× |
| MLA (d_c = 1024) | 13 GB | 4× |
| MLA (d_c = 64) | 0.8 GB | 65× |

The latent dimension `d_c` is a hyperparameter. Smaller `d_c` → smaller cache →
potentially worse quality (less information retained in the compressed representation).

### MLA vs GQA quality comparison

The speaker summarizes the DeepSeek research finding:

> "Based on the earlier DeepSeek papers, at the same compression rate, Multi-Latent
> Attention is usually preserving the model performance a little bit better than
> Grouped-Query Attention."

The intuition: GQA reduces capacity by sharing KV heads (information is compressed
by sharing, not by linear projection). MLA uses a learned low-rank compression, which
can be more information-efficient.

However, MLA is more complex to implement and may require more hyperparameter tuning.

### When to use MLA vs GQA

The speaker provides concrete guidance based on the Sarwa model release (March 2025):

- Sarwa offered both a GQA variant and an MLA variant.
- The smaller model used GQA.
- The larger model used MLA.

Interpretation: for smaller models, GQA is simpler and performs comparably to MLA.
For larger models (100B+ parameters), MLA tends to preserve quality better at the same
memory budget. MLA is also harder to train (requires more hyperparameter tuning).

---

## Technical Background

### Mathematical formulation

MLA's forward pass:

```
# Shared compression of K and V
c_KV = LayerNorm(x @ W_c)          # [B, T, d_c] — down projection

# Reconstruct K from compressed state
K = c_KV @ W_K_up                  # [B, T, n_heads * head_dim]
K = K.view(B, T, n_heads, head_dim) 

# Reconstruct V from compressed state
V = c_KV @ W_V_up                  # [B, T, n_heads * head_dim]
V = V.view(B, T, n_heads, head_dim)

# Query (full projection, no compression for Q)
Q = x @ W_Q                        # [B, T, n_heads * head_dim]
Q = Q.view(B, T, n_heads, head_dim)

# Attention (standard from here)
scores = einsum(Q, K) / sqrt(head_dim)
output = softmax(scores) @ V
```

The cache stores `c_KV` of shape `[B, T, d_c]` instead of separate K and V of
combined shape `[B, T, 2 * n_heads * head_dim]`.

### The decoupled RoPE in MLA

A complication: rotary positional embeddings (RoPE) encode position information into
the K and V tensors. But if K and V are reconstructed from `c_KV` at inference time,
you cannot apply RoPE to the compressed `c_KV` — the up-projection is linear and
position encoding must interact correctly with attention.

DeepSeek V2's solution: **decoupled RoPE**. A separate set of keys (the "nope" keys)
carry the position information explicitly, bypassing the compression. This adds a
small overhead but allows MLA to work correctly with RoPE.

The MLA architecture therefore has:
- Compressed KV state `c_KV` (position-free, cached).
- Separate position-encoded keys `K_rope` (position-sensitive, also cached but small).

This is an implementation detail not visible from config.json that requires reading
the DeepSeek V2 paper and the transformers implementation.

### Weight matrix structure

| Weight | Shape | Role |
|--------|-------|------|
| W_c | `[d_model, d_c]` | Down-project to compressed KV |
| W_K_up | `[d_c, n_heads * head_dim]` | Reconstruct K from cache |
| W_V_up | `[d_c, n_heads * head_dim]` | Reconstruct V from cache |
| W_Q | `[d_model, n_heads * head_dim]` | Query projection (standard) |
| W_O | `[n_heads * head_dim, d_model]` | Output projection (standard) |

---

## Code Walkthrough

No code file is provided in the chapter transcript. Below is a simplified MLA
implementation (without decoupled RoPE, as that adds significant complexity).

### Simplified MLA (conceptual, without decoupled RoPE)

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimplifiedMLA(nn.Module):
    """
    Simplified Multi-Head Latent Attention.
    
    This implementation demonstrates the core compression concept but omits
    the decoupled RoPE required for the full DeepSeek MLA.
    
    Args:
        d_model: Model hidden dimension.
        n_heads: Number of attention heads.
        head_dim: Dimension per head.
        d_c: Compressed KV dimension. Smaller = smaller cache = potentially
             worse quality.
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        d_c: int,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.d_c = d_c
        
        # Query: standard full projection
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        
        # KV compression: down-project input to latent
        self.kv_down = nn.Linear(d_model, d_c, bias=False)
        self.kv_norm = nn.RMSNorm(d_c)  # normalize compressed state
        
        # KV up-projection: reconstruct K and V from latent
        self.k_up = nn.Linear(d_c, n_heads * head_dim, bias=False)
        self.v_up = nn.Linear(d_c, n_heads * head_dim, bias=False)
        
        # Output projection
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)
    
    def forward(
        self,
        x: torch.Tensor,           # [B, T, d_model]
        c_kv_cache: torch.Tensor = None,  # [B, S, d_c] — cached latent
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        
        # Query projection
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # q: [B, n_heads, T, head_dim]
        
        # Compress current input to KV latent
        c_kv_new = self.kv_norm(self.kv_down(x))  # [B, T, d_c]
        
        # Concatenate with cached latent if provided
        if c_kv_cache is not None:
            c_kv_full = torch.cat([c_kv_cache, c_kv_new], dim=1)  # [B, S+T, d_c]
        else:
            c_kv_full = c_kv_new
        # c_kv_full is what gets stored in the KV cache
        
        # Reconstruct K and V from full latent
        S = c_kv_full.shape[1]
        k = self.k_up(c_kv_full).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_up(c_kv_full).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        # k, v: [B, n_heads, S, head_dim]
        
        # Standard attention
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        # scores: [B, n_heads, T, S]
        weights = F.softmax(scores, dim=-1)
        output = torch.matmul(weights, v)  # [B, n_heads, T, head_dim]
        
        # Reshape and output projection
        output = output.transpose(1, 2).contiguous().view(B, T, -1)
        output = self.o_proj(output)
        
        return output, c_kv_full  # return updated latent cache
```

### Cache size computation

```python
def mla_kv_cache_size_bytes(
    d_c: int,
    seq_len: int,
    batch_size: int = 1,
    dtype_bytes: int = 2,  # float16
) -> int:
    """
    KV cache for MLA stores only the compressed latent c_KV.
    One d_c vector per position (per layer).
    """
    # c_KV: [batch, seq_len, d_c]
    return batch_size * seq_len * d_c * dtype_bytes

# Compare with standard MHA
n_heads, head_dim, n_layers = 32, 128, 32  # Llama 3.1 8B scale

def mha_kv_cache_size(seq_len):
    # 2 (K+V) * n_heads * head_dim per layer
    return 2 * n_layers * n_heads * head_dim * seq_len * 2  # float16

def mla_kv_cache_size(seq_len, d_c=1024):
    # d_c per layer
    return n_layers * d_c * seq_len * 2  # float16

for ctx in [8192, 131072]:
    mha = mha_kv_cache_size(ctx) / 1e9
    mla = mla_kv_cache_size(ctx) / 1e9
    print(f"Context {ctx//1024}K: MHA={mha:.1f} GB, MLA={mla:.1f} GB")
```

---

## Implementation Details

### Tensor shapes in MLA

| Tensor | Shape | Stored in KV cache? |
|--------|-------|-------------------|
| Input x | `[B, T, d_model]` | No |
| Q | `[B, n_heads, T, head_dim]` | No |
| c_KV (compressed latent) | `[B, T, d_c]` | **Yes** |
| K (reconstructed) | `[B, n_heads, T, head_dim]` | No (reconstructed at inference) |
| V (reconstructed) | `[B, n_heads, T, head_dim]` | No (reconstructed at inference) |

The key insight: K and V are never stored; only `c_KV` is. At each decode step:
1. Append new `c_kv_new` to the cached `c_kv_full`.
2. Reconstruct full K and V from `c_kv_full` via up-projections.
3. Compute attention using reconstructed K and V.

### Why normalization on the compressed state matters

The speaker describes a normalization applied to `c_KV` after the down-projection
(visible in the DeepSeek V2 architecture). Without normalization, the compressed
latent can have large variance that makes the up-projection numerically unstable.

### The trade-off between d_c and quality

The d_c values mentioned by the speaker with corresponding cache sizes (for a
specific configuration):
- d_c = 1024: ~13 GB
- d_c = 64: ~0.8 GB

At d_c = 64, the compressed representation is extremely compact. Quality impact
depends on the model size and training regime.

---

## Mermaid Diagrams

### MLA architecture

```mermaid
flowchart TD
    X[Input x - shape: B x T x d_model] --> Q["Q = x @ W_Q - full projection"]
    X --> Down["c_KV = Norm(x @ W_down) - down project to d_c"]
    Down --> Cache[KV Cache stores c_KV - shape: B x seq_len x d_c]
    Cache --> KUp["K = c_KV_full @ W_K_up - reconstruct K"]
    Cache --> VUp["V = c_KV_full @ W_V_up - reconstruct V"]
    Q --> Attn["Attention: Q x K^T / sqrt(head_dim)"]
    KUp --> Attn
    VUp --> Attn
    Attn --> Out["Output = softmax(scores) x V"]
    Out --> OProj["o_proj - output projection"]
```

### MLA vs GQA memory comparison

```mermaid
flowchart LR
    subgraph GQA - caches K and V directly
        GQA_K["K cache: B x n_kv_heads x seq_len x head_dim"]
        GQA_V["V cache: B x n_kv_heads x seq_len x head_dim"]
    end

    subgraph MLA - caches compressed latent
        MLA_C["c_KV cache: B x seq_len x d_c (much smaller than K+V)"]
        MLA_C --> MLA_K["K reconstructed at inference: not cached"]
        MLA_C --> MLA_V["V reconstructed at inference: not cached"]
    end
```

---

## Debugging Notes

**Problem:** MLA produces wrong outputs compared to reference.
- The decoupled RoPE is the most common source of bugs in MLA implementations.
  Ensure that the position-encoded keys (K_rope) are applied correctly and the
  compressed latent (c_KV) does not have RoPE applied.

**Problem:** KV cache shape is unexpected.
- MLA caches `c_KV` of shape `[B, seq_len, d_c]`, not `[B, n_heads, seq_len, head_dim]`.
  If you compare against a GQA model's cache shape, they will be different by design.

**Problem:** Memory improvement is less than expected.
- If K and V are being stored in addition to c_KV, you have a bug in the caching
  logic. Only c_KV should be stored.

---

## Comparison With Hugging Face Transformers

MLA was introduced by DeepSeek V2 (2024) and is implemented in transformers under
the DeepSeek model family:

```
transformers/models/deepseek_v2/modeling_deepseek_v2.py
```

The implementation includes the decoupled RoPE, which is the most complex part.
For learning purposes, start with the simplified version above to understand the
compression concept, then graduate to the full transformers implementation.

As of the recording, MLA is used by:
- DeepSeek V2, V3, R1.
- GLM 5.1 (combined with sparse attention).

---

## Practical Takeaways

- MLA compresses K and V into a low-dimensional latent vector before caching.
- Only the latent `c_KV` is stored; K and V are reconstructed at inference time.
- At equivalent compression levels, MLA typically preserves quality better than GQA.
- MLA is more complex to implement than GQA, partly due to decoupled RoPE.
- For smaller models, GQA is preferred (simpler, good quality). For larger models
  (100B+), MLA may offer better quality at the same memory budget.
- The compressed dimension `d_c` is a hyperparameter trading off cache size vs quality.

---

## Further Work

- Read the DeepSeek V2 paper (arXiv:2405.04434) for the full MLA derivation
  and motivation.
- Read the transformers implementation of DeepSeek V2 attention to understand
  the decoupled RoPE in detail.
- Implement the simplified MLA above and verify it produces the correct output
  shapes.
- Compare MLA and GQA perplexity on a small language modeling task at the same
  cache size budget.
