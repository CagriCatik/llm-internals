# Chapter 14: Grouped-Query Attention (GQA)

---

## Purpose

This chapter explains Grouped-Query Attention (GQA), the most widely adopted KV cache
reduction technique in modern LLMs. GQA reduces the number of K and V heads below the
number of Q heads by sharing KV pairs across groups of query heads, directly reducing
KV cache memory proportionally.

---

## Core Concepts

### The insight behind GQA

In standard Multi-Head Attention (MHA), each query head has its own dedicated key head
and value head:

```
Q heads: [Q1, Q2, Q3, Q4]
K heads: [K1, K2, K3, K4]
V heads: [V1, V2, V3, V4]
```

GQA relaxes this one-to-one correspondence. Multiple query heads share the same key
and value head:

```
Q heads: [Q1, Q2, Q3, Q4]    (4 query heads)
K heads: [K1, K2]             (2 KV heads, shared)
V heads: [V1, V2]             (2 KV heads, shared)

Mapping: Q1, Q2 → K1, V1
         Q3, Q4 → K2, V2
```

In this example, there are 2 KV groups (GQA groups). The KV cache stores only 2 K
tensors and 2 V tensors per layer instead of 4, halving the cache size.

### Relationship to Multi-Query Attention (MQA)

Multi-Query Attention (MQA, Shazeer 2019) is the extreme case where all query heads
share a single K and V head (1 KV group). GQA generalizes this:

- MHA: `num_kv_heads = num_heads` (no sharing)
- GQA: `1 < num_kv_heads < num_heads` (partial sharing)
- MQA: `num_kv_heads = 1` (maximum sharing)

GQA with `num_kv_heads = 1` equals MQA. GQA with `num_kv_heads = num_heads` equals MHA.

### Historical adoption

- Introduced in the paper "GQA: Training Generalized Multi-Query Transformer Models
  from Multi-Head Checkpoints" (Ainslie et al., 2023).
- First used in production in Llama 2 70B (not in the 7B and 13B variants).
- Now standard across the board: Llama 3 (all sizes), Qwen 3, Gemma 4, Sarwa (a large
  Indian model mentioned by the speaker).

### KV cache reduction numbers

The speaker provides concrete numbers for a specific model configuration:

| Configuration | KV cache at 128K tokens |
|---|---|
| MHA (standard) | ~52 GB |
| GQA (4 KV groups) | ~13 GB |

The reduction ratio equals `num_kv_heads / num_heads`. With 8 query heads and 2 KV
heads: 4× reduction. With 8 query heads and 1 KV head: 8× reduction.

### The quality-efficiency trade-off

GQA is an approximation. Each query head attending to the same K and V as another
query head in its group loses some expressiveness compared to dedicated KV heads.
The speaker notes:

> "The downside is it can affect the quality of the responses a little bit. Usually
> it's not too bad if we choose a reasonable size, but it has some quality cost."

In practice, modern models choose GQA ratios (e.g., 4:1, 8:1) where the quality
impact is negligible for most tasks.

---

## Technical Background

### Mathematical formulation

In standard MHA for head h:
```
Q_h = x @ W_Q_h    # [T, head_dim]
K_h = x @ W_K_h    # [T, head_dim]
V_h = x @ W_V_h    # [T, head_dim]
out_h = softmax(Q_h @ K_h^T / sqrt(head_dim)) @ V_h
```

In GQA, query head h is in KV group g(h):
```
Q_h = x @ W_Q_h          # [T, head_dim]
K_g = x @ W_K_{g(h)}     # [T, head_dim] — shared within group
V_g = x @ W_V_{g(h)}     # [T, head_dim] — shared within group
out_h = softmax(Q_h @ K_g^T / sqrt(head_dim)) @ V_g
```

### Weight matrix sizes in GQA

| Matrix | MHA shape | GQA shape | Notes |
|--------|-----------|-----------|-------|
| W_Q | `[d_model, n_heads * head_dim]` | `[d_model, n_heads * head_dim]` | Same |
| W_K | `[d_model, n_heads * head_dim]` | `[d_model, n_kv_heads * head_dim]` | Reduced |
| W_V | `[d_model, n_heads * head_dim]` | `[d_model, n_kv_heads * head_dim]` | Reduced |
| W_O | `[n_heads * head_dim, d_model]` | `[n_heads * head_dim, d_model]` | Same |

For Llama 3.1 8B: `n_heads=32`, `n_kv_heads=8`, `head_dim=128`, `d_model=4096`:
- W_Q: `[4096, 4096]`
- W_K: `[4096, 1024]` (8 × 128)
- W_V: `[4096, 1024]` (8 × 128)

### The group expansion step in attention

Before computing attention scores, the K and V tensors must be expanded to match
the number of query heads. This is done by repeating each KV head `n_heads // n_kv_heads`
times:

```python
# k: [batch, n_kv_heads, seq_len, head_dim]
# q: [batch, n_heads, seq_len, head_dim]
n_rep = n_heads // n_kv_heads  # repeat factor, e.g., 4 for 8 Q heads, 2 KV heads

# Expand K and V to match Q
k_expanded = k.repeat_interleave(n_rep, dim=1)  # [batch, n_heads, seq_len, head_dim]
v_expanded = v.repeat_interleave(n_rep, dim=1)  # [batch, n_heads, seq_len, head_dim]

# Now standard attention computation
scores = torch.matmul(q, k_expanded.transpose(-2, -1)) / math.sqrt(head_dim)
```

Note: `repeat_interleave` interleaves the repetitions. K heads 0, 1 expand to
K heads 0, 0, 0, 0, 1, 1, 1, 1 for 4× repetition. This ensures query group 0
(Q heads 0, 1, 2, 3) all use K head 0, and query group 1 (Q heads 4, 5, 6, 7)
use K head 1.

---

## Code Walkthrough

No code file is provided in the chapter transcript. The chapter is conceptual with
diagram-based illustration.

### GQA attention implementation

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class GroupedQueryAttention(nn.Module):
    """
    Grouped-Query Attention (GQA).
    
    Args:
        d_model: Model hidden dimension.
        n_heads: Number of query heads.
        n_kv_heads: Number of KV heads (must divide n_heads evenly).
        head_dim: Dimension per head. Default: d_model // n_heads.
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int = None,
    ):
        super().__init__()
        assert n_heads % n_kv_heads == 0, (
            f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
        )
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads  # repeat factor per KV head
        self.head_dim = head_dim or (d_model // n_heads)
        self.scale = self.head_dim ** -0.5
        
        # Q projection: full n_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        # K, V projections: reduced n_kv_heads
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        # Output projection: full n_heads
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
    
    def forward(
        self,
        x: torch.Tensor,                  # [B, T, d_model]
        mask: torch.Tensor = None,        # [B, 1, T, T] or None
        past_kv: tuple = None,            # (K, V) from cache, each [B, n_kv_heads, S, head_dim]
    ) -> tuple[torch.Tensor, tuple]:
        B, T, _ = x.shape
        
        # Project queries
        q = self.q_proj(x)  # [B, T, n_heads * head_dim]
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # q: [B, n_heads, T, head_dim]
        
        # Project keys and values
        k = self.k_proj(x)  # [B, T, n_kv_heads * head_dim]
        v = self.v_proj(x)  # [B, T, n_kv_heads * head_dim]
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        # k, v: [B, n_kv_heads, T, head_dim]
        
        # Append to KV cache if provided
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v)
        
        # Expand K and V to match number of Q heads
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)  # [B, n_heads, S, head_dim]
            v = v.repeat_interleave(self.n_rep, dim=1)  # [B, n_heads, S, head_dim]
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        # scores: [B, n_heads, T, S]
        
        if mask is not None:
            scores = scores + mask  # additive mask (0 for attend, -inf for mask)
        
        weights = F.softmax(scores, dim=-1)
        output = torch.matmul(weights, v)  # [B, n_heads, T, head_dim]
        
        # Reshape and project
        output = output.transpose(1, 2).contiguous().view(B, T, -1)
        output = self.o_proj(output)
        
        return output, new_kv
```

---

## Implementation Details

### Parameter count comparison

For `d_model=4096, n_heads=32, n_kv_heads=8, head_dim=128`:

| Module | MHA params | GQA params |
|--------|-----------|-----------|
| Q projection | 4096 × 4096 = 16.8M | 4096 × 4096 = 16.8M |
| K projection | 4096 × 4096 = 16.8M | 4096 × 1024 = 4.2M |
| V projection | 4096 × 4096 = 16.8M | 4096 × 1024 = 4.2M |
| O projection | 4096 × 4096 = 16.8M | 4096 × 4096 = 16.8M |
| Total | 67.1M | 42.0M |

GQA also reduces the weight parameter count, which is a secondary benefit.

### Config.json identification of GQA

```json
{
    "num_attention_heads": 32,
    "num_key_value_heads": 8
}
```

When `num_key_value_heads < num_attention_heads`, the model uses GQA. The ratio is
`num_attention_heads / num_key_value_heads = 32 / 8 = 4`: each KV head is shared by
4 query heads.

### Choosing the GQA ratio

The speaker notes this is a hyperparameter. The speaker's guidance:
- More groups (e.g., 8:1) → smaller KV cache, slightly worse quality.
- Fewer groups (e.g., 2:1) → larger KV cache, closer to MHA quality.
- GQA can be "too small" — sharing too aggressively hurts model quality.
- For small models, GQA may not be necessary; for large models (100B+), GQA (or MLA)
  is essentially required to make long contexts feasible.

---

## Mermaid Diagrams

### Multi-Head Attention vs Grouped-Query Attention

```mermaid
flowchart TD
    subgraph MHA - Multi-Head Attention
        Q1MHA[Q Head 1] --> K1MHA[K Head 1]
        Q2MHA[Q Head 2] --> K2MHA[K Head 2]
        Q3MHA[Q Head 3] --> K3MHA[K Head 3]
        Q4MHA[Q Head 4] --> K4MHA[K Head 4]
    end
    
    subgraph GQA - Grouped-Query Attention with 2 KV groups
        Q1GQA[Q Head 1] --> KV1[KV Group 1]
        Q2GQA[Q Head 2] --> KV1
        Q3GQA[Q Head 3] --> KV2[KV Group 2]
        Q4GQA[Q Head 4] --> KV2
    end
    
    subgraph MQA - Multi-Query Attention - extreme GQA
        Q1MQA[Q Head 1] --> KV[Single KV]
        Q2MQA[Q Head 2] --> KV
        Q3MQA[Q Head 3] --> KV
        Q4MQA[Q Head 4] --> KV
    end
```

---

## Debugging Notes

**Problem:** `RuntimeError: Expected size ... to be divisible by ...` in GQA expansion.
- Check that `n_heads % n_kv_heads == 0`. The number of query heads must be an integer
  multiple of the number of KV heads.

**Problem:** Wrong weight loading for K and V projections.
- The K projection weight shape is `[n_kv_heads * head_dim, d_model]`, not
  `[n_heads * head_dim, d_model]`. If you initialized with the wrong shape, loading
  pre-trained weights will fail.

**Problem:** Layer comparison shows K or V projection mismatch.
- Check if you are using `n_kv_heads` for K and V projections and `n_heads` for Q
  and O projections. A common mistake is using `n_heads` everywhere.

**Problem:** Attention output is wrong despite Q, K, V projections being correct.
- Check the `repeat_interleave` step. Forgetting to expand K and V to match Q means
  attention is computed between a `[B, n_heads, T, head_dim]` Q and a
  `[B, n_kv_heads, T, head_dim]` K, which either raises a shape error or produces
  wrong results if accidentally broadcasting.

---

## Comparison With Hugging Face Transformers

In transformers, GQA is configured entirely via `num_key_value_heads` in the config.
The implementation automatically handles the expansion:

```python
# From a GQA model's attention code in transformers
# (simplified from modeling_llama.py)
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

# Usage in forward:
key_states = repeat_kv(key_states, self.num_key_value_groups)
value_states = repeat_kv(value_states, self.num_key_value_groups)
```

The transformers `repeat_kv` uses `expand` + `reshape` instead of `repeat_interleave`,
which avoids creating new memory (the expand is a view). For production code, prefer
the transformers approach to avoid the memory allocation.

---

## Practical Takeaways

- GQA reduces KV cache size by a factor of `num_heads / num_kv_heads`.
- The number of KV heads must evenly divide the number of query heads.
- K and V projection weight shapes are `[d_model, n_kv_heads * head_dim]`.
- Before computing attention, expand K and V from n_kv_heads to n_heads.
- Use `repeat_interleave(n_rep, dim=1)` (or `expand` + `reshape` for better memory
  efficiency).
- GQA is essentially the standard for any model requiring 8K+ context length as of 2025.

---

## Further Work

- Implement GQA from scratch and compare with transformers layer by layer.
- Measure the actual KV cache memory before and after switching from MHA to GQA
  in a small model.
- Experiment with different GQA ratios (2:1, 4:1, 8:1) on a toy language modeling
  task and compare perplexity.
- Read the original GQA paper: "GQA: Training Generalized Multi-Query Transformer
  Models from Multi-Head Checkpoints" (Ainslie et al., 2023, arXiv:2305.13245).
