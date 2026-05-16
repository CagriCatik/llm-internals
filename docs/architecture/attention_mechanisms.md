# Attention Mechanisms: GQA, MLA, SWA, and Sparse Attention

**Cross-reference:** Chapters 13, 14, 15, 16, 17

---

## Overview

This document provides a unified technical reference for all four major attention
variants covered in the course. It also covers their combinations and the reasoning
behind selecting one over another.

---

## Standard Multi-Head Attention (MHA)

The baseline. Every query head has a dedicated key and value head.

```
Q: [B, n_heads, T, head_dim]
K: [B, n_heads, T, head_dim]
V: [B, n_heads, T, head_dim]
```

- KV cache: `2 × n_heads × head_dim × seq_len × dtype_bytes` per layer.
- Memory complexity: O(n_heads × seq_len).

---

## Grouped-Query Attention (GQA)

Multiple query heads share one KV head.

```
Q: [B, n_heads, T, head_dim]
K: [B, n_kv_heads, T, head_dim]   n_kv_heads < n_heads
V: [B, n_kv_heads, T, head_dim]
```

KV cache: `2 × n_kv_heads × head_dim × seq_len × dtype_bytes` per layer.

Before attention:
```python
k = k.repeat_interleave(n_heads // n_kv_heads, dim=1)  # expand to n_heads
v = v.repeat_interleave(n_heads // n_kv_heads, dim=1)
```

**Reduction**: KV cache / n (n = n_heads / n_kv_heads).
**Used by**: Llama 3, Qwen 3, Gemma 4, Mistral, Zephyr.

---

## Multi-Head Latent Attention (MLA)

Compresses K and V into a shared low-dimensional latent vector before caching.

```
c_KV: [B, T, d_c]           # cached (d_c << n_heads * head_dim)
K: [B, n_heads, T, head_dim] # reconstructed from c_KV at inference
V: [B, n_heads, T, head_dim] # reconstructed from c_KV at inference
```

- KV cache: `d_c × seq_len × dtype_bytes` per layer.
- Note: decoupled RoPE adds a small additional cache component.
- **Reduction**: Depends on d_c. At d_c = 1024 with n_heads=32, head_dim=128:
  full MHA would be `32 × 128 × 2 = 8192` elements, MLA uses `1024`.
  Reduction ≈ 8×.

**Used by**: DeepSeek V2, V3, R1, GLM 5.1.

---

## Sliding-Window Attention (SWA)

Restricts each token's attention to the nearest W past tokens.

```
Attention mask:
  Position i can attend to: max(0, i-W), ..., i
  Positions 0, ..., max(0, i-W-1) are masked.
```

KV cache for SWA layers: capped at W entries (old entries evicted).
- Cache size: `2 × n_kv_heads × W × head_dim × dtype_bytes` (constant in seq_len).

**Hybrid usage**: SWA layers are always mixed with occasional global (full) attention
layers to prevent permanent information loss.
- **Gemma 3/4**: 5 SWA : 1 global.
- **Mistral 7B**: alternating 1:1.

**Used by**: Mistral, Gemma 2, Gemma 3, Gemma 4, Phi, many others.

---

## Sparse / Selective Attention

Same restriction concept as SWA but the set of past tokens is learned (not fixed by
position). The selection module learns which past positions are most informative
for each token.

- Cache size: similar to SWA (O(k) where k is the selection count).
- More flexible than SWA: can attend to important information far in the past.
- More complex to implement: requires a differentiable selection mechanism.

**Used by**: DeepSeek V3, GLM 5.1.

---

## Comparison Table

| Property | MHA | GQA | MLA | SWA | Sparse |
|----------|-----|-----|-----|-----|--------|
| KV cache size | O(n_heads × seq_len) | O(n_kv_heads × seq_len) | O(d_c × seq_len) | O(n_kv_heads × W) | O(n_kv_heads × k) |
| Additional params | None | Fewer K,V weights | Down + up projections | None | Selection module |
| Implementation complexity | Low | Low | High | Medium | High |
| Long context quality | Best | Good | Good | Risk of info loss | Better than SWA |
| Can combine with others | Yes | Yes | Yes | Yes | Yes |

---

## Combining Techniques

All techniques are orthogonal and can be combined:

| Combination | Used by |
|-------------|---------|
| GQA only | Llama 3.1, Qwen 3, Zephyr |
| SWA + GQA | Gemma 4 |
| SWA + MHA | Mistral 7B (SWA layers), Gemma 2 |
| MLA + Sparse | DeepSeek V3, GLM 5.1 |
| MLA + KV quantization | MiniMax (conceptual) |
| GQA + SWA + KV quantization | Gemma 4 with quantized cache |

---

## Mermaid Diagrams

### Complete attention mechanism taxonomy

```mermaid
flowchart TD
    MHA[Standard MHA - 1 KV per Q head] --> GQA[GQA - shared KV per group]
    MHA --> MQA[MQA - single KV for all Q heads]
    MHA --> MLA[MLA - compressed latent KV]
    MHA --> SWA[SWA - windowed access]
    SWA --> Sparse[Sparse/Selective - learned window]
    GQA --> GQA_SWA[GQA + SWA - most common combo]
    MLA --> MLA_Sparse[MLA + Sparse - DeepSeek V3, GLM 5.1]
```

### Attention weight matrix shapes

```mermaid
flowchart LR
    subgraph MHA attention weights
        MHA_W["[B, n_heads, T, T] - full lower triangle"]
    end

    subgraph GQA attention weights
        GQA_W["[B, n_heads, T, T] - same as MHA after K/V expansion"]
    end

    subgraph SWA attention weights
        SWA_W["[B, n_heads, T, T] - banded, only W non-inf per row"]
    end

    subgraph MLA attention weights
        MLA_W["[B, n_heads, T, T] - same as MHA; compression is in K/V storage"]
    end
```

---

## Implementation Checklist for Each Variant

### GQA
- [ ] `n_kv_heads` < `n_heads`
- [ ] K, V projection shape: `[d_model, n_kv_heads * head_dim]`
- [ ] `repeat_interleave(n_heads // n_kv_heads, dim=1)` before attention
- [ ] KV cache stores `[B, n_kv_heads, seq_len, head_dim]`

### MLA
- [ ] Down-projection weight: `[d_model, d_c]`
- [ ] Up-projection weights: `[d_c, n_heads * head_dim]` (for K and V)
- [ ] KV cache stores compressed latent `[B, seq_len, d_c]`
- [ ] K and V reconstructed at inference time from cached latent
- [ ] Decoupled RoPE handling for positional encodings

### SWA
- [ ] Banded attention mask (causal + window)
- [ ] SWA layers identified by config (e.g., `sliding_window_pattern`)
- [ ] Global layers at periodic intervals (e.g., every 6th layer in Gemma 3)
- [ ] KV cache eviction for entries outside window (optional, for memory efficiency)

### Sparse/Selective
- [ ] Selection module (typically a separate learned module)
- [ ] Differentiable or approximate selection mechanism
- [ ] Mask construction from selected positions
- [ ] KV cache stores only selected entries (optional)

---

## Further Reading

- GQA paper: Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models
  from Multi-Head Checkpoints" (arXiv:2305.13245).
- MLA paper: DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-
  Experts Language Model" (arXiv:2405.04434).
- SWA paper: Jiang et al., "Mistral 7B" (arXiv:2310.06825).
- Sparse attention: DeepSeek-AI, "DeepSeek-V3 Technical Report" (arXiv:2412.19437).
