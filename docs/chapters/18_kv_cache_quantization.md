# Chapter 18: KV Cache Quantization

---

## Purpose

This chapter describes KV cache quantization as a complementary technique to the
structural attention modifications in the previous chapters. Instead of changing
which tokens are cached or how many KV heads exist, quantization reduces the memory
footprint of the cache entries themselves by storing them in lower-precision formats.

---

## Core Concepts

### The motivation: MiniMax-Text-01

The speaker introduces the KV cache quantization trend through the MiniMax-Text-01
model, noting it was so impactful that it reportedly affected the stock prices of
memory chip suppliers. The model achieved major efficiency gains specifically through
aggressive KV cache quantization.

### What quantization means for the KV cache

Standard LLM inference stores K and V tensors in float16 (2 bytes per element). KV
cache quantization compresses these tensors to lower-precision representations:

- **int8**: 1 byte per element, 2× reduction.
- **int4**: 0.5 bytes per element, 4× reduction.
- **fp8**: 1 byte per element, 2× reduction (with better dynamic range than int8).

The speaker mentions specific compression ratios from MiniMax-Text-01's results:
- From 16-bit representation: down to ~2.5-3.5 bits per element effective.
- This corresponds to roughly a 5× compression of the KV cache.

### How it fits with structural techniques

KV cache quantization is orthogonal to GQA, MLA, and SWA. All four techniques can be
combined:

- GQA: reduces the number of KV heads.
- SWA: caps the sequence length dimension of the cache.
- MLA: compresses K and V into a low-dimensional latent.
- Quantization: reduces the bit-width of whatever is stored.

The total reduction is roughly multiplicative.

---

## Technical Background

### Quantization basics

Quantization maps a floating-point value to a lower-precision representation. For a
float16 tensor quantized to int8:

```
scale = max(abs(x)) / 127       # per-tensor or per-channel scale
x_int8 = round(x / scale)       # [-127, 127]
x_dequant = x_int8 * scale      # approximate reconstruction
```

The quantization error is bounded by `0.5 * scale`. Smaller tensors (fewer elements)
can use per-element quantization but this is expensive. Practical implementations
use per-token, per-channel, or per-group quantization.

### KV cache quantization challenges

KV tensors have different statistical properties than weight tensors:
- K and V are activations (dynamic, input-dependent), not static weights.
- Their distribution changes at every step.
- Per-tensor quantization may be too coarse.
- Per-token or per-head quantization is typically used for KV.

KV cache quantization is done during decode, not during training. The model's weights
remain in their original precision; only the cached K and V tensors are compressed.

### The compression ratios from the chapter

The speaker describes a roughly 5× compression from float16 (16 bits) to an effective
~2.5-3.5 bits per element. This suggests a non-uniform quantization scheme or a
combination of quantization with additional compression (e.g., entropy coding or
learned codebooks).

Standard quantization schemes for reference:
- float16 → int8: 2× reduction.
- float16 → int4: 4× reduction.
- float16 → 2.5 bits effective: approximately 6× reduction (with overhead for scales).

---

## Code Walkthrough

No code file is provided in the chapter transcript.

### Minimal per-token KV quantization

```python
import torch

def quantize_kv_int8(k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize a K or V tensor to int8, per-token.
    
    Args:
        k: [batch, n_heads, seq_len, head_dim] in float16 or float32.
    
    Returns:
        k_q: [batch, n_heads, seq_len, head_dim] in int8.
        scales: [batch, n_heads, seq_len, 1] in float16 — one scale per token.
    """
    # Compute per-token scale (over head_dim dimension)
    scales = k.abs().max(dim=-1, keepdim=True).values / 127.0
    scales = scales.to(torch.float16)
    
    k_q = (k / scales.float()).round().clamp(-127, 127).to(torch.int8)
    return k_q, scales


def dequantize_kv_int8(
    k_q: torch.Tensor,      # [batch, n_heads, seq_len, head_dim] int8
    scales: torch.Tensor,   # [batch, n_heads, seq_len, 1] float16
) -> torch.Tensor:
    """Dequantize int8 K/V back to float16 for attention computation."""
    return k_q.float() * scales.float()


class QuantizedKVCache:
    """KV cache with int8 quantization to reduce memory."""
    
    def __init__(self):
        self.k_q = None    # [batch, n_heads, seq_len, head_dim] int8
        self.v_q = None
        self.k_scales = None  # [batch, n_heads, seq_len, 1] float16
        self.v_scales = None
    
    def update(
        self,
        k_new: torch.Tensor,  # [batch, n_heads, 1, head_dim] float16
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize new K/V, append to cache, return dequantized full K/V."""
        k_new_q, k_new_scales = quantize_kv_int8(k_new)
        v_new_q, v_new_scales = quantize_kv_int8(v_new)
        
        if self.k_q is None:
            self.k_q = k_new_q
            self.v_q = v_new_q
            self.k_scales = k_new_scales
            self.v_scales = v_new_scales
        else:
            self.k_q = torch.cat([self.k_q, k_new_q], dim=2)
            self.v_q = torch.cat([self.v_q, v_new_q], dim=2)
            self.k_scales = torch.cat([self.k_scales, k_new_scales], dim=2)
            self.v_scales = torch.cat([self.v_scales, v_new_scales], dim=2)
        
        # Dequantize for attention (attention must be in float16 or float32)
        k_full = dequantize_kv_int8(self.k_q, self.k_scales).to(torch.float16)
        v_full = dequantize_kv_int8(self.v_q, self.v_scales).to(torch.float16)
        return k_full, v_full
    
    @property
    def memory_bytes(self) -> int:
        if self.k_q is None:
            return 0
        # int8 = 1 byte per element
        kv_bytes = self.k_q.numel() + self.v_q.numel()
        # float16 scales = 2 bytes per element
        scale_bytes = (self.k_scales.numel() + self.v_scales.numel()) * 2
        return kv_bytes + scale_bytes
```

### Memory comparison

```python
def compare_cache_memory(
    n_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
) -> dict:
    """Compare KV cache memory in float16 vs int8."""
    elements = batch_size * n_heads * seq_len * head_dim * 2  # K and V
    
    fp16_bytes = elements * 2  # 2 bytes per float16 element
    # int8 + per-token scales: 1 byte per element + 2 bytes per token per head
    int8_data_bytes = elements * 1
    int8_scale_bytes = batch_size * n_heads * seq_len * 2 * 2  # scales for K and V
    int8_total = int8_data_bytes + int8_scale_bytes
    
    return {
        "float16_GB": fp16_bytes / 1e9,
        "int8_GB": int8_total / 1e9,
        "reduction": fp16_bytes / int8_total,
    }

# Example: Llama 3.1 8B, 8 KV heads, head_dim=128, 128K context
stats = compare_cache_memory(n_heads=8, head_dim=128, seq_len=131072)
print(f"FP16 cache: {stats['float16_GB']:.2f} GB")
print(f"INT8 cache: {stats['int8_GB']:.2f} GB")
print(f"Reduction:  {stats['reduction']:.1f}x")
```

---

## Implementation Details

### Where quantization happens

KV cache quantization happens at two points:
1. **Store**: When new K and V are computed and added to the cache, they are quantized
   before storage.
2. **Load**: When the cached K and V are retrieved for attention computation, they are
   dequantized back to float16 or float32.

The model weights and all other computations remain in the original precision (float16
or bfloat16). Only the KV cache is quantized.

### Precision implications for attention

The attention computation operates on dequantized K and V. The dequantization
introduces a small error (bounded by the quantization granularity). For int8 with
per-token scales, this error is usually small enough to be imperceptible in generation
quality for most use cases.

For very long contexts (> 64K tokens), quantization errors can accumulate. The field
is actively researching this — there is no single best solution as of 2025.

### Transformers support for quantized KV cache

The `transformers` library supports quantized KV caches through the `QuantoQuantizedCache`
and related classes (added in late 2024):

```python
from transformers import QuantoQuantizedCache, QuantizedCacheConfig

cache_config = QuantizedCacheConfig(nbits=4)  # 4-bit quantization
cache = QuantoQuantizedCache(cache_config=cache_config)

outputs = model.generate(
    input_ids,
    past_key_values=cache,
    max_new_tokens=100,
)
```

This is one of the simplest ways to enable KV quantization without modifying the model.

---

## Mermaid Diagrams

### KV cache with and without quantization

```mermaid
flowchart LR
    subgraph Standard FP16 Cache
        K1["K float16: seq_len x head_dim"]
        V1["V float16: seq_len x head_dim"]
        Note1["2 bytes per element"]
    end

    subgraph INT8 Quantized Cache
        K2q["K int8: seq_len x head_dim"]
        K2s["K scales float16: seq_len x 1"]
        V2q["V int8: seq_len x head_dim"]
        V2s["V scales float16: seq_len x 1"]
        Note2["1 byte per element + scale overhead"]
    end

    subgraph Attention Computation
        Deq["Dequantize: k_fp16 = k_int8 * scale"]
        Attn["Attention in float16"]
    end

    K2q --> Deq
    K2s --> Deq
    Deq --> Attn
```

---

## Debugging Notes

**Problem:** Quantized KV cache produces different results from float16 cache.
- This is expected. Quantization introduces quantization error. The key question is
  how large the difference is. For int8 per-token quantization, differences should
  be small (< 1% output tokens different for most prompts).

**Problem:** Quality degrades significantly at long contexts with quantization.
- Per-tensor quantization is too coarse for long contexts. Switch to per-token or
  per-head quantization.
- Alternatively, use int8 instead of int4 for better precision.

**Problem:** `transformers` quantized cache fails with a custom model.
- The `QuantoQuantizedCache` requires `quanto` as an optional dependency.
  Install it: `pip install optimum-quanto`.

**Problem:** Memory is not being saved as expected.
- Check that the cache is actually storing int8 tensors, not float16. PyTorch's
  int8 tensors use 1 byte per element; verify with `.element_size()`.

---

## Comparison With Hugging Face Transformers

transformers supports KV quantization through multiple mechanisms:

1. **QuantoQuantizedCache**: Uses the `quanto` library for quantization.
2. **HQQ-quantized cache**: High-quality quantization with non-uniform quantization.
3. **Custom cache classes**: Inherit from `Cache` and implement `update()`.

The from-scratch implementation above is functionally equivalent to a simple
`QuantoQuantizedCache` using int8 symmetric quantization.

Key difference: transformers handles per-layer cache types automatically. A hybrid
model (some SWA layers, some global layers) uses different cache classes per layer.
A from-scratch implementation must manage this manually.

---

## Practical Takeaways

- KV cache quantization is orthogonal to GQA, MLA, and SWA — they can all be combined.
- int8 per-token quantization is a good starting point: ~2× memory reduction with
  minimal quality impact.
- int4 or lower gives larger reduction but may require more careful per-group/per-head
  quantization to maintain quality.
- MiniMax-Text-01 achieved ~5× effective compression through aggressive quantization.
- Transformers supports `QuantoQuantizedCache` for easy enabling without model changes.
- The quantization error grows with sequence length; for 128K+ contexts, per-token
  or per-head quantization is essential.

---

## Further Work

- Implement the `QuantizedKVCache` class above and benchmark its memory vs float16
  at 8K, 32K, and 128K context lengths.
- Compare generation quality (using perplexity or human eval) between float16, int8,
  and int4 KV caches on a set of test prompts.
- Read the MiniMax-Text-01 technical report for their specific quantization scheme.
- Explore `transformers`' built-in quantized cache options and measure their
  throughput impact on a GPU.
