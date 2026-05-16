# KV Cache: Motivation, Lifecycle, and Quantization

**Cross-reference:** Chapters 12, 13, 18

---

## What is a KV Cache?

During autoregressive LLM inference, each token attends to all previous tokens. The
key and value projections of prior tokens must be available at each generation step.
Without a cache, these would need to be recomputed at each step (O(N²) total compute).

The KV cache stores K and V tensors for all past positions, allowing each decode step
to reuse prior computations at O(1) additional cost per position.

---

## Lifecycle

### Prefill phase

The input prompt is processed in a single forward pass (all positions in parallel).
The resulting K and V tensors for all prompt positions are stored in the KV cache.

### Decode phase

For each new token:
1. Compute Q, K, V for the new token only.
2. Append new K and V to the cache.
3. Compute attention using new Q against the full cached K, V.
4. Sample the next token.
5. Repeat.

The cache grows by 1 position per decode step.

---

## Memory Formulas

### Standard MHA KV cache

```
bytes_per_token_per_layer = 2   (K + V)
                          × n_kv_heads
                          × head_dim
                          × dtype_bytes

total_bytes = bytes_per_token_per_layer × n_layers × seq_len × batch_size
```

For Llama 3.1 8B (n_layers=32, n_kv_heads=8, head_dim=128, float16=2 bytes):
```
bytes/token/layer = 2 × 8 × 128 × 2 = 4,096 bytes
total at 128K tokens = 4,096 × 32 × 131,072 × 1 ≈ 16 GB
```

### GQA cache (n_kv_heads < n_heads)

Same formula but with reduced n_kv_heads. At n_kv_heads = 2:
4× smaller than full MHA at n_kv_heads = 8.

### MLA cache

```
bytes_per_token_per_layer = d_c × dtype_bytes
total_bytes = d_c × n_layers × seq_len × batch_size × dtype_bytes
```

For d_c = 1024, n_layers = 60 (DeepSeek scale), float16:
```
total at 128K tokens = 1024 × 60 × 131,072 × 2 ≈ 16 GB
```

Comparable to GQA for similar compression targets.

### SWA cache

```
effective_seq_len = min(seq_len, window_size)
cache_size = bytes_per_token_per_layer × n_layers_swa × window_size
           + bytes_per_token_per_layer × n_layers_global × seq_len
```

For global layers: full seq_len. For SWA layers: only window_size.

---

## KV Cache Quantization

Compresses stored K and V from float16 (2 bytes) to int8 (1 byte) or lower:

| Quantization | Effective bits | Reduction vs float16 |
|---|---|---|
| float16 (baseline) | 16 bits | 1× |
| int8 per-token | ~8.25 bits (with scale) | ~1.9× |
| int4 per-group | ~4.5 bits (with scale) | ~3.5× |
| MiniMax approach | ~2.5-3.5 bits | ~5× |

Quantization introduces bounded error. For int8 per-token:
- `scale = max(abs(k)) / 127` per token.
- `k_q = round(k / scale)` in range `[-127, 127]`.
- Dequantize for attention: `k = k_q * scale`.

---

## KV Cache in transformers

```python
from transformers import DynamicCache, SlidingWindowCache, QuantoQuantizedCache

# Standard growing cache
cache = DynamicCache()
outputs = model(input_ids, past_key_values=cache, use_cache=True)

# Pre-allocated static cache (avoids cat overhead)
from transformers import StaticCache
cache = StaticCache(config=model.config, max_batch_size=1, max_cache_len=4096)

# Quantized cache (requires optimum-quanto)
from transformers import QuantizedCacheConfig
config = QuantizedCacheConfig(nbits=4)
cache = QuantoQuantizedCache(cache_config=config)
```

---

## Mermaid Diagrams

### KV cache lifecycle

```mermaid
sequenceDiagram
    participant User
    participant Tokenizer
    participant Model
    participant KVCache
    participant Sampler

    User->>Tokenizer: Prompt text
    Tokenizer->>Model: Prompt token IDs
    Note over Model,KVCache: Prefill phase
    Model->>KVCache: Store keys and values per layer
    Model->>Sampler: Return next-token logits
    Sampler->>Model: Selected token

    loop Decode phase
        Model->>KVCache: Compute K,V for new token
        KVCache-->>Model: Full cached K,V (all prior + new)
        Model->>Sampler: Return next-token logits
        Sampler->>Model: Selected token
    end
```

### KV cache size comparison at 128K tokens

```mermaid
flowchart LR
    MHA["MHA: 52 GB"] --> GQA["GQA 4 groups: 13 GB (4x reduction)"]
    MHA --> MLA["MLA d_c=1024: 13 GB (4x reduction)"]
    MHA --> SWA["MHA + SWA: 14 GB (window caps growth)"]
    GQA --> GQA_SWA["GQA + SWA: 3.5 GB (additive)"]
    GQA --> GQA_Q["GQA + INT8 quant: 6.5 GB (2x on top)"]
```

---

## Common Bugs

| Bug | Symptom | Fix |
|-----|---------|-----|
| Wrong position IDs during decode | Attention scores are wrong → garbage output | Pass `position_ids = current_seq_len` at each decode step |
| Not evicting SWA cache | Cache exceeds GPU memory | Evict entries beyond window boundary |
| GQA: not expanding K/V before attention | Shape mismatch or wrong scores | `repeat_interleave(n_heads // n_kv_heads, dim=1)` |
| MLA: storing K/V instead of latent | No memory savings | Cache `c_KV`, not K and V |
| Quantization scale per-tensor (too coarse) | Large quality loss at long context | Use per-token or per-head quantization |
