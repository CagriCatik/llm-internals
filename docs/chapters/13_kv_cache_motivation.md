# Chapter 13: Motivation for KV Caches

---

## Purpose

This chapter explains why KV caches exist and how they work at the mechanism level.
The motivation is practical: without a KV cache, autoregressive generation requires
recomputing all previous token representations at every step, which scales quadratically
with sequence length. With a KV cache, the cost of each step is constant in the
attention computation (linear in sequence length only for the KV lookup).

---

## Core Concepts

### The autoregressive generation problem without KV cache

In standard autoregressive generation, to predict token N, the model needs to attend
to all tokens 0 through N-1. Naively, at each step you would:

1. Feed the full sequence (tokens 0 to N) into the model.
2. Compute attention over all N tokens at every layer.
3. Extract the logits at position N.
4. Sample token N+1.
5. Repeat from step 1 with sequence length N+1.

The attention computation at each step is O(N²) in time and O(N) in memory for the
intermediate Q, K, V tensors. For N=128K tokens, recomputing from scratch at every
step is prohibitively expensive.

### The KV cache solution

The key insight: in autoregressive (causal) generation, the keys and values for
positions 0 through N-1 are identical at every subsequent step. The attention mask
ensures that each token only attends to itself and prior tokens — the representation
of prior tokens never changes once they have been processed.

Therefore:
- Compute K and V for tokens 0 through N-1 once.
- Store them in the KV cache (one K tensor and one V tensor per layer).
- For each new token N:
  - Compute only the Q, K, V for token N.
  - Append the new K and V to the cache.
  - Compute attention using the new Q against all cached K, V.
  - No recomputation of prior K, V.

This reduces the per-step cost from O(N²) to O(N) for the KV lookup, and eliminates
the O(N) tensor computations for prior tokens at each step.

### KV cache vs computation trade-off

The trade-off is memory for compute:
- **Without KV cache**: O(N²) computation per step, O(1) extra memory (just the current
  sequence).
- **With KV cache**: O(N) computation per step (attention over cached K, V), O(N)
  extra memory (the cache itself grows with sequence length).

For inference, the memory cost is acceptable because you typically have more memory
than you need for individual steps. For very long sequences (128K+ tokens), the KV
cache becomes the limiting factor, which is exactly why the architecture trends in
Chapter 12 focus on reducing it.

### Structure of the KV cache

The KV cache is a set of tensors, one per layer:

```
KV cache = {
    layer_0: (K_tensor, V_tensor),  # K: [batch, n_kv_heads, seq_len, head_dim]
    layer_1: (K_tensor, V_tensor),  # V: [batch, n_kv_heads, seq_len, head_dim]
    ...
    layer_N: (K_tensor, V_tensor),
}
```

At each generation step, `seq_len` grows by 1. The memory footprint grows linearly.

---

## Technical Background

### Prefill vs decode phases

LLM inference has two phases:

1. **Prefill phase**: Process the entire input prompt in a single forward pass. This
   is compute-intensive (all token representations computed simultaneously in parallel).
   This fills the KV cache with keys and values for all prompt tokens.

2. **Decode phase**: Generate tokens one at a time. Each step:
   - Runs the model on just the new token (batch size = 1 in the sequence dimension).
   - Looks up the cached K and V from prior steps.
   - Appends the new K and V to the cache.

The prefill phase is fast because the GPU can parallelize over all sequence positions.
The decode phase is slow per token because each step processes a single position,
making the GPU underutilized (compute-bound for prefill, memory-bandwidth-bound for
decode).

This memory-bandwidth bottleneck in the decode phase is another motivation for KV
cache reduction — smaller caches mean less data to load from GPU memory per step.

### Attention mechanism internals

Inside a single attention head during the decode phase:

```
Q_new = x_new @ W_Q   # [1, head_dim] — new token's query
K_new = x_new @ W_K   # [1, head_dim] — new token's key
V_new = x_new @ W_V   # [1, head_dim] — new token's value

# Append to cache
K_cache = cat([K_cache, K_new], dim=-2)  # [seq_len+1, head_dim]
V_cache = cat([V_cache, V_new], dim=-2)  # [seq_len+1, head_dim]

# Compute attention
scores = Q_new @ K_cache.T / sqrt(head_dim)  # [1, seq_len+1]
weights = softmax(scores, dim=-1)             # [1, seq_len+1]
output = weights @ V_cache                    # [1, head_dim]
```

The new token attends to all prior tokens (the full KV cache) plus itself.

---

## Code Walkthrough

The chapter does not include a code file. Below is a minimal KV cache implementation.

### Minimal KV cache in Python

```python
import torch
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class KVCacheLayer:
    """KV cache for a single transformer layer."""
    k: Optional[torch.Tensor] = None  # [batch, n_kv_heads, seq_len, head_dim]
    v: Optional[torch.Tensor] = None  # [batch, n_kv_heads, seq_len, head_dim]

    def update(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Append new keys and values, return full cached tensors.
        
        Args:
            k_new: [batch, n_kv_heads, 1, head_dim]
            v_new: [batch, n_kv_heads, 1, head_dim]
        
        Returns:
            k_full: [batch, n_kv_heads, seq_len+1, head_dim]
            v_full: [batch, n_kv_heads, seq_len+1, head_dim]
        """
        if self.k is None:
            self.k = k_new
            self.v = v_new
        else:
            self.k = torch.cat([self.k, k_new], dim=2)
            self.v = torch.cat([self.v, v_new], dim=2)
        return self.k, self.v

    @property
    def seq_len(self) -> int:
        return 0 if self.k is None else self.k.shape[2]


class KVCache:
    """KV cache for all transformer layers."""
    
    def __init__(self, num_layers: int):
        self.layers = [KVCacheLayer() for _ in range(num_layers)]
    
    def update(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.layers[layer_idx].update(k_new, v_new)
    
    @property
    def current_seq_len(self) -> int:
        return self.layers[0].seq_len


def attention_with_cache(
    query: torch.Tensor,    # [batch, n_heads, 1, head_dim]
    key_new: torch.Tensor,  # [batch, n_kv_heads, 1, head_dim]
    val_new: torch.Tensor,  # [batch, n_kv_heads, 1, head_dim]
    cache: KVCacheLayer,
    scale: float,
) -> torch.Tensor:
    """
    Single-head attention with KV cache. During decode, query has seq_len=1.
    """
    # Update cache and get full K, V
    key_full, val_full = cache.update(key_new, val_new)
    # key_full: [batch, n_kv_heads, cache_len, head_dim]
    
    # For GQA: repeat K and V to match number of Q heads
    # (omitted here for simplicity)
    
    # Attention: Q @ K^T / sqrt(head_dim)
    # query: [batch, n_heads, 1, head_dim]
    # key_full.transpose(-2, -1): [batch, n_kv_heads, head_dim, cache_len]
    scores = torch.matmul(query, key_full.transpose(-2, -1)) * scale
    # scores: [batch, n_heads, 1, cache_len]
    
    weights = torch.softmax(scores, dim=-1)
    
    # Output: weights @ V
    output = torch.matmul(weights, val_full)
    # output: [batch, n_heads, 1, head_dim]
    
    return output
```

### Autoregressive generation loop with KV cache

```python
def generate_with_cache(
    model,
    input_ids: torch.Tensor,  # [1, prompt_len]
    max_new_tokens: int = 100,
) -> torch.Tensor:
    """Autoregressive generation with KV cache."""
    
    # Prefill: process prompt, fill cache
    cache = KVCache(num_layers=model.config.num_hidden_layers)
    with torch.no_grad():
        logits = model.forward(input_ids, cache=cache)
        # logits: [1, prompt_len, vocab_size]
        # After prefill, cache.current_seq_len == prompt_len
    
    # Decode: generate tokens one at a time
    generated = input_ids.clone()
    
    for step in range(max_new_tokens):
        # Get logits for the last position
        last_token_logits = logits[:, -1, :]  # [1, vocab_size]
        
        # Sample next token (greedy)
        next_token = last_token_logits.argmax(dim=-1, keepdim=True)  # [1, 1]
        generated = torch.cat([generated, next_token], dim=1)
        
        # Run model on just the new token (cache handles prior tokens)
        position_ids = torch.tensor([[cache.current_seq_len]])
        with torch.no_grad():
            logits = model.forward(next_token, cache=cache, position_ids=position_ids)
            # logits: [1, 1, vocab_size]
        
        if next_token.item() == model.config.eos_token_id:
            break
    
    return generated
```

---

## Implementation Details

### Tensor shapes in the KV cache

| Tensor | Shape | Notes |
|--------|-------|-------|
| K cache (single layer) | `[batch, n_kv_heads, seq_len, head_dim]` | Grows by 1 in dim 2 each step |
| V cache (single layer) | `[batch, n_kv_heads, seq_len, head_dim]` | Same |
| K cache (all layers) | N tensors of above shape | N = num_hidden_layers |
| Memory per token | `2 × N × n_kv_heads × head_dim × dtype_bytes` | For both K and V |

For Llama 3.1 8B (N=32, n_kv_heads=8, head_dim=128, float16):
```
Memory per token = 2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KB
At 128K tokens: 128 KB × 131,072 = 16 GB
```

### Position IDs during decode

During decode, the model receives a single token at position `current_seq_len`. The
position ID must be passed explicitly so RoPE computes the correct rotation:

```python
position_ids = torch.tensor([[cache.current_seq_len]])  # [1, 1]
```

Forgetting position IDs causes RoPE to treat every decode step as if it's position 0,
which produces wrong attention scores and breaks generation.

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
    Tokenizer->>Model: Prompt token IDs [1, prompt_len]
    Note over Model,KVCache: Prefill phase
    Model->>KVCache: Store K,V for all prompt tokens
    Model->>Sampler: Logits for last position [1, vocab_size]
    Sampler-->>Model: Selected token ID

    loop Decode phase (each new token)
        Model->>KVCache: Compute K,V for new token
        KVCache-->>Model: Full K,V cache (all prior + new)
        Note over Model: Attention over full cache
        Model->>Sampler: Next-token logits [1, vocab_size]
        Sampler-->>Model: Selected token ID
    end

    Model->>User: Generated token sequence
```

### Memory growth with and without KV cache

```mermaid
flowchart LR
    subgraph Without KV Cache
        A1["Step 1: process 1 token"] --> A2["Step 2: process 2 tokens"]
        A2 --> A3["Step N: process N tokens"]
        A3 --> ANote["Cost: O(N²) total compute"]
    end

    subgraph With KV Cache
        B1["Prefill: process prompt"] --> B2["Decode step 1: process 1 token + cache lookup"]
        B2 --> B3["Decode step N: process 1 token + cache lookup"]
        B3 --> BNote["Cost: O(N) total compute, O(N) memory"]
    end
```

---

## Debugging Notes

**Problem:** Generation produces wrong outputs when using KV cache.
- The most common cause: position IDs are wrong. Every decode step must pass the
  correct position (i.e., the current cache length), not 0.

**Problem:** KV cache grows indefinitely in a long conversation.
- For dialogue systems, implement cache eviction: truncate old cache entries when
  the sequence exceeds the model's `max_position_embeddings`.

**Problem:** GQA with KV cache — attention shape mismatch.
- When `n_kv_heads < n_heads`, the cached K and V have shape
  `[batch, n_kv_heads, seq_len, head_dim]` but Q has shape
  `[batch, n_heads, 1, head_dim]`. Before computing attention, repeat K and V:
  ```python
  repeat_factor = n_heads // n_kv_heads
  key_full = key_full.repeat_interleave(repeat_factor, dim=1)
  val_full = val_full.repeat_interleave(repeat_factor, dim=1)
  ```

**Problem:** `torch.cat` is slow for cache updates at each step.
- For production code, pre-allocate a fixed-size cache tensor and index into it:
  ```python
  # Pre-allocate
  k_cache = torch.zeros(batch, n_kv_heads, max_seq_len, head_dim)
  # Update
  k_cache[:, :, step, :] = k_new.squeeze(2)
  # Use
  k_full = k_cache[:, :, :step+1, :]
  ```

---

## Comparison With Hugging Face Transformers

`transformers` handles KV caching through the `DynamicCache` class (or older
tuple-based past key values):

```python
from transformers import DynamicCache

# Automatic KV cache via generate()
outputs = model.generate(
    input_ids,
    max_new_tokens=100,
    use_cache=True,  # default True
)

# Manual KV cache access
cache = DynamicCache()
with torch.no_grad():
    out = model(input_ids, past_key_values=cache, use_cache=True)
    cache = out.past_key_values  # DynamicCache object, updated in-place

# Inspect cache
layer_0_keys = cache[0][0]  # [batch, n_kv_heads, seq_len, head_dim]
print(f"Cache length: {cache.get_seq_length()}")
```

The from-scratch implementation's `KVCache` class above is functionally equivalent to
`DynamicCache`. transformers adds features like:
- Quantized cache (e.g., `QuantoQuantizedCache`).
- Sliding window cache (evicts old entries for SWA layers).
- Static cache (pre-allocated, avoids cat overhead).

---

## Practical Takeaways

- The KV cache stores K and V tensors per layer, per step, avoiding recomputation.
- The KV cache grows linearly with sequence length.
- Position IDs must be passed correctly during decode; this is the most common
  KV cache bug.
- For GQA, cached K and V must be expanded (repeated) to match the number of Q heads
  before computing attention.
- KV cache memory dominates GPU usage at long contexts (128K+ tokens).
- The architecture trends in Chapter 12 exist specifically to reduce this memory cost.

---

## Further Work

- Implement a from-scratch generation loop with a KV cache and verify it produces the
  same output as `model.generate()` with `use_cache=True`.
- Profile memory usage during inference with and without the KV cache using
  `torch.cuda.memory_allocated()`.
- Implement a sliding-window KV cache that evicts old entries for SWA layers.
- Implement GQA key/value head expansion in the attention function.
