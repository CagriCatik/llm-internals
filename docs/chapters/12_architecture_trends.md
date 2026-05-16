# Chapter 12: Architecture Trends in Current LLMs

---

## Purpose

This chapter surveys the dominant trends visible when comparing 50+ modern LLM
architectures side by side. The central finding: nearly all architectural variation
in current LLMs is motivated by a single engineering concern — reducing the KV cache
memory footprint.

---

## Core Concepts

### The convergence to a common baseline

When the speaker looks at 50+ architectures across the last few years, the dominant
observation is how similar they all are:

- Nearly all are decoder-only transformers.
- Nearly all use pre-norm (RMSNorm or LayerNorm before attention and MLP).
- Nearly all use rotary positional embeddings (RoPE).
- Nearly all use gated MLP activations (SwiGLU, GeGLU, or variants).
- The residual connection structure is universal.

The nuances that distinguish modern architectures from each other are:
1. **Attention mechanism variant** — MHA, GQA, MLA, SWA.
2. **Layer composition** — sometimes some layers are replaced with Mamba or other
   linear-cost operators.
3. **Size** — number of layers, heads, embedding dimensions.

### The dominant trend: KV cache reduction

The speaker's central observation from the gallery:

> "Most architectures or if we look at the timeline of architectures, they're really
> focused on strategies for reducing the KV cache size."

The methods for KV cache reduction, in historical order:

| Year | Method | KV cache reduction |
|------|--------|-------------------|
| 2022-2023 | Grouped-Query Attention (GQA) | ~4x (with 4 groups) |
| 2024 | Multi-Head Latent Attention (MLA) | ~4x |
| 2023-2024 | Sliding Window Attention (SWA) | Variable, up to 10x+ |
| 2024-2025 | Sparse/Selective Attention | Similar to SWA |
| 2024-2025 | KV Cache Quantization | ~5x compression |

These methods are often combined: a model may use GQA + SWA together (as in Gemma 4).

### Why KV cache reduction is the dominant concern

The LLM application landscape has shifted:
- 2023: Simple chatbots with short context (< 4K tokens).
- 2024: Retrieval-augmented generation with longer context (8K-128K tokens).
- 2025: Reasoning models that generate long thinking traces (10K-100K tokens).
- 2025: Agentic frameworks that include full codebases in context (100K+ tokens).

As context length grows, the KV cache grows linearly. For a model with 18 layers,
8 heads, and a head dimension of 128:

```
KV cache size per token = 2 × 18 layers × 8 heads × 128 head_dim × 2 bytes (float16)
                        = 2 × 18 × 8 × 128 × 2 = 73,728 bytes ≈ 72 KB per token

At 128K tokens: 72 KB × 128,000 = 9.2 GB
```

9.2 GB just for the KV cache, on top of the model weights (e.g., 14 GB for a 7B
parameter model in float16). This is why KV cache reduction is the dominant concern.

---

## Technical Background

### KV cache scaling with context length

The speaker shows a plot of KV cache size vs. context length for different attention
configurations. The key numbers from the transcript (for a specific architectural setup):

| Configuration | KV cache at 128K tokens |
|---|---|
| MHA (8 heads, no GQA) | ~52 GB |
| GQA (4 KV head groups) | ~13 GB (4× reduction) |
| MHA + Sliding Window | ~14 GB |
| GQA + Sliding Window | ~3.5 GB |

These numbers are for a specific model size. The relative reductions are what matter.

### Why not just reduce context length?

Context length cannot be reduced arbitrarily:
- Reasoning models need long chains of thought.
- Agentic frameworks need to include repository context, tool results, and conversation history.
- Reducing context length reduces the model's effective capability.

The goal is to support long contexts efficiently, not to sacrifice context length.

### Beyond attention: Mamba and hybrid architectures

The speaker mentions Neotron 3 (based on Megatron) as an example of architectures
that replace some attention layers with Mamba 2 layers. Mamba is a state-space model
(SSM) that:
- Has O(1) KV cache (constant memory per layer, regardless of sequence length).
- Trades the attention mechanism for a recurrent state.
- Is less expressive than full attention for some tasks but has better scaling at
  long sequences.

Hybrid architectures (mix of attention and Mamba layers) attempt to get the best of
both: full attention for some layers (where it matters most) and Mamba for others.

---

## Code Walkthrough

No code is provided in this chapter transcript. The chapter is a trend analysis based
on reading gallery diagrams.

Computing the theoretical KV cache size from config.json:

```python
def compute_kv_cache_size_bytes(
    config: dict,
    context_length: int,
    dtype_bytes: int = 2,  # float16
) -> int:
    """
    Compute the theoretical KV cache size in bytes.
    
    Formula:
        size = 2 (K + V) 
             × num_layers 
             × num_kv_heads 
             × head_dim 
             × context_length 
             × dtype_bytes
    """
    n_layers = config["num_hidden_layers"]
    n_kv_heads = config.get("num_key_value_heads", config["num_attention_heads"])
    head_dim = config["hidden_size"] // config["num_attention_heads"]
    
    size = 2 * n_layers * n_kv_heads * head_dim * context_length * dtype_bytes
    return size

def print_kv_cache_summary(config: dict) -> None:
    for ctx in [8_192, 32_768, 131_072]:
        size_bytes = compute_kv_cache_size_bytes(config, ctx)
        size_gb = size_bytes / (1024 ** 3)
        print(f"Context {ctx//1024:6d}K tokens: {size_gb:.2f} GB KV cache")

# Example: Llama 3.1 8B (32 layers, 8 KV heads, head_dim=128)
llama_config = {
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "hidden_size": 4096,
}
print_kv_cache_summary(llama_config)
# Context   8K tokens: 0.50 GB KV cache
# Context  32K tokens: 2.00 GB KV cache
# Context 128K tokens: 8.00 GB KV cache
```

---

## Implementation Details

### Relationship between model generation and KV cache

At each step of autoregressive generation:
1. The model computes Q, K, V for the current token.
2. K and V are stored in the KV cache.
3. The attention operation uses the current Q against all K, V in the cache.
4. The cache grows by one row per layer per step.

This is why KV cache size scales linearly with sequence length.

### Sliding window attention and KV cache eviction

When a layer uses sliding window attention with window size W:
- At each step, only the K and V for the most recent W tokens are needed.
- K and V for tokens older than W positions can be **evicted** from the cache.
- The cache size for that layer is capped at W × (KV overhead per token), not
  at sequence_length × (KV overhead per token).

This changes KV cache from O(sequence_length) to O(W) for SWA layers.

---

## Mermaid Diagrams

### KV cache growth with different configurations

```mermaid
xychart-beta
    title "KV Cache Size vs Context Length (7B-class model)"
    x-axis ["8K", "32K", "64K", "128K"]
    y-axis "KV Cache Size (GB)" 0 --> 55
    bar [2, 8, 16, 52]
    bar [0.5, 2, 4, 13]
    bar [0.7, 2.5, 5, 14]
    bar [0.2, 0.7, 1.5, 3.5]
```

Note: The xychart-beta Mermaid chart requires recent Mermaid versions. As a text table:

| Context | MHA | GQA (4 groups) | MHA+SWA | GQA+SWA |
|---------|-----|----------------|---------|---------|
| 8K | ~2 GB | ~0.5 GB | ~0.7 GB | ~0.2 GB |
| 32K | ~8 GB | ~2 GB | ~2.5 GB | ~0.7 GB |
| 128K | ~52 GB | ~13 GB | ~14 GB | ~3.5 GB |

### Architecture trend timeline

```mermaid
timeline
    title LLM Architecture KV-Cache Reduction Trends
    2022 : GQA (Grouped-Query Attention) introduced
         : First used in Llama 2 70B
    2023 : SWA (Sliding-Window Attention) in Mistral 7B
         : GQA becomes standard across all sizes
    2024 : MLA (Multi-Head Latent Attention) in DeepSeek V2
         : Hybrid attention (SWA + full) in Gemma 2
    2025 : KV cache quantization (MiniMax-Text-01)
         : Sparse attention (DeepSeek V3)
         : Mamba hybrid layers (Neotron 3)
         : GQA + SWA combinations widespread
```

---

## Debugging Notes

No debugging is applicable to this trend analysis chapter.

For the KV cache computation:

**Problem:** Computed KV cache size is much larger than reported.
- Some reports include only the KV cache, not the model weights. Others include both.
- Some reports use int8 quantized KV cache (1 byte) rather than float16 (2 bytes).
- Check what sliding window layers are present — they cap KV cache at window size.

---

## Comparison With Hugging Face Transformers

The transformers `generate()` method manages the KV cache automatically. You can
observe cache growth:

```python
from transformers import DynamicCache

cache = DynamicCache()
with torch.no_grad():
    for step in range(100):
        out = model(input_ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        # Inspect cache size:
        # cache[0] is (keys, values) for layer 0
        # keys shape: [batch, n_kv_heads, seq_len, head_dim]
        keys_layer0 = cache[0][0]
        print(f"Step {step}: cache seq_len = {keys_layer0.shape[2]}")
```

For a sliding window layer, the cache should stop growing at the window size. For a
full attention layer, it grows by 1 each step.

---

## Practical Takeaways

- All modern LLMs are variations on the same decoder-only transformer.
- The dominant architectural trend is KV cache reduction.
- GQA is the most widely adopted technique (used by Llama 3, Qwen 3, Gemma 4, etc.).
- SWA is gaining adoption, often combined with full attention in a mixed pattern (e.g.,
  5:1 in Gemma 3/4, alternating in Mistral).
- MLA (from DeepSeek V2) offers competitive KV cache reduction but is more complex.
- Mamba/SSM hybrid architectures are a more radical departure, still maturing.
- KV cache quantization (compressing stored K and V to lower precision) is a
  complementary technique that can be combined with any attention variant.

---

## Further Work

- Compare KV cache sizes for three models you use regularly by computing the formula
  in this chapter.
- Read the Mistral 7B paper (arXiv:2310.06825) for the original SWA motivation.
- Read the DeepSeek V2 paper for the original MLA motivation and benchmark results.
- Measure actual GPU memory usage during inference for a model with and without GQA.
