# Reading Model Configuration Files

**Cross-reference:** Chapters 05, 06, 10

---

## Overview

The `config.json` file on Hugging Face Model Hub is the primary source for architecture
hyperparameters. This reference covers how to read, interpret, and map config fields
to architectural components.

---

## Config.json Structure

Every model on the Hub has a `config.json` that includes:

```json
{
  "architectures": ["Gemma3ForCausalLM"],
  "model_type": "gemma3",
  "hidden_size": 1152,
  "num_hidden_layers": 18,
  "num_attention_heads": 8,
  "num_key_value_heads": 4,
  "intermediate_size": 6912,
  "vocab_size": 256128,
  "max_position_embeddings": 131072,
  "hidden_act": "gelu_pytorch_tanh",
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0,
  "sliding_window_pattern": [true, true, true, true, true, false],
  "sliding_window": 512,
  "tie_word_embeddings": true,
  "attention_bias": false
}
```

---

## Field Reference

### Core architecture dimensions

| Field | Derived dimension | Notes |
|-------|-----------------|-------|
| `hidden_size` | `d_model` | Main embedding dimension |
| `num_hidden_layers` | `n_layers` | Number of transformer decoder blocks |
| `num_attention_heads` | `n_heads` | Query heads |
| `num_key_value_heads` | `n_kv_heads` | KV heads (if < n_heads, GQA is used) |
| `intermediate_size` | MLP width | Width of the gated MLP |
| `vocab_size` | Embedding table rows | Also the logit output dimension |
| `max_position_embeddings` | Max seq length | Context length limit |

Derived:
```python
head_dim = hidden_size // num_attention_heads
gqa_ratio = num_attention_heads // num_key_value_heads  # 1 if MHA
```

### Attention configuration

| Field | Meaning |
|-------|---------|
| `num_key_value_heads` | < `num_attention_heads` means GQA |
| `sliding_window` | Window size for SWA layers (in tokens) |
| `sliding_window_pattern` | Boolean list for layer-by-layer SWA assignment |
| `attention_bias` | Whether Q, K, V projections use bias terms |

### Normalization

| Field | Meaning |
|-------|---------|
| `rms_norm_eps` | Epsilon in RMSNorm denominator |

Note: Normalization type (LayerNorm vs RMSNorm) and placement (pre-norm vs post-norm)
are NOT in config.json. These must be read from the transformers source code.

### Rotary positional embeddings

| Field | Meaning |
|-------|---------|
| `rope_theta` | Base frequency for RoPE (default 10000) |
| `rope_scaling` | Dict for extended context (YaRN, etc.) |

Higher `rope_theta` enables longer context without degradation. Llama 3 uses
`rope_theta = 500000` for 128K context.

### Activation functions

| `hidden_act` value | Function |
|---|---|
| `"gelu"` | GELU (exact) |
| `"gelu_pytorch_tanh"` | GELU (tanh approximation) |
| `"silu"` | SiLU / Swish |
| `"relu"` | ReLU |

For gated MLP (SwiGLU, GeGLU): `hidden_act` only names the inner activation.
The gating is implicit in the architecture.

### Weight sharing

| Field | Meaning |
|-------|---------|
| `tie_word_embeddings` | If True, embedding table and LM head share weights |

---

## What Config Does Not Tell You

These require reading the transformers source code:

- Pre-norm vs post-norm placement.
- Exact RMSNorm formula (standard vs Gemma-style `1 + weight`).
- Whether gating is applied in the MLP (SwiGLU vs standard FFN).
- Logit soft-capping (some Gemma 2 layers).
- Rotary embedding implementation details (partial rotation, interleaved vs
  consecutive).
- Weight initialization strategy.

---

## Reading Config in Python

```python
import json
import requests
from pathlib import Path

def get_config(model_id: str) -> dict:
    """Fetch config.json from Hugging Face Hub."""
    url = f"https://huggingface.co/{model_id}/raw/main/config.json"
    return requests.get(url).json()

def describe_model(cfg: dict) -> None:
    """Print a human-readable architecture summary."""
    n_heads = cfg.get("num_attention_heads")
    n_kv_heads = cfg.get("num_key_value_heads", n_heads)
    head_dim = cfg.get("hidden_size") // n_heads
    
    print(f"Architecture: {cfg.get('architectures', ['Unknown'])}")
    print(f"Layers:       {cfg.get('num_hidden_layers')}")
    print(f"Hidden dim:   {cfg.get('hidden_size')}")
    print(f"MLP dim:      {cfg.get('intermediate_size')}")
    print(f"Q heads:      {n_heads}  (head_dim = {head_dim})")
    
    if n_kv_heads < n_heads:
        print(f"KV heads:     {n_kv_heads}  (GQA {n_heads//n_kv_heads}:1 ratio)")
    else:
        print(f"KV heads:     {n_kv_heads}  (standard MHA)")
    
    print(f"Vocab:        {cfg.get('vocab_size')}")
    print(f"Max seq:      {cfg.get('max_position_embeddings')}")
    print(f"Activation:   {cfg.get('hidden_act')}")
    print(f"RoPE theta:   {cfg.get('rope_theta')}")
    
    pattern = cfg.get("sliding_window_pattern")
    if pattern:
        swa_count = sum(1 for x in pattern if x)
        global_count = sum(1 for x in pattern if not x)
        print(f"SWA pattern:  {swa_count}:{global_count} (SWA:global per cycle)")
        print(f"Window size:  {cfg.get('sliding_window')} tokens")
    else:
        print("SWA pattern:  None (full attention)")

# Example usage
cfg = get_config("google/gemma-3-1b")
describe_model(cfg)
```

---

## Config to Architecture Mapping

```mermaid
flowchart TD
    JSON[config.json] --> E["Embedding table: vocab_size x hidden_size"]
    JSON --> B["N = num_hidden_layers transformer blocks"]
    B --> Norm1["RMSNorm - eps = rms_norm_eps"]
    B --> Attn["Attention: n_heads query heads, n_kv_heads KV heads"]
    Attn --> SWA_Q{"sliding_window_pattern at this layer?"}
    SWA_Q -->|True| SWA["Sliding window W=sliding_window"]
    SWA_Q -->|False| Full["Full attention"]
    B --> Norm2["RMSNorm - eps = rms_norm_eps"]
    B --> MLP["MLP: hidden_size -> intermediate_size (x2 for gated) -> hidden_size"]
    MLP --> Act["Activation: hidden_act"]
    JSON --> FN["Final RMSNorm"]
    JSON --> LMHead["LM Head: hidden_size x vocab_size"]
    JSON --> TieCheck{"tie_word_embeddings?"}
    TieCheck -->|True| Shared["LM Head shares weights with Embedding table"]
    TieCheck -->|False| Separate["LM Head has separate weights"]
```

---

## Known Field Naming Variations

Different model families use different field names for the same concept:

| Concept | Llama/Gemma | GPT-2 | Falcon |
|---------|------------|-------|--------|
| Embedding dim | `hidden_size` | `n_embd` | `hidden_size` |
| Num layers | `num_hidden_layers` | `n_layer` | `num_hidden_layers` |
| Q heads | `num_attention_heads` | `n_head` | `num_attention_heads` |
| KV heads | `num_key_value_heads` | N/A (MHA) | N/A (MHA) |
| MLP dim | `intermediate_size` | `n_inner` | `ffn_hidden_size` |
