# Chapter 06: Reading Model Cards and Configuration Files

---

## Purpose

This chapter walks through the practical skill of reading a model's config.json and
model card on the Hugging Face Hub, understanding which fields map to architectural
details, and identifying what the config does not reveal (requiring code inspection
to fill the gaps).

---

## Core Concepts

### The model card

The model card is the README.md on a model's Hugging Face Hub page. It typically
contains:
- Benchmark results and comparisons.
- Intended use cases and limitations.
- Training data description.
- Quantization or fine-tuning instructions.
- Quick-start code examples using `transformers`.

The model card is usually written by the releasing team. Quality varies. For academic
teams and transparent companies, it can be detailed. For commercial releases, it may
omit training details.

### config.json: what it contains

The `config.json` is the machine-readable specification of the architecture. It is
read by the `transformers` library's config class to configure the model. The fields
are architecture hyperparameters — not training hyperparameters.

Gemma 3 example fields cited in the chapter:
- `hidden_act`: `"gelu_pytorch_tanh"` — activation function for MLP gates.
- `sliding_window_pattern`: `[true, true, true, true, true, false]` — which layers use
  sliding window vs global attention.
- `num_hidden_layers`: 18 — number of transformer decoder blocks.
- `num_attention_heads`: 8 — number of query heads.
- `num_key_value_heads`: 4 — number of KV heads (GQA with ratio 2).

### What config.json does not contain

The speaker gives a specific example: the GeGLU activation in Gemma 3. The config says
`hidden_act: gelu_pytorch_tanh`, but the exact gating variant (GeGLU vs SwiGLU) is
only visible in the transformer source code (`Gemma3ForCausalLM`).

Similarly:
- Normalization placement (pre-norm vs post-norm): not in config.
- The Gemma RMSNorm `(1 + weight)` formula: not in config.
- Weight tying between embedding and LM head: not always in config.
- Rotary embedding `theta` is sometimes in config, sometimes not.

### The incremental figure update

When studying a new model, the speaker takes an existing architecture figure (e.g., for
Qwen 3) and modifies it:

1. Read config fields → update corresponding diagram elements.
2. Example: config says GeGLU → change SwiGLU box to GeGLU in diagram.
3. Read transformers code → fill remaining gaps.
4. Example: pre-norm placement found in the code → confirm in diagram.
5. Load pre-trained weights → verify diagram by running inference.

This is the minimum-effort path to understanding a new architecture: use an existing
diagram as a template, update only what changed.

---

## Technical Background

### The config.json as an architectural contract

The `transformers` library reads config.json through the model's `Config` class:

```python
# How transformers parses config
from transformers import AutoConfig

config = AutoConfig.from_pretrained("google/gemma-3-1b")
print(config.hidden_size)           # 1152
print(config.num_attention_heads)   # 8
print(config.num_key_value_heads)   # 4
print(config.num_hidden_layers)     # 18
print(config.hidden_act)            # "gelu_pytorch_tanh"
```

Each field in `config.json` corresponds to an attribute on the config object. The config
object is passed to the model's `__init__` method.

### Common config fields across LLM families

| Field | Meaning |
|-------|---------|
| `hidden_size` / `d_model` | Token embedding dimension |
| `num_hidden_layers` / `n_layer` | Number of transformer blocks |
| `num_attention_heads` / `n_head` | Query heads |
| `num_key_value_heads` | KV heads (omitted or equal to `num_attention_heads` for MHA) |
| `intermediate_size` | MLP hidden dimension |
| `vocab_size` | Vocabulary size |
| `max_position_embeddings` | Maximum sequence length |
| `hidden_act` | MLP activation function name |
| `rope_theta` | Rotary embedding base frequency |
| `rms_norm_eps` | Epsilon added to denominator in RMSNorm |
| `tie_word_embeddings` | Whether embedding table is shared with output projection |
| `sliding_window` | Window size for SWA layers |
| `sliding_window_pattern` | Boolean list indicating which layers use SWA |

### Activation function names in config.json

| `hidden_act` value | Mathematical form |
|--------------------|-----------------|
| `"gelu"` | Standard GELU |
| `"gelu_pytorch_tanh"` | Tanh-approximate GELU (faster) |
| `"silu"` | SiLU / Swish: `x * sigmoid(x)` |
| `"relu"` | Standard ReLU |

For gated activations (SwiGLU, GeGLU), the config typically only lists the inner
activation; the gating linear layer is implicit in the code.

---

## Code Walkthrough

The chapter does not include a code file. Below is a practical workflow based on the
described process.

### Reading and interpreting config.json

```python
import json
from pathlib import Path

def parse_config(config_path: str) -> dict:
    with open(config_path) as f:
        config = json.load(f)
    return config

def summarize_architecture(config: dict) -> None:
    print(f"Architecture class: {config.get('architectures', ['Unknown'])}")
    print(f"Hidden size:        {config.get('hidden_size', config.get('d_model', 'N/A'))}")
    print(f"Num layers:         {config.get('num_hidden_layers', config.get('n_layer', 'N/A'))}")
    print(f"Query heads:        {config.get('num_attention_heads', config.get('n_head', 'N/A'))}")
    kv_heads = config.get('num_key_value_heads')
    if kv_heads:
        q_heads = config.get('num_attention_heads', 1)
        print(f"KV heads:           {kv_heads} (GQA ratio {q_heads // kv_heads}:1)")
    print(f"Intermediate size:  {config.get('intermediate_size', 'N/A')}")
    print(f"Vocab size:         {config.get('vocab_size', 'N/A')}")
    print(f"Activation:         {config.get('hidden_act', 'N/A')}")

# Example
config = parse_config("config.json")
summarize_architecture(config)
```

### Checking which layers use sliding window attention

```python
def get_layer_attention_type(layer_idx: int, config: dict) -> str:
    pattern = config.get("sliding_window_pattern")
    if pattern is None:
        return "full"
    return "sliding" if pattern[layer_idx % len(pattern)] else "full"

# For Gemma 3 (pattern = [T, T, T, T, T, F], 18 layers):
for i in range(18):
    attn_type = get_layer_attention_type(i, config)
    print(f"Layer {i:2d}: {attn_type}")
```

---

## Implementation Details

### How the config drives model instantiation

In a from-scratch implementation, the config object is the single source of truth for
all architectural dimensions. All `nn.Linear` layers, embedding tables, and attention
modules should be parameterized by config fields:

```python
class Gemma3Config:
    def __init__(self, config_dict: dict):
        self.hidden_size = config_dict["hidden_size"]
        self.num_hidden_layers = config_dict["num_hidden_layers"]
        self.num_attention_heads = config_dict["num_attention_heads"]
        self.num_key_value_heads = config_dict.get(
            "num_key_value_heads", self.num_attention_heads
        )
        self.intermediate_size = config_dict["intermediate_size"]
        self.vocab_size = config_dict["vocab_size"]
        self.hidden_act = config_dict.get("hidden_act", "silu")
        self.rms_norm_eps = config_dict.get("rms_norm_eps", 1e-6)
        self.rope_theta = config_dict.get("rope_theta", 10000.0)
        self.sliding_window_pattern = config_dict.get("sliding_window_pattern")
        self.max_position_embeddings = config_dict.get("max_position_embeddings", 8192)
```

### Derived dimensions

Some dimensions are derived from config fields rather than stored directly:

```python
# Head dimension (not in config, derived)
head_dim = config.hidden_size // config.num_attention_heads
# e.g. 1152 // 8 = 144 for Gemma 3 270M

# KV head dimension (same as head_dim in standard attention)
kv_head_dim = head_dim

# Weight shapes for attention projections:
# Q projection: [hidden_size, num_attention_heads * head_dim] = [1152, 1152]
# K projection: [hidden_size, num_key_value_heads * head_dim] = [1152, 576]
# V projection: [hidden_size, num_key_value_heads * head_dim] = [1152, 576]
# O projection: [num_attention_heads * head_dim, hidden_size] = [1152, 1152]
```

---

## Mermaid Diagrams

### From config.json to model instantiation

```mermaid
flowchart TD
    JSON[config.json] --> Config[Gemma3Config object]
    Config --> Embed[Embedding table - vocab_size x hidden_size]
    Config --> Blocks[18 x TransformerBlock]
    Blocks --> Attn[Attention module - parameterized by num_heads, num_kv_heads, head_dim]
    Blocks --> Norm1[RMSNorm - epsilon from rms_norm_eps]
    Blocks --> MLP[MLP - parameterized by intermediate_size, hidden_act]
    Config --> LMHead[LM Head - hidden_size x vocab_size]
    Config --> Norm[Final RMSNorm]
```

---

## Debugging Notes

**Problem:** `KeyError` when loading config.json in custom code.
- Not all models have all fields. Use `.get(field, default)` rather than `config[field]`.
  The transformers config classes document defaults for every field.

**Problem:** The config says `num_key_value_heads: 4` but the weight for the K
projection has the wrong shape.
- K projection shape: `[num_key_value_heads * head_dim, hidden_size]`.
  If you used `num_attention_heads * head_dim` instead, the weight shape is wrong and
  loading pre-trained weights will fail with a shape mismatch error.

**Problem:** `hidden_act` is `"gelu_pytorch_tanh"` but your MLP uses SiLU.
- These are different functions: `F.gelu(x, approximate="tanh")` vs `F.silu(x)`.
  Check the exact function name and use the corresponding PyTorch function.

---

## Comparison With Hugging Face Transformers

The transformers library has a model-specific `AutoConfig` class for every supported
model. This class:
- Validates the config fields.
- Sets defaults for missing fields.
- Exposes documented Python attributes.

For a from-scratch implementation:
- You must manually map config.json fields to your class attributes.
- You must handle missing optional fields with defaults.
- You must compute derived dimensions (head_dim, etc.) yourself.

To verify your config parsing matches transformers:

```python
from transformers import Gemma3Config as HFConfig
import json

with open("config.json") as f:
    raw = json.load(f)

hf_config = HFConfig(**raw)
# Compare: hf_config.hidden_size, hf_config.num_attention_heads, etc.
```

---

## Practical Takeaways

- config.json is the first thing to read for any new model.
- The file reveals most hyperparameters but not all implementation details.
- Normalization placement and variant-specific formulas require reading transformers
  source code.
- Always derive `head_dim` as `hidden_size // num_attention_heads` — it is not stored
  directly in config.
- When `num_key_value_heads < num_attention_heads`, the model uses GQA.
- The `sliding_window_pattern` field (if present) describes which layers use sliding
  window attention. Apply it cyclically across all layers.

---

## Further Work

- Download three different model configs (e.g., Llama 3, Qwen 3, Gemma 3) and compare
  them side-by-side.
- Write a function that computes the total parameter count from config fields alone,
  without loading weights.
- Find a config field that is present in one model family but not another, and explain
  what architectural choice it encodes.
