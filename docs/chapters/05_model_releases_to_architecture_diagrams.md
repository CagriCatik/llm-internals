# Chapter 05: From Model Releases to Architecture Diagrams

---

## Purpose

This chapter describes the speaker's concrete personal workflow for going from a new
model release announcement to a hand-drawn architecture diagram. The process is
deliberately manual — automation is rejected because the act of tracing through
config files, code, and diagrams by hand is the learning mechanism itself.

The working example throughout is Gemma 3 (270M parameter variant), chosen because it
is small enough to run on any computer.

---

## Core Concepts

### The starting point: news and social media

New model releases are announced on X (Twitter), LinkedIn, HuggingFace blog, or the
model lab's own website. This is not a technical detail, but it matters: the
announcement usually links to:

1. A blog post with motivation and benchmark results.
2. An arXiv technical report (for models from research-oriented labs).
3. The Hugging Face Model Hub page.

The speaker reads the technical report first when one exists. Technical reports often
contain design motivation that the code alone does not document. For Gemma 3, Google
published a technical report on arXiv explaining why certain design choices were made.

### The incremental diagram update approach

The speaker maintains a library of architecture diagrams from previous models. When a
new model appears, the workflow is:

1. Take the closest prior diagram (e.g., Qwen 3 if studying Gemma 3).
2. Open the prior diagram side-by-side with the new model's config.json.
3. Update each architectural element based on what config.json says.
4. Fill in remaining gaps from the transformers source code.
5. Cross-check with a from-scratch implementation.

This incremental approach works because modern LLMs are variations on a common
transformer theme. Most new models change only a few things: the attention mechanism,
the normalization variant, the activation function, or the mix of layer types.

### The diagram as a learning artifact

The hand-drawn diagram is not primarily for publication. It is a record of what the
developer has understood. The act of drawing forces decisions: where does the
normalization go? Before or after attention? Pre-norm or post-norm? These questions
require looking at the code, not just reading the paper.

---

## Technical Background

### What config.json typically reveals

The Gemma 3 270M config.json (as described by the speaker) contains:

```json
{
  "hidden_act": "gelu_pytorch_tanh",
  "attention_sliding_window": 512,
  "sliding_window_pattern": [true, true, true, true, true, false],
  "num_hidden_layers": 18,
  "num_attention_heads": 8,
  "num_key_value_heads": 4,
  "hidden_size": 1152,
  "intermediate_size": 6912,
  "vocab_size": 256128,
  "architectures": ["Gemma3ForCausalLM"],
  ...
}
```

From this config alone you can read off:
- Activation function: gated GELU (specifically the tanh-approximated version).
- Sliding window attention with a 5:1 ratio (5 sliding-window layers per 1 global layer).
- GQA with 8 query heads and 4 KV heads (2:1 sharing ratio).
- 18 transformer blocks.
- Embedding dimension 1152.

What config.json does NOT reveal:
- Whether normalization is pre-norm or post-norm.
- The exact RMSNorm formula (the `1 + weight` detail for Gemma).
- Weight tying between embeddings and the output projection.
- Rotary embedding (RoPE) implementation details.
- Logit soft-capping (present in some Gemma variants).

### The update from a related architecture

The speaker's example: updating a Qwen 3 diagram to become a Gemma 3 diagram.

Changes required:
- Replace SwiGLU activation with GeGLU (gated GELU in Gemma 3).
- Update sliding window attention configuration.
- Update GQA head counts.
- Update hidden dimension and number of layers.
- Update the RMSNorm formula (see Chapter 09).

---

## Code Walkthrough

No code file is provided in the chapter transcript. The process is demonstrated visually
with diagrams and config files.

The workflow in pseudocode:

```
1. Read config.json -> extract hyperparameters
2. Open reference diagram (prior similar architecture)
3. For each config field:
      update the diagram element that field controls
4. Open transformers source for this model
5. For each detail not in config:
      find it in the source code
      update the diagram
6. Implement from-scratch version
7. Run layer-by-layer comparison
8. Fix any discrepancies found
```

Reading a config.json in Python:

```python
import json

with open("config.json") as f:
    config = json.load(f)

print(config["hidden_size"])           # 1152 for Gemma 3 270M
print(config["num_attention_heads"])   # 8
print(config["num_key_value_heads"])   # 4 (GQA ratio = 8/4 = 2)
print(config["num_hidden_layers"])     # 18
print(config["hidden_act"])            # "gelu_pytorch_tanh"
```

---

## Implementation Details

### Mapping config fields to architecture components

| config.json field | Architecture component |
|-------------------|----------------------|
| `hidden_size` | Embedding dimension `d_model`, input/output size of all linear layers |
| `intermediate_size` | MLP hidden layer width |
| `num_hidden_layers` | Number of transformer decoder blocks |
| `num_attention_heads` | Number of query heads in attention |
| `num_key_value_heads` | Number of KV heads (< `num_attention_heads` means GQA) |
| `vocab_size` | Embedding table size, output logit dimension |
| `max_position_embeddings` | Maximum sequence length |
| `hidden_act` | Activation function in MLP |
| `sliding_window_pattern` | Per-layer boolean mask for sliding vs global attention |
| `rope_theta` | Rotary embedding base frequency |
| `rms_norm_eps` | Epsilon for numerical stability in RMSNorm |

### The sliding_window_pattern field (Gemma 3 specific)

The value `[true, true, true, true, true, false]` means: apply this 6-element pattern
cyclically across all 18 layers. Layer indices 0-4 use sliding window; index 5 uses
full global attention. Layer indices 6-10 use sliding window; index 11 uses global.
And so on.

In code:
```python
def is_sliding_window_layer(layer_idx: int, pattern: list[bool]) -> bool:
    return pattern[layer_idx % len(pattern)]
```

---

## Mermaid Diagrams

### Workflow: model release to architecture diagram

```mermaid
flowchart TD
    A[New model release announced on social media] --> B[Read blog post / technical report]
    B --> C[Open Model Hub page]
    C --> D[Read model card - README]
    D --> E[Download and inspect config.json]
    E --> F[Open nearest prior architecture diagram]
    F --> G[Update diagram: config-driven fields]
    G --> H[Open transformers source code for this model]
    H --> I[Update diagram: code-driven details]
    I --> J[Implement from-scratch version]
    J --> K[Layer-by-layer comparison vs transformers]
    K --> L{All layers match?}
    L -->|No| M[Find and fix discrepancy]
    M --> K
    L -->|Yes| N[Architecture fully understood]
```

### Transformer block anatomy (what you are drawing)

```mermaid
flowchart TD
    Input[Input Hidden States - shape: B x T x d_model] --> PreNorm1[RMSNorm - pre-attention norm]
    PreNorm1 --> Attn[Self-Attention - MHA or GQA or MLA]
    Attn --> Res1[Residual Add]
    Input --> Res1
    Res1 --> PreNorm2[RMSNorm - pre-MLP norm]
    PreNorm2 --> MLP[MLP - SwiGLU or GeGLU]
    MLP --> Res2[Residual Add]
    Res1 --> Res2
    Res2 --> Output[Output Hidden States - shape: B x T x d_model]
```

---

## Debugging Notes

**Problem:** Config.json field names differ from what you expect.
- Field names are not standardized across models. `num_attention_heads` vs `n_head` vs
  `num_heads`. Always read the specific config class in transformers for the model
  (e.g., `Gemma3Config`) to see the canonical field names.

**Problem:** `sliding_window_pattern` is not a list but a dict or integer.
- Different models encode this differently. Gemma 3 uses a list. Some models use a
  stride integer. Check the transformers config class.

**Problem:** Config says `hidden_act: "gelu_pytorch_tanh"` but you do not know the
exact formula.
- `gelu_pytorch_tanh` is `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
  In PyTorch: `F.gelu(x, approximate="tanh")`.

---

## Comparison With Hugging Face Transformers

The diagram-drawing process depends on reading transformers source code. Key files:

- `transformers/models/gemma3/configuration_gemma3.py` — config class, documents
  all field names and defaults.
- `transformers/models/gemma3/modeling_gemma3.py` or `modular_gemma3.py` — the
  architecture implementation.

The transformers config class docstring is often more informative than the paper:
it lists all config fields with their meanings and defaults.

---

## Practical Takeaways

- Start with the technical report for motivation; start with config.json for architecture.
- Incremental diagram updates from a prior related model are faster and safer than
  starting from scratch.
- The diagram is a byproduct of learning, not the goal itself.
- A from-scratch implementation is the highest-fidelity verification tool.
- config.json reveals most hyperparameters; transformers source reveals implementation
  details that are not configurable.

---

## Further Work

- Pick a model you use regularly (e.g., Llama 3.1-8B). Download its config.json and
  map every field to an architecture component using the table in this chapter.
- Draw a block diagram of that model by hand, then compare to the speaker's LLM gallery
  at lmg.gallery.
- Write a Python script that reads config.json and generates a textual description of
  the model architecture.
