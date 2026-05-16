# Chapter 11: The LLM Architecture Gallery

---

## Purpose

This chapter introduces the speaker's personal LLM architecture gallery, a curated
collection of hand-drawn architecture diagrams for 50+ LLMs. The gallery serves two
purposes: as a reference for practitioners who want to quickly understand how a model
differs from others, and as the raw material for the trend analysis in Chapter 12.

---

## Core Concepts

### What the gallery contains

The gallery (accessible at lmg.gallery, which redirects to the speaker's personal
website) provides, for each architecture:
- A hand-drawn architecture diagram showing the full model structure.
- Links to the model's config.json on the Hugging Face Hub.
- Links to the technical report (when available).
- Links to the model hub page.
- A comparison feature: select two architectures and see their differences side-by-side.

### The gallery as a study tool

For each new model release, the gallery provides:
1. A ready-made diagram (saving 2-4 hours of reading and drawing).
2. A comparison baseline for identifying what changed.
3. Config links for direct inspection.

The speaker explicitly uses the gallery as step 6 in the 12-step workflow (Chapter 10):
select the nearest prior diagram from the gallery and use it as the starting point for
the new architecture.

### The comparison feature

The gallery allows comparing two architectures. The comparison highlights differences:
- Number of layers, heads, embedding dimensions.
- Attention type (MHA, GQA, MLA, SWA combinations).
- Activation function.
- Normalization type and placement.
- Vocabulary size.
- Context length.

This feature accelerates the "what changed between Qwen 2.5 and Qwen 3?" type of
analysis.

---

## Technical Background

### Why 50+ architectures share the same base structure

Modern decoder-only LLMs are all variants of the original transformer architecture
(Vaswani et al., 2017), specifically the GPT-style decoder-only autoregressive variant.
The common structure:

```
Token embeddings
↓
N × [
    Pre-norm (RMSNorm or LayerNorm)
    Self-attention (MHA, GQA, or MLA)
    Residual add
    Pre-norm
    MLP (FFN with gated activation)
    Residual add
]
↓
Final norm
↓
LM head (linear projection to vocabulary)
```

What varies between architectures:
- Which normalization variant (see Chapter 09).
- Which attention variant (MHA, GQA, MLA, SWA — see Chapters 14-17).
- Which activation function (SiLU/SwiGLU, GELU/GeGLU, ReLU²).
- Whether weight tying is used.
- Whether logit soft-capping is applied.
- The specific RoPE variant (standard, YaRN, scaled, etc.).
- The presence of mixture-of-experts (MoE) layers.
- The presence of non-attention layers (Mamba, linear attention).

### Gallery coverage as of the time of recording

The speaker mentions "more than 50 LLMs." At the time of recording (approximately
early 2025), representative entries include:
- GPT-2 (baseline reference)
- Llama 2, 3, 3.1
- Qwen 2, 2.5, 3
- Gemma, Gemma 2, Gemma 3, Gemma 4
- DeepSeek V2, V3, R1
- Falcon, Falcon 2
- Mistral 7B
- Mixtral (MoE)
- Phi-3, Phi-4
- GLM-4, GLM-5
- Neotron 3

---

## Code Walkthrough

No code is provided in this chapter. The gallery is a visual resource.

However, the gallery's comparison feature can be approximated programmatically:

```python
import json
import requests

def compare_configs(model_a: str, model_b: str) -> dict:
    """
    Compare two model configs from the Hub and return differences.
    """
    def fetch_config(model_id: str) -> dict:
        url = f"https://huggingface.co/{model_id}/raw/main/config.json"
        return requests.get(url).json()
    
    config_a = fetch_config(model_a)
    config_b = fetch_config(model_b)
    
    # Key architecture fields to compare
    fields = [
        "hidden_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "intermediate_size", "vocab_size",
        "max_position_embeddings", "hidden_act", "rope_theta",
        "rms_norm_eps", "sliding_window_pattern",
    ]
    
    differences = {}
    for field in fields:
        val_a = config_a.get(field, "N/A")
        val_b = config_b.get(field, "N/A")
        if val_a != val_b:
            differences[field] = {"model_a": val_a, "model_b": val_b}
    
    return differences

# Example
diffs = compare_configs("google/gemma-3-1b", "Qwen/Qwen2.5-7B")
for field, vals in diffs.items():
    print(f"{field:30s}: {vals['model_a']} vs {vals['model_b']}")
```

---

## Implementation Details

### How the gallery diagrams are structured

Each diagram follows a consistent visual layout:
- Vertical flow: input tokens at bottom, generated logits at top.
- Each transformer block shown as a box with internal components labeled.
- Attention type labeled (MHA/GQA/MLA/SWA).
- Activation function labeled.
- Key dimensions (hidden_size, num_heads, head_dim) annotated.

### Using the gallery for the 12-step workflow

In step 6 of the workflow (Chapter 10), the gallery lookup:

```
Query: "Which architecture in the gallery is closest to Gemma 3?"
Answer: Check Gemma 2, then Qwen 3 as the second-closest.
Retrieve: Gemma 2 diagram from gallery.
Action: Open it alongside Gemma 3 config.json and update.
```

The comparison feature makes this explicit: run the gallery's diff between Gemma 2
and Gemma 3 to see a list of changes.

---

## Mermaid Diagrams

### Gallery as a knowledge graph

```mermaid
flowchart TD
    GPT2[GPT-2 - baseline] --> Llama1[Llama 1 - RoPE + SwiGLU]
    Llama1 --> Llama2[Llama 2 - GQA in 70B]
    Llama2 --> Llama3[Llama 3 - GQA in all sizes, 128K context]
    
    GPT2 --> Gemma1[Gemma 1 - GemmaRMSNorm]
    Gemma1 --> Gemma2[Gemma 2 - logit soft-capping, sliding window]
    Gemma2 --> Gemma3[Gemma 3 - GeGLU, 5:1 SWA ratio]
    Gemma3 --> Gemma4[Gemma 4 - GQA + SWA]
    
    Llama2 --> Qwen2[Qwen 2 - GQA, longer context]
    Qwen2 --> Qwen25[Qwen 2.5 - MoE variants]
    Qwen25 --> Qwen3[Qwen 3]
    
    GPT2 --> DeepSeekV1[DeepSeek V1]
    DeepSeekV1 --> DeepSeekV2[DeepSeek V2 - MLA introduced]
    DeepSeekV2 --> DeepSeekV3[DeepSeek V3 - sparse attention]
    DeepSeekV3 --> R1[DeepSeek R1 - reasoning]
```

---

## Debugging Notes

This chapter does not involve code debugging. However, for using the gallery as a
reference:

**Problem:** The gallery diagram for a model conflicts with what you see in transformers.
- The gallery is maintained by one person. Some diagrams may be out of date if the
  model was updated after the diagram was drawn. Always verify against the current
  config.json and transformers source.

**Problem:** The model you are studying is not in the gallery.
- This is your opportunity: implement it using the 12-step workflow and potentially
  contribute the diagram to the gallery.

---

## Comparison With Hugging Face Transformers

The gallery serves as the bridge between the transformers library's 200+ model
implementations and human-readable architectural understanding. transformers implements
the computation; the gallery illustrates the structure.

The `transformers` library has a model page on the Hub for each architecture, but the
documentation is code-oriented, not diagram-oriented. The gallery fills this visual gap.

---

## Practical Takeaways

- The LLM architecture gallery at lmg.gallery is a practical shortcut for step 6 of
  the 12-step workflow.
- Architecture diagrams can be produced incrementally from prior diagrams — you do not
  need to draw from scratch each time.
- The comparison feature is the most useful feature for understanding what changed
  between model versions.
- 50+ architectures all share the same fundamental decoder-only transformer structure.
  Differences are always in attention type, normalization variant, activation, and size.

---

## Further Work

- Visit lmg.gallery and browse several architectures. Compare two you know well.
- Download configs for the two models compared in the gallery and verify the gallery's
  diff matches the actual config difference.
- Build your own personal architecture gallery by drawing diagrams as you work through
  the 12-step workflow for each new model.
