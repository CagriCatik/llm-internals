# LLM Architecture Gallery Reference

**Cross-reference:** Chapter 11, Chapter 12

---

## Overview

This document provides a reference for the LLM architecture gallery at lmg.gallery
(the speaker's personal website) and documents the common structural patterns and
variations visible across 50+ architectures.

---

## The Universal Decoder-Only Template

All modern decoder-only LLMs (GPT, Llama, Gemma, Qwen, DeepSeek, Mistral, etc.)
share this structure:

```
Input tokens (integer IDs)
       ↓
Token Embedding Table  [vocab_size × hidden_size]
       ↓
[Optional] Positional Embeddings (if not using RoPE)
       ↓
Repeat N times (one transformer block per layer):
  ┌─────────────────────────────────────────────┐
  │  Pre-Attention Norm (RMSNorm or LayerNorm)  │
  │       ↓                                     │
  │  Self-Attention (MHA / GQA / MLA / SWA)     │
  │       ↓                                     │
  │  Residual Add                               │
  │       ↓                                     │
  │  Pre-MLP Norm (RMSNorm or LayerNorm)        │
  │       ↓                                     │
  │  MLP (FFN with gated activation)            │
  │       ↓                                     │
  │  Residual Add                               │
  └─────────────────────────────────────────────┘
       ↓
Final Norm
       ↓
LM Head (linear: hidden_size → vocab_size)
       ↓
Logits [batch × seq_len × vocab_size]
```

---

## Component Variation Matrix

| Component | Options | Most common (2025) |
|-----------|---------|-------------------|
| Normalization | LayerNorm, RMSNorm | RMSNorm |
| Norm placement | Pre-norm, Post-norm | Pre-norm |
| Position encoding | Learned absolute, Sinusoidal, RoPE, ALiBi | RoPE |
| Attention type | MHA, GQA, MQA, MLA | GQA |
| Window type | Full, SWA, Sparse | Full + SWA mixed |
| Activation | GELU, SiLU/SwiGLU, GeGLU, ReLU² | SwiGLU / GeGLU |
| MLP gating | Yes (gated), No (standard FFN) | Gated (SwiGLU/GeGLU) |
| Weight tying | Embedding = LM head, Separate | Model-dependent |

---

## Key Architecture Milestones

| Model | Year | Key innovation |
|-------|------|---------------|
| GPT-2 | 2019 | Learned positional embeddings, LayerNorm post-attention |
| GPT-3 | 2020 | Scale (175B) |
| PaLM | 2022 | Multi-query attention (MQA) |
| LLaMA 1 | 2023 | RoPE + RMSNorm + SwiGLU + pre-norm |
| Mistral 7B | 2023 | Sliding window attention (SWA) + GQA |
| LLaMA 2 70B | 2023 | GQA for 70B (not for smaller sizes) |
| Gemma 1 | 2024 | GemmaRMSNorm (1 + weight) |
| Mixtral | 2024 | Mixture-of-Experts (MoE) |
| DeepSeek V2 | 2024 | Multi-head Latent Attention (MLA) |
| Gemma 2 | 2024 | SWA + GQA combined; logit soft-capping |
| LLaMA 3 | 2024 | GQA across all sizes; 128K context |
| Qwen 2.5 | 2024 | Long context (128K) with efficient GQA |
| DeepSeek V3 | 2024 | Sparse attention + MLA |
| Gemma 3 | 2025 | GeGLU + 5:1 SWA pattern |
| Qwen 3 | 2025 | Further refinements |
| Gemma 4 | 2025 | GQA + SWA |
| GLM 5.1 | 2025 | MLA + Sparse attention |

---

## Normalization Variants

### Standard RMSNorm
```python
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))  # init: ones

    def forward(self, x):
        norm = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return norm.type_as(x) * self.weight
```

Used by: Llama, Qwen, Mistral, Phi, and most 2023-2025 models.

### Gemma RMSNorm
```python
class GemmaRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))  # init: ZEROS

    def forward(self, x):
        norm = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return norm.type_as(x) * (1.0 + self.weight)  # 1 + weight
```

Used by: Gemma 1, 2, 3, 4.

---

## Activation Functions

### SwiGLU (most common gated activation)
```python
def swiglu(x, gate, up):
    # x: input hidden states
    # gate: output of gate projection
    # up: output of up projection
    return F.silu(gate) * up  # elementwise product
```

In a gated MLP:
```python
class SwiGLU_MLP(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

### GeGLU (Gemma 3)
Same structure as SwiGLU but with GELU instead of SiLU:
```python
return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))
```

---

## Mermaid Diagrams

### Transformer block (standard pre-norm)

```mermaid
flowchart TD
    Input["Input Hidden States - shape: B x T x d_model"] --> PreNorm1["RMSNorm - pre-attention"]
    PreNorm1 --> Attn["Self-Attention (MHA / GQA / MLA)"]
    Attn --> Res1["+ Residual"]
    Input --> Res1
    Res1 --> PreNorm2["RMSNorm - pre-MLP"]
    PreNorm2 --> MLP["Gated MLP (SwiGLU or GeGLU)"]
    MLP --> Res2["+ Residual"]
    Res1 --> Res2
    Res2 --> Output["Output Hidden States - shape: B x T x d_model"]
```

### Architecture evolution timeline

```mermaid
timeline
    title LLM Architecture Key Features Over Time
    2019 : GPT-2: Absolute pos embed, LayerNorm, GELU
    2023 : LLaMA 1: RoPE, RMSNorm, SwiGLU, Pre-norm
         : Mistral: SWA + GQA
    2024 : Gemma 1: GemmaRMSNorm (1+weight)
         : DeepSeek V2: MLA
         : Gemma 2: SWA + logit soft-cap
         : LLaMA 3: GQA all sizes
    2025 : Gemma 3: GeGLU + 5-1 SWA
         : DeepSeek V3: Sparse + MLA
         : GLM 5.1: MLA + Sparse combined
```

---

## Using the Gallery

1. Visit lmg.gallery.
2. Find your model of interest.
3. Compare it with a related model using the comparison feature.
4. The gallery provides links to config.json and technical reports.
5. Use the diagram as the starting point for the 12-step workflow (Chapter 10).

For models not in the gallery, use the workflow to build your own diagram and optionally
contribute it back.
