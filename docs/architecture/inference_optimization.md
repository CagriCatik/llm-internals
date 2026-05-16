# Inference Optimization

**Cross-reference:** Chapters 02, 03, 12, 13, 18, 21

---

## Overview

This document covers the major dimensions of LLM inference optimization: hardware
backends, quantization, attention efficiency, KV cache management, and serving.

---

## Hardware Backends

| Backend | Device string | Hardware | Key characteristics |
|---------|--------------|----------|-------------------|
| CPU | `"cpu"` | Any CPU | Slowest, always available |
| CUDA | `"cuda"` | Nvidia GPU | Fastest for large models |
| ROCm | `"cuda"` (ROCm build) | AMD GPU | Same API as CUDA |
| MPS | `"mps"` | Apple Silicon | Fast on Mac, limited dtype support |

Device selection:
```python
device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
```

---

## Model Quantization

Reduces model weight size, enabling larger models to fit on smaller hardware:

| Format | Bits per weight | Memory reduction | Quality impact |
|--------|----------------|-----------------|---------------|
| float32 | 32 | 1× | Reference |
| bfloat16 / float16 | 16 | 2× | Minimal |
| int8 | 8 | 4× | Small |
| int4 (GPTQ, AWQ) | 4 | 8× | Moderate |
| int2 / 2-bit | 2 | 16× | Large |

Loading a quantized model via transformers + bitsandbytes:
```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import torch

# 4-bit quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    quantization_config=bnb_config,
    device_map="auto",
)
```

---

## torch.compile

Compiles the model to optimized code (TorchDynamo + Torch.inductor):

```python
model = torch.compile(model)  # 10-40% speedup on many workloads

# For maximum optimization (slower compile time):
model = torch.compile(model, mode="max-autotune")

# For inference only (no gradient computation):
model = torch.compile(model, fullgraph=True)
```

Limitations:
- First call is slow (compilation time).
- Does not support all operations (some require dynamic shapes).
- Best applied to the model forward pass, not the generation loop.

---

## FlashAttention

A custom CUDA kernel for attention that is 2-4× faster than naive PyTorch attention
by fusing operations and using SRAM tiling.

```python
# PyTorch 2.0+ includes FlashAttention via scaled_dot_product_attention
with torch.backends.cuda.sdp_kernel(enable_flash=True):
    output = torch.nn.functional.scaled_dot_product_attention(
        q, k, v,
        attn_mask=None,  # use causal=True for causal attention
        is_causal=True,
    )

# Or install flash-attn package for more control:
from flash_attn import flash_attn_func
output = flash_attn_func(q, k, v, causal=True)
```

---

## KV Cache Optimization

See [kv_cache.md](kv_cache.md) for full coverage. Summary:

| Technique | Memory reduction | Complexity |
|-----------|----------------|-----------|
| GQA | n_heads / n_kv_heads | Low |
| MLA | n_heads * head_dim / d_c | High |
| SWA | seq_len / window_size (for SWA layers) | Medium |
| KV quantization | 2× (int8) to 5×+ | Low (post-hoc) |

---

## Prefill vs Decode Optimization

| Phase | Bottleneck | Optimization |
|-------|-----------|-------------|
| Prefill | Compute (GPU utilization) | Flash Attention, torch.compile |
| Decode | Memory bandwidth (KV load per step) | KV quantization, smaller KV cache |

The decode phase is memory-bandwidth bound: each step loads the entire KV cache from
GPU memory. Reducing the cache size directly improves decode speed.

---

## Production Serving

| Tool | Use case | Key feature |
|------|----------|------------|
| vLLM | High-throughput server | PagedAttention, continuous batching |
| SGLang | Structured generation | Efficient structured output, high throughput |
| llama.cpp | CPU/local inference | GGUF quantization, minimal dependencies |
| Ollama | Desktop apps | Wraps llama.cpp, simple API |
| MLX | Apple Silicon | Metal-accelerated PyTorch equivalent |

### PagedAttention (vLLM)

Standard KV caches require contiguous memory allocation. PagedAttention (Kwon et al.,
2023) uses virtual memory paging for the KV cache:
- Allocates KV cache in fixed-size "pages" (blocks).
- Pages from different requests can coexist in any order in GPU memory.
- Eliminates memory fragmentation.
- Enables very high batch sizes and efficient multi-request serving.

---

## Inference Speed Reference

Approximate tokens/second on consumer hardware (varies significantly by hardware
generation, model quantization, and batch size):

| Hardware | Model | Approx. tokens/sec |
|----------|-------|-------------------|
| CPU (modern, M2) | Gemma 3 270M float16 | 20-60 |
| CPU (modern, M2) | Llama 3 8B via Ollama/mlx | 30-80 |
| CUDA (RTX 4090) | Llama 3 8B float16 | 80-150 |
| CUDA (A100 80GB) | Llama 3 70B float16 | 20-40 |

---

## Mermaid Diagrams

### Inference optimization decision tree

```mermaid
flowchart TD
    Start[Need faster inference?] --> Q1{GPU available?}
    Q1 -->|No| CPU[Use CPU with llama.cpp/Ollama]
    Q1 -->|Yes| Q2{Apple Silicon?}
    Q2 -->|Yes| MPS[Use MLX or Ollama with MLX]
    Q2 -->|No| Q3{Nvidia/AMD CUDA?}
    Q3 -->|Yes| Quant{Need larger model?}
    Quant -->|Yes| Q4Bit[4-bit quantization with bitsandbytes]
    Quant -->|No| Compile[torch.compile + FlashAttention]
    Q3 -->|Production serving| vLLM[vLLM or SGLang with PagedAttention]
```
