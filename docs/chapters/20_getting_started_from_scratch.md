# Chapter 20: Getting Started with LLMs from Scratch

---

## Purpose

This chapter provides a practical learning roadmap for developers who want to deeply
understand LLMs. The speaker distinguishes levels of depth and recommends specific
open-source projects and resources for each level, from beginner implementations to
expert-level training codebases.

---

## Core Concepts

### The from-scratch imperative for real understanding

The speaker argues strongly for implementing LLMs from scratch as the primary learning
mechanism:

> "I would say there are multiple levels when you start with LLMs. I mean, of course,
> I'm assuming you already used LLMs and you are familiar with the main idea behind
> LLMs, but I think still it can't hurt to really work from a Python code perspective,
> work through the LLM from scratch, implement it one by one because that really gives
> you like an unbiased way of how LLMs work because like we discussed earlier, code
> doesn't lie."

The specific advantage of from-scratch over black-box usage:
- No abstraction layer hiding implementation details.
- All tensor shapes are explicit.
- Config choices are visible and connected to their effects.
- Debugging requires understanding, not just re-running.

### Recommended resource: "Build a Large Language Model from Scratch" (book)

The speaker's own book, "Build a Large Language Model from Scratch" (Sebastian
Raschka, Manning Publications), is recommended as the beginner entry point. The book:
- Implements GPT-2 from scratch step by step.
- Covers tokenization, attention, training, and fine-tuning.
- Provides working, runnable code alongside the explanations.
- Is designed for developers with Python/PyTorch familiarity but no LLM background.

### Recommended resource: LLMs from Scratch GitHub repository

The speaker's public GitHub repository (rasbt/LLMs-from-scratch) provides:
- Starter architecture implementations.
- Bonus materials for additional architectures (Llama, Gemma, Qwen, etc.).
- Incremental implementations that can serve as baselines for the 12-step workflow.

### Recommended resource: Build a Reasoning Model from Scratch

A newer project/book covering:
- Taking a pre-trained base model (Qwen 3 is mentioned).
- Implementing reinforcement learning (GRPO or PPO variants) for reasoning.
- Implementing distillation (learning from a stronger reasoning model).
- Inference-time scaling methods (process reward models, best-of-N sampling).

This is at the "intermediate to expert" level: assumes you already understand LLM
architecture and want to understand post-training.

---

## Technical Background

### The learning levels

The speaker implicitly describes multiple levels:

**Level 1 (Beginner): Architecture understanding**
- Goal: understand how a transformer works from tokens to logits.
- Method: implement GPT-2 from scratch.
- Resources: "Build a Large Language Model from Scratch" book, LLMs-from-scratch repo.
- Skills gained: tokenization, embeddings, attention, MLP, training loop, generation.

**Level 2 (Intermediate): Architecture breadth**
- Goal: understand multiple architectures and how they differ.
- Method: apply the 12-step workflow to several models (Llama, Gemma, Qwen, etc.).
- Resources: lmg.gallery, LLMs-from-scratch bonus materials, HuggingFace model hub.
- Skills gained: GQA, MLA, SWA, RoPE variants, normalization variants, weight loading.

**Level 3 (Intermediate+): Post-training algorithms**
- Goal: understand RLHF, DPO, GRPO, and distillation.
- Method: implement reinforcement learning on top of a pre-trained base model.
- Resources: "Build a Reasoning Model from Scratch" (book/repo), TRL library.
- Skills gained: reward modeling, policy optimization, preference data.

**Level 4 (Expert): Large-scale training**
- Goal: understand distributed training, parallelism, optimization at scale.
- Method: study open-source training codebases (Chapter 22).
- Resources: Torch Titan, HuggingFace SmallLM3, Neotron 3, Intellect-3.
- Skills gained: data pipeline, distributed training, compute optimization.

### Incremental implementation as a learning tool

The speaker emphasizes the incremental approach: start from an existing implementation
(e.g., GPT-2 from scratch) and modify it to get to a new architecture. This:
- Is faster than reimplementing from scratch each time.
- Forces you to understand what changed between architectures.
- Creates a personal library of implementations.

---

## Code Walkthrough

No code file is provided in this chapter transcript. The chapter is a roadmap and
recommendations chapter.

### A minimal from-scratch GPT-2 style model

This is the starting point the speaker recommends:

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_len: int = 1024):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)
        
        # Causal mask (lower triangular)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(max_len, max_len), diagonal=1).bool()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        # Reshape for multi-head: [B, n_heads, T, head_dim]
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        scores = (q @ k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(self.mask[:T, :T], float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = weights @ v  # [B, n_heads, T, head_dim]
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc2 = nn.Linear(4 * d_model, d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.mlp = MLP(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class GPT2Small(nn.Module):
    """Minimal GPT-2 small implementation."""
    
    def __init__(
        self,
        vocab_size: int = 50257,
        d_model: int = 768,
        n_layers: int = 12,
        n_heads: int = 12,
        max_len: int = 1024,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device)
        
        x = self.embed(input_ids) + self.pos_embed(pos)
        # x: [B, T, d_model]
        
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        logits = self.lm_head(x)
        # logits: [B, T, vocab_size]
        return logits
```

This is the minimal from-scratch baseline. From here, you can modify it to become:
- GPT-2 → Llama: replace learned position embeddings with RoPE, replace LayerNorm
  with RMSNorm, replace GELU MLP with SwiGLU MLP.
- Llama → Gemma 3: replace standard RMSNorm with GemmaRMSNorm, add GQA, add SWA.
- Llama → Qwen 3: add GQA, update RoPE theta, adjust hidden dimensions.

---

## Implementation Details

### Differences between GPT-2 and modern LLMs

| Component | GPT-2 | Modern LLMs (e.g., Llama 3) |
|-----------|-------|----------------------------|
| Position embedding | Learned absolute | RoPE (rotary) |
| Normalization | LayerNorm (post) | RMSNorm (pre) |
| Attention | MHA (all heads) | GQA (fewer KV heads) |
| Activation | GELU | SiLU / SwiGLU |
| KV heads | n_heads | n_kv_heads < n_heads |
| Bias terms | Yes | Typically no |
| Weight tying | Yes | Sometimes |

### The value of loading pre-trained weights

After implementing from scratch, loading GPT-2's pre-trained weights (available from
OpenAI/HuggingFace) and verifying coherent text generation is the ultimate validation.

```python
from transformers import GPT2LMHeadModel

hf_model = GPT2LMHeadModel.from_pretrained("gpt2")

# Copy weights to from-scratch model
my_model = GPT2Small()
# (weight copying logic — maps HF parameter names to from-scratch names)

# Generate text and compare
```

---

## Mermaid Diagrams

### Learning roadmap

```mermaid
flowchart TD
    Start[Start: Python + PyTorch basics] --> L1[Level 1: GPT-2 from scratch]
    L1 --> Verify1[Verify: load pre-trained weights, generate coherent text]
    Verify1 --> L2[Level 2: Apply 12-step workflow to Llama 3, Gemma 3, Qwen 3]
    L2 --> Verify2[Verify: layer-by-layer comparison against transformers]
    Verify2 --> L3A[Level 3A: Fine-tuning and instruction tuning with TRL]
    Verify2 --> L3B[Level 3B: Reasoning from scratch - RLHF, GRPO, distillation]
    L3A --> L4[Level 4: Study open-source training codebases]
    L3B --> L4
    L4 --> Expert[Expert: Custom CUDA kernels, distributed training, pretraining]
```

---

## Debugging Notes

**Problem:** From-scratch GPT-2 does not load HuggingFace weights.
- Weight names differ. HF uses `transformer.h.0.attn.c_attn.weight` (a combined QKV
  projection), while a from-scratch model may use separate Q, K, V modules.
- Solution: write a weight mapping function that splits combined weights.

**Problem:** Implemented model runs but generates repetitive or incoherent text even
with pre-trained weights.
- Check weight loading order (Q, K, V must be loaded in the correct order from the
  combined weight).
- Check position embedding range (GPT-2 positional embeddings are 1024-dimensional;
  ensure you are not loading the wrong slice).

---

## Comparison With Hugging Face Transformers

The from-scratch implementation is a learning tool; transformers is a production tool.
The speaker recommends:
- Use from-scratch for understanding architecture.
- Use transformers for actual fine-tuning, evaluation, and deployment.
- Use TRL for post-training (instruction tuning, RLHF).
- Use Torch Titan or Megatron for large-scale pre-training.

---

## Practical Takeaways

- Start with GPT-2 from scratch. It has all the essential components in a simple form.
- Use the 12-step workflow (Chapter 10) to extend your understanding to modern
  architectures.
- The "Build a Large Language Model from Scratch" book and associated repository are
  the recommended starting points.
- For post-training (reasoning, RLHF), "Build a Reasoning Model from Scratch" covers
  the algorithms side.
- Expert-level understanding requires studying full pre-training codebases (Chapter 22).

---

## Further Work

- Implement the GPT-2 model above and load the `gpt2` weights from HuggingFace.
- Modify it to become a Llama-style model: add RoPE, RMSNorm, SwiGLU.
- Verify each modification with the layer comparison tool (Chapter 07).
- Work through Sebastian Raschka's "Build a Large Language Model from Scratch"
  if you are new to LLM implementations.
