# Chapter 22: Transparent Open-Source Training Codebases

---

## Purpose

This chapter profiles four specific open-source training codebases that are both
transparent (full code is public) and demonstrably successful (the models they
produced are competitive). These are the "pro-level" resources for understanding
how real LLMs are trained at scale.

---

## Core Concepts

### Why only four codebases?

The speaker's filtering criterion:
1. **Transparent**: The full training code is public on GitHub, not just weights.
2. **Successful**: The models produced by this code are competitive — they work, so
   the code works.

Most companies share weights but keep training recipes proprietary. These four are
exceptions: they share both weights and training code, with strong results.

> "There's an infinite number of codebases out there but for those we really know,
> well, they resulted in good models so they must be working well right?"

### The four codebases

**1. Llama 3 (LNAI / Meta)**
- Model: ~32 billion parameter model.
- Codebase: available on GitHub (Meta's research repositories).
- Notes: Large-scale pretraining with full data pipeline, parallelism, and optimization
  details. One of the most detailed publicly available training setups.

**2. HuggingFace SmallLM3**
- Model: SmallLM3 — a competitive small model (exact size not specified in transcript).
- Codebase: uses HuggingFace's own libraries (TRL, transformers).
- Notes: The speaker describes it as "really good model for its size" and highlights
  that it "mostly uses the Hugging Face libraries like TRL but they have a very good
  documentation too where they talk through" the training process.

**3. PRIMA (custom PyTorch codebase)**
- The speaker contrasts this with SmallLM3: "they have more like their own codebase
  in PyTorch pure PyTorch not using Hugging Face tools so it's like different really
  different implementations and they're very specific to their model."
- Notable for being a lean, model-specific implementation without framework abstraction.

**4. Intellect-3**
- Described as "more like a post-training of an existing architecture."
- Focuses on post-training: instruction tuning, RLHF, or similar.
- Built on top of a pre-trained base model.

**5. Neotron 3 (NVIDIA, based on Megatron)**
- The speaker mentions Neotron 3 is "based on Megatron that's a really good model
  right now."
- Megatron-LM is NVIDIA's distributed training framework, used for models requiring
  thousands of GPUs.
- Neotron 3 shows that the Megatron codebase can produce competitive models.

Note: The chapter title says "four" but the speaker discusses at least five examples.
SmallLM3 and the custom PyTorch codebase may be treated as two variants of one entry.

---

## Technical Background

### What makes a training codebase "transparent"

Full transparency requires:
1. **Training code**: the model architecture, data pipeline, optimizer configuration,
   and distributed training setup.
2. **Model weights**: released publicly.
3. **Training data description**: at minimum, what datasets were used.
4. **Hyperparameters**: batch size, learning rate schedule, token budget.
5. **Evaluation**: benchmark results with reproducible methodology.

Most companies provide (2) and (5). The codebases in this chapter provide all five.

### Training stack components

A production training codebase includes:

| Component | What it does |
|-----------|-------------|
| Model architecture | The transformer implementation |
| Tokenizer | Byte-pair encoding (BPE) or SentencePiece |
| Data pipeline | Loading, tokenizing, and batching training text |
| Distributed training | FSDP, tensor parallel, pipeline parallel |
| Mixed precision | bfloat16/float16 with float32 accumulation |
| Gradient clipping | Prevents gradient explosion |
| Learning rate schedule | Warmup + cosine decay or similar |
| Checkpointing | Saving model state periodically |
| Evaluation | Perplexity on held-out data, benchmark evaluation |

### Megatron-LM for Neotron 3

Megatron-LM (NVIDIA) is the de facto standard for training 10B+ parameter models.
It implements:
- **Tensor parallelism**: splits individual weight matrices across GPUs.
- **Pipeline parallelism**: splits layers across GPUs.
- **Sequence parallelism**: splits the sequence dimension across GPUs.
- **Optimized CUDA kernels**: custom fused attention, layer norm, etc.
- **Flash Attention integration**: for memory-efficient attention.

These optimizations allow training models with trillions of parameters efficiently,
which would be impossible with standard PyTorch DataParallel.

---

## Code Walkthrough

No code file is provided in this chapter transcript. The chapter is a resource guide.

### Example: what to look for in a training codebase

When studying a training codebase for the first time:

```
Step 1: Find the model architecture definition file.
        Look for: "class XXXForCausalLM" or "class TransformerModel"
        
Step 2: Find the training loop.
        Look for: "loss.backward()", "optimizer.step()"
        
Step 3: Find the data pipeline.
        Look for: "DataLoader", "Dataset", tokenizer calls
        
Step 4: Find the distributed training setup.
        Look for: "FSDP", "DistributedDataParallel", "dist.init_process_group"
        
Step 5: Find the configuration system.
        Look for: JSON/YAML config files, argument parsers
        
Step 6: Find the evaluation pipeline.
        Look for: benchmark evaluation scripts, perplexity computation
```

### Connecting from-scratch to pro codebases

The speaker's creative strategy:

```python
# The small from-scratch model
from my_gemma3 import MyGemma3

# Create a small version for testing
small_config = {
    "num_hidden_layers": 18,
    "hidden_size": 1152,
    "num_attention_heads": 8,
    ...
}
model = MyGemma3(small_config)

# Now plug it into a Torch Titan style training loop
# to understand how the framework handles:
# - data loading
# - gradient accumulation
# - checkpointing
# - multi-GPU distribution (even if you only have one GPU for testing)

from torchtitan.train import Trainer

trainer = Trainer(
    model=model,  # your from-scratch model!
    config=titan_config,
    dataset=your_dataset,
)
trainer.train()
```

This approach lets you understand the production framework without needing a
production-scale GPU cluster.

---

## Implementation Details

### Differences between small from-scratch and production training

| Aspect | From-scratch | Production |
|--------|-------------|-----------|
| Model size | 270M-7B | 7B-100B+ |
| Training tokens | 1B-10B | 1T-15T+ |
| GPUs | 1-8 | 1,000-32,000 |
| Data pipeline | Simple local files | Streaming from object storage |
| Distributed | DataParallel | FSDP + tensor/pipeline parallel |
| Precision | float32 or float16 | bfloat16 with float32 master weights |
| Optimizer | AdamW | AdamW with weight decay, gradient clipping |
| LR schedule | Constant or simple cosine | Warmup + cosine with restarts |
| Checkpointing | Manual | Automated with disaster recovery |

### The "drop in" experiment

The speaker specifically recommends taking your Gemma 3 270M from-scratch
implementation and dropping it into the Torch Titan pre-training loop:

- This tests whether your architecture implementation is compatible with the framework.
- It exposes multi-GPU distribution bugs that don't appear on a single GPU.
- It shows you how data pipelines interact with model architecture.
- It gives you a feel for the performance profile (tokens/second, memory usage).

---

## Mermaid Diagrams

### Transparency spectrum of LLM releases

```mermaid
flowchart LR
    Closed["Closed - ChatGPT, Claude, Gemini - no weights, no code"] 
    OpenWeights["Open weights only - most open-weight models"]
    OpenCode["Open weights + training code - the four codebases in this chapter"]
    FullTransparency["Full: weights + code + data - rare, academic"]
    
    Closed --> OpenWeights --> OpenCode --> FullTransparency
    style OpenCode fill:#d4edda
```

### Training codebase comparison

```mermaid
flowchart TD
    subgraph Llama3
        L_arch[Architecture in PyTorch] --> L_scale[Multi-GPU FSDP+TP]
        L_scale --> L_data[Large-scale data pipeline]
    end
    
    subgraph SmallLM3
        S_arch[Architecture via transformers] --> S_hf[HuggingFace TRL]
        S_hf --> S_doc[Excellent documentation]
    end
    
    subgraph Neotron3
        N_arch[Architecture via Megatron] --> N_megatron[Megatron-LM parallelism]
        N_megatron --> N_custom[Custom CUDA kernels]
    end
    
    subgraph Intellect3
        I_base[Pre-trained base model] --> I_post[Post-training pipeline]
        I_post --> I_rl[RLHF / DPO]
    end
```

---

## Debugging Notes

**Problem:** Cannot run training codebase locally due to hardware requirements.
- Study the code without running it. Read the architecture, data pipeline, and
  distributed training setup as documentation.
- Run the single-GPU version if available (often codebases have a "debug" or "toy"
  mode).

**Problem:** Codebase is complex and hard to navigate.
- Start at the entry point (typically `train.py`).
- Find the model forward pass (the loss computation).
- Find the optimizer step.
- Find the data loading.
- Everything else is supporting infrastructure.

**Problem:** Your from-scratch model breaks when dropped into a production training
loop.
- Check for missing properties expected by the framework (e.g., `model.config`,
  `model.parameters()` returning correct groups).
- Check for incompatible parameter naming conventions.
- The FSDP wrapper requires `nn.Module` with standard PyTorch conventions.

---

## Comparison With Hugging Face Transformers

- SmallLM3 is explicitly HuggingFace-ecosystem-based. Its training uses `transformers`
  + `TRL` + `datasets`. This makes it the most accessible of the four for developers
  already familiar with the HuggingFace ecosystem.
- Llama 3's training codebase is more custom. It uses PyTorch directly with custom
  distributed primitives.
- Neotron 3 (Megatron-based) is the most complex and most distant from the
  `transformers` API.
- Intellect-3 sits between: it likely uses some HuggingFace tools for the base model
  but custom post-training code.

---

## Practical Takeaways

- Study the four listed codebases to understand what production LLM training looks like.
- SmallLM3 is the most accessible because it uses HuggingFace tools.
- Neotron 3 (Megatron-based) is the most instructive for large-scale distributed training.
- The "drop in" experiment (plug your from-scratch model into a pro training loop)
  is an effective way to understand the framework without needing large compute.
- These codebases are valuable as reference implementations, not as tutorials.
  You will need to read them, not just run them.

---

## Further Work

- Fork the SmallLM3 training code and study the data pipeline.
- Clone Torch Titan and run the single-GPU "toy" training example.
- Read the Megatron-LM paper (Shoeybi et al., 2019) to understand tensor parallelism
  before studying the Neotron 3 codebase.
- Compare the optimizer configurations (learning rate schedule, weight decay, gradient
  clipping) across the four codebases. Do they converge on similar configurations?
