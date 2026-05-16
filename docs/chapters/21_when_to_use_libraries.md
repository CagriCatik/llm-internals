# Chapter 21: When to Use Libraries Instead of Custom Code

---

## Purpose

This chapter draws the line between when to use from-scratch implementations (learning)
and when to switch to library-based tools (real projects). The speaker recommends
specific libraries for specific use cases and explains what each provides.

---

## Core Concepts

### The core distinction

From-scratch code:

- Optimal for learning, debugging, and understanding.
- Not suitable for multi-GPU training, production serving, or enterprise use cases.
- Lacks optimizations that library code has accumulated over years.

Library code:

- Optimal for running experiments, fine-tuning, deployment, and production use.
- Abstracts implementation details (which is the drawback for learning).
- Has community support, documentation, and battle-tested edge case handling.

The speaker's advice: **learn with from-scratch, build with libraries.**

### Recommended libraries by use case

**For learning and understanding:**

- From-scratch implementations (Chapters 01-22 of this course).
- LLMs-from-scratch GitHub repository.

**For general fine-tuning and production inference:**

- **Hugging Face Transformers**: covers 200+ architectures, excellent documentation,
  strong community. The speaker calls it "pretty robust" and "covers a lot of use cases."

**For pre-training:**

- **Torch Titan** (Meta / PyTorch team): minimal, clean pre-training codebase.
  Designed for pre-training from scratch. The speaker describes it as "more minimal"
  and "optimized towards pre-training because it doesn't try to do everything."

**For post-training (RLHF, DPO, SFT):**

- **TRL** (Hugging Face): implements PPO, DPO, GRPO, SFT, reward model training.
  Tightly integrated with transformers. The speaker's recommendation for "reinforcement
  learning, the post training."

### The pro level: expensive training codebases

The speaker acknowledges that there is a higher tier — full pre-training codebases
used by research labs:

- These are expensive to run (require large GPU clusters).
- Not practical to train from scratch unless you are an organization determined to
  build your own LLM.
- Still valuable to study the code structure and understand what optimizations are
  made at scale.
- The speaker says these are "mainly for inspiration to see how did other people train
  existing LLMs."

The speaker also notes a creative strategy: take a small from-scratch implementation
(e.g., Gemma 3 270M) and "drop it into the pro context" — plug the from-scratch
implementation into the large-scale training framework to understand how the framework
handles multi-GPU, data pipeline, etc.

---

## Technical Background

### What Hugging Face Transformers provides over from-scratch

| Feature | From-scratch | transformers |
|---------|-------------|-------------|
| Architecture implementations | 1 (your model) | 200+ |
| KV cache variants | Manual | DynamicCache, SlidingWindowCache, QuantizedCache |
| Multi-GPU support | Not provided | Via accelerate |
| Quantization | Not provided | bitsandbytes, GPTQ, AWQ, GGUF |
| Tokenizer | Manual or sentencepiece | AutoTokenizer (covers all formats) |
| Model loading | Manual weight mapping | `from_pretrained()` |
| Generation | Manual loop | `generate()` with beam search, sampling, etc. |
| Data loading | Manual | datasets library integration |

### What Torch Titan provides

Torch Titan (<https://github.com/pytorch/torchtitan>) is a clean PyTorch pre-training
reference implementation. It provides:

- Distributed training (FSDP, tensor parallel, pipeline parallel).
- Efficient data loading.
- Gradient checkpointing.
- torch.compile integration.
- Logging and checkpointing.

It is deliberately minimal — it does not try to support 200 architectures. It focuses
on doing pre-training correctly for a small set of models.

### What TRL provides

TRL (Transformer Reinforcement Learning, <https://github.com/huggingface/trl>) provides:

- SFTTrainer: supervised fine-tuning.
- DPOTrainer: Direct Preference Optimization.
- PPOTrainer: Proximal Policy Optimization.
- GRPOTrainer: Group Relative Policy Optimization (used in DeepSeek R1).
- RewardTrainer: Training reward models.

TRL wraps transformers models and handles the complex training loops that would
otherwise require hundreds of lines of custom code.

---

## Code Walkthrough

No code file is provided in this chapter transcript.

### Example: switching from from-scratch to transformers for fine-tuning

After understanding the architecture via from-scratch implementation:

```python
# From-scratch: understand the architecture
class MyGemma3(nn.Module):
    def __init__(self, config):
        ...  # full custom implementation

# Library: do the actual fine-tuning
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from datasets import load_dataset

# Load pre-trained model (via transformers, not from-scratch)
model = AutoModelForCausalLM.from_pretrained(
    "google/gemma-3-1b",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-1b")

# Load dataset
dataset = load_dataset("tatsu-lab/alpaca", split="train[:1000]")

# Fine-tune with SFT
training_args = TrainingArguments(
    output_dir="./finetuned-gemma3",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    learning_rate=2e-5,
    bf16=True,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=training_args,
)
trainer.train()
```

### Example: Torch Titan for pre-training

A simplified Torch Titan training loop structure:

```python
# Torch Titan style (simplified)
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

# Initialize distributed training
dist.init_process_group("nccl")
local_rank = dist.get_rank()

# Wrap model in FSDP for multi-GPU training
model = MyModel(config)
model = FSDP(model, device_id=local_rank)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

# Training loop
for batch in dataloader:
    input_ids = batch["input_ids"].to(local_rank)
    labels = batch["labels"].to(local_rank)
    
    logits = model(input_ids)
    loss = F.cross_entropy(logits.view(-1, vocab_size), labels.view(-1))
    
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

---

## Implementation Details

### When from-scratch is appropriate

| Scenario | Use from-scratch? | Notes |
|----------|------------------|-------|
| Learning attention mechanisms | Yes | Core learning tool |
| Debugging architecture differences | Yes | Essential for Chapter 07 workflow |
| Understanding a specific new model | Yes | Apply 12-step workflow |
| Fine-tuning a model for a task | No | Use TRL + transformers |
| Pre-training from scratch | No | Use Torch Titan or similar |
| Serving a model in production | No | Use vLLM or SGLang |
| Running locally for chat | No | Use Ollama |
| Research paper experiments | Sometimes | Depends on novelty |

### When to contribute back

If your from-scratch implementation implements a new architecture that is not yet in
transformers, you can contribute it. The transformers library accepts contributions
through the modular architecture pattern. This creates a virtuous cycle: you learn
by implementing from scratch, then the community benefits from the implementation.

---

## Mermaid Diagrams

### Tool selection by use case

```mermaid
flowchart TD
    Goal{What is your goal?} --> Learning["Learning / Understanding"]
    Goal --> FineTune["Fine-tuning an existing model"]
    Goal --> PreTrain["Pre-training from scratch"]
    Goal --> PostTrain["Post-training / RLHF"]
    Goal --> Serving["Production serving"]
    Goal --> Local["Local inference"]
    
    Learning --> FromScratch["From-scratch code + LLMs-from-scratch repo"]
    FineTune --> HFT["Hugging Face Transformers + PEFT"]
    PreTrain --> TorchTitan["Torch Titan / Megatron-LM"]
    PostTrain --> TRL["TRL - SFTTrainer, DPOTrainer, GRPOTrainer"]
    Serving --> vLLM["vLLM / SGLang"]
    Local --> Ollama["Ollama / llama.cpp / MLX"]
```

---

## Debugging Notes

**Problem:** TRL trainer crashes with OOM on a single GPU.

- Use gradient checkpointing: `model.gradient_checkpointing_enable()`.
- Use quantized loading: `load_in_4bit=True` via bitsandbytes.
- Reduce `per_device_train_batch_size` and increase `gradient_accumulation_steps`.

**Problem:** Torch Titan training is slower than expected.

- Check that `torch.compile` is enabled.
- Check FSDP sharding strategy (`FULL_SHARD` vs `SHARD_GRAD_OP`).
- Profile with `torch.profiler` to find the bottleneck.

**Problem:** transformers model has different behavior than from-scratch model.

- This is expected if the weights have not been loaded or the implementation differs.
  Use the layer-by-layer comparison from Chapter 07 to identify the difference.

---

## Comparison With Hugging Face Transformers

This chapter is about when to use transformers, so the comparison is explicit:

**Use transformers when:**

- You want to fine-tune a model that exists on the Hub.
- You need KV cache management, multi-GPU, or quantization handled automatically.
- You are running standard inference and do not need to debug internals.

**Use from-scratch when:**

- You are studying a specific architecture.
- You are implementing a new architecture variant.
- You are debugging why outputs differ between implementations.
- You are learning the internals for pedagogical purposes.

---

## Practical Takeaways

- Learning → from-scratch.
- Everything else → libraries.
- transformers: most versatile, covers 200+ architectures, best for fine-tuning.
- TRL: post-training (RLHF, DPO, SFT).
- Torch Titan: pre-training at scale.
- vLLM/SGLang: production serving.
- Ollama: local consumer inference.
- The pro-level codebases (Megatron, Intellect, SmallLM3) are for inspiration and
  study, not for individual use without significant compute.

---

## Further Work

- Install TRL and run the SFT example on a small model (GPT-2 or Gemma 3 270M).
- Compare the memory and speed of transformers with 4-bit quantization vs your
  from-scratch implementation in float16.
- Read the Torch Titan documentation and understand what FSDP provides over
  DataParallel.
- Study the TRL GRPOTrainer to understand how DeepSeek R1-style training is implemented.
