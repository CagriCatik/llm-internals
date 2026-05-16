# Chapter 01: Running LLMs Locally in Python

---

## Purpose

This chapter demonstrates that a functional, chat-capable LLM can run entirely on a
consumer laptop using Python and PyTorch — no cloud API, no special hardware required
for small models. It introduces the tools involved: PyTorch, Chainlit, and the speaker's
own from-scratch LLM implementation.

---

## Core Concepts

### Small but capable models

The demo uses a very small LLM (from the speaker's "Build a Reasoning Model from
Scratch" repository). Small here means something in the range of tens of millions to a
few hundred million parameters — small enough to run quickly on a CPU or integrated GPU.
The model is described as "100% Python/PyTorch" which GitHub classifies as 100% Python
because PyTorch is a Python library (even though under the hood it calls C++ and CUDA).

### Chainlit

[Chainlit](https://github.com/Chainlit/chainlit) is an open-source Python library for
building ChatGPT-like interfaces around arbitrary Python LLM implementations. It handles
the web UI, streaming display, and message history. It is not part of the LLM itself —
it is a UI harness that sits in front of the Python inference code.

The interface layer for local LLM demos typically looks like this:

```
User browser <-> Chainlit server (Python) <-> LLM inference (Python/PyTorch)
```

Chainlit handles HTTP, WebSockets, and streaming. The LLM inference code handles
tokenization, model forward pass, and sampling.

### TypeScript mention

The speaker notes that the interface uses Python and TypeScript. Chainlit's web frontend
is built in TypeScript/React, but from the developer's perspective, only the Python API
matters.

---

## Technical Background

Running an LLM locally requires:

1. **Model weights** — downloaded from the Hugging Face Hub or a similar source, stored
   locally (typically in safetensors format).
2. **Tokenizer** — converts text to integer token IDs and back. Must match the model
   exactly.
3. **Model code** — the PyTorch `nn.Module` that implements the architecture.
4. **Inference loop** — autoregressively generates tokens one at a time.

For a small model on CPU, inference speed is limited by:
- The number of parameters (more parameters = more FLOPs per token)
- The batch size (typically 1 for local chat)
- The sequence length (KV cache grows linearly with context length)

A model with ~270M parameters (Gemma 3 nano scale) can produce tokens at several
tokens/second on a modern CPU.

---

## Code Walkthrough

No code file is provided in the chapter transcript. The speaker references a demo running
live but does not show source code in this segment.

The referenced project is described as coming from the "Build a Reasoning Model from
Scratch" repository (Sebastian Raschka's public GitHub). A minimal local inference loop
in that style would look like this:

```python
import torch
from model import MyLLM          # from-scratch PyTorch nn.Module
from tokenizer import Tokenizer  # wraps a sentencepiece or tiktoken tokenizer

model = MyLLM.from_pretrained("path/to/weights")
model.eval()

tokenizer = Tokenizer("path/to/tokenizer.model")

def generate(prompt: str, max_new_tokens: int = 200) -> str:
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    # input_ids shape: [1, seq_len]

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(input_ids)
            # logits shape: [1, seq_len, vocab_size]
            next_token_logits = logits[:, -1, :]
            # next_token_logits shape: [1, vocab_size]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            # next_token shape: [1, 1]
            input_ids = torch.cat([input_ids, next_token], dim=1)
            if next_token.item() == tokenizer.eos_id:
                break

    return tokenizer.decode(input_ids[0].tolist())
```

This is greedy decoding (argmax). Real implementations add temperature, top-k, top-p
sampling, repetition penalties, and a KV cache (see Chapter 13).

---

## Implementation Details

### Tensor shapes at each step

| Stage | Tensor | Shape | Notes |
|-------|--------|-------|-------|
| Tokenizer output | `input_ids` | `[1, seq_len]` | batch=1 for local inference |
| Model output | `logits` | `[1, seq_len, vocab_size]` | full logits for all positions |
| Next-token logits | `next_token_logits` | `[1, vocab_size]` | only last position matters |
| Selected token | `next_token` | `[1, 1]` | scalar wrapped in tensor |
| Updated input | `input_ids` | `[1, seq_len+1]` | grows by 1 each step |

### Greedy vs sampled decoding

- `torch.argmax`: deterministic, picks the highest probability token every time.
- `torch.multinomial(probs, 1)`: stochastic sampling, enables varied outputs.

### Device placement

For a local CPU run:
```python
model = model.to("cpu")
input_ids = input_ids.to("cpu")
```

For CUDA:
```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
input_ids = input_ids.to(device)
```

The device must be consistent between model parameters and input tensors. Mixing devices
raises a `RuntimeError`.

---

## Mermaid Diagrams

### Local LLM inference stack

```mermaid
flowchart TD
    A[Python Application / Chainlit] --> B[Tokenizer]
    B --> C[PyTorch Model - nn.Module]
    C --> D[Hardware Backend]
    D --> E[CPU libtorch C++ / CUDA / ROCm / MPS]
    C --> F[Logits - shape: batch x seq x vocab]
    F --> G[Sampler - argmax or multinomial]
    G --> H[Next Token ID]
    H --> B
    H --> I[Generated Text - after decode]
```

---

## Debugging Notes

**Problem:** Model generates garbage on CPU even with correct weights.
- Check that the tokenizer's vocabulary exactly matches the model's embedding layer size.
- Check that the `eos_id` is correct — using the wrong EOS token ID will cause the loop
  to never terminate or terminate too early.

**Problem:** `RuntimeError: Expected all tensors to be on the same device`.
- All of `model.parameters()`, `input_ids`, and any attention masks must be on the same
  device. Use `.to(device)` consistently.

**Problem:** Very slow generation on CPU.
- This is expected for large models. Use `torch.compile(model)` (PyTorch 2.x) to speed
  up CPU inference with torch.inductor.
- Alternatively, use llama.cpp or Ollama for production-grade local inference.

---

## Comparison With Hugging Face Transformers

The Hugging Face `transformers` equivalent of the above loop:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-1b")
model = AutoModelForCausalLM.from_pretrained("google/gemma-3-1b")

inputs = tokenizer("Explain how an LLM works", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=200)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

Differences:
- `transformers` handles KV caching automatically inside `generate()`.
- `transformers` supports beam search, repetition penalty, and other sampling strategies.
- The from-scratch version exposes the internal tensor shapes at every step.
- The from-scratch version requires you to implement the KV cache manually.

---

## Practical Takeaways

- Running a small LLM locally in Python is feasible on a consumer laptop.
- The Python-facing API is thin. The actual computation is in C++/CUDA.
- Chainlit is a convenient UI layer — it is not part of the LLM.
- Token-by-token autoregressive generation is the universal inference pattern.
- The key tensor to understand: `logits` of shape `[batch, seq_len, vocab_size]`.

---

## Further Work

- Set up Chainlit locally and connect it to a small model (e.g., Gemma 3 270M via
  `transformers`).
- Implement a minimal autoregressive loop from scratch without using
  `model.generate()`.
- Add temperature sampling: `probs = torch.softmax(logits / temperature, dim=-1)`.
- Measure tokens-per-second on CPU vs CUDA for a given model size.
