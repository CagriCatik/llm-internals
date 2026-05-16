# Chapter 00: Introduction

---

## Purpose

This chapter establishes the four goals of the course and frames the entire talk as a
practical engineering perspective on LLMs — not a theory lecture, not a product demo,
but a walkthrough of what you actually learn by writing LLM code.

---

## Core Concepts

The speaker identifies four topics the talk will cover:

1. **Defining what "running LLMs in Python" means.** This is less obvious than it sounds.
   Python is the interface, but the actual computation happens in C++, CUDA, ROCm, or
   Apple Metal. Chapter 02 goes deep on this.

2. **What you can learn by implementing LLM architectures yourself.** The central thesis
   is that code reveals architectural details that papers and blog posts omit. If you
   implement an architecture from scratch and compare it layer-by-layer against a
   reference implementation, you get ground truth about how the model works.

3. **Current LLM architecture trends.** The talk surveys the landscape of 50+ modern
   architectures and identifies the dominant engineering themes (primarily KV-cache
   reduction strategies).

4. **Getting-started tips: a practical roadmap from beginner to expert.** Open-source
   projects, books, and codebases that form a learning path.

---

## Technical Background

The talk is framed around **open-weight models** specifically. Closed models (ChatGPT,
Claude, Gemini) cannot be studied at this level because the weights and code are
proprietary. Open-weight models (Gemma, Llama, Qwen, DeepSeek, etc.) are uploaded to
the Hugging Face Model Hub with:

- Model weights (safetensors or .bin files)
- A `config.json` that specifies architecture hyperparameters
- Tokenizer files
- A model card (README on the Hub)
- Source code in the `transformers` library

This combination makes it possible to do what this course teaches: inspect the config,
read the code, reimplement from scratch, and validate against the reference.

---

## Code Walkthrough

No code is presented in chapter 00. The speaker shows a live demo of a small LLM running
locally in a Chainlit-based chat interface as a motivating example. That demo comes from
the speaker's "Build a Reasoning Model from Scratch" repository.

There is no code in `chapters/01_00-00_Einleitung.md` beyond the transcript.

---

## Implementation Details

Not applicable to this chapter. See Chapter 01 for the first code-grounded material.

---

## Mermaid Diagrams

The overall course structure:

```mermaid
flowchart LR
    A[Define Python/PyTorch] --> B[Learn from Scratch Implementations]
    B --> C[Survey Architecture Trends]
    C --> D[Getting Started Roadmap]
```

---

## Practical Takeaways

- The course is about open-weight models. Closed-source models are out of scope by
  definition.
- The core argument: implementing an LLM from scratch is the highest-fidelity way to
  understand it, because code that produces correct outputs is definitionally correct.
- Trend analysis is grounded in a gallery of 50+ real architectures, not speculation.

---

## Further Work

- Bookmark the YouTube video for timestamp navigation: https://www.youtube.com/watch?v=TXzQ7PGpO6w
- Familiarize yourself with the Hugging Face Model Hub before Chapter 06.
- If you are new to PyTorch, review tensor basics before Chapter 02.
