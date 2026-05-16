<div align="center">

# llm-internals

<p>A technical deep-dive into how large language models actually work —<br>
from a bigram model in raw Python to modern production architectures.</p>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Built with Zensical](https://img.shields.io/badge/Built%20with-Zensical-6C47FF?style=flat-square)](https://zensical.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)

</div>

---

## What this is

Two parallel tracks that build on each other:

1. **GPT from scratch** — follows Andrej Karpathy's nanoGPT, building every component by hand: tokenization, self-attention (5 progressive versions), multi-head attention, feedforward layers, residual connections, LayerNorm, dropout, and the full GPT stack.

2. **Modern LLM engineering** — picks up where nanoGPT leaves off: running models locally, reading architecture configs, attention variants used in production (GQA, MLA, SWA), KV-cache design and quantization, agentic frameworks, and building a reasoning model from scratch.

---

## Contents

### Part 1 — GPT from Scratch (`docs/karpathy/`, 30 chapters)

Builds a decoder-only Transformer incrementally, explaining every design decision.

| Chapters | Topics |
| -------- | ------ |
| 00–06 | Shakespeare dataset, tokenization, train/val split, data loader, bigram baseline |
| 07–13 | Self-attention in 4 versions — averaging → matmul → softmax → full scaled dot-product |
| 14–19 | Key intuitions: attention as communication, no spatial bias, encoder vs. decoder, cross-attention, scaling by √d |
| 20–25 | Assembling the Transformer: single block → multi-head → feedforward → residuals → LayerNorm → dropout |
| 26–29 | Transformer taxonomy, nanoGPT walkthrough, GPT-3/RLHF/ChatGPT context, conclusions |

### Part 2 — Modern LLM Engineering (`docs/chapters/`, 24 chapters)

Production knowledge: how real models are built, debugged, and deployed.

| Chapters | Topics |
| -------- | ------ |
| 00–04 | Introduction, running LLMs locally in Python, PyTorch and hardware backends, the training/inference ecosystem |
| 05–10 | Reading model releases and architecture diagrams, model cards and config files, debugging implementations, comparison with HuggingFace Transformers, the Gemma 3 RMSNorm case study, 12-step workflow for understanding new architectures |
| 11–12 | LLM architecture gallery, architecture trends across current models |
| 13–18 | KV-cache motivation, Grouped-Query Attention (GQA), Multi-Head Latent Attention (MLA), Sliding-Window Attention (SWA), sparse/selective attention, KV-cache quantization |
| 19–23 | LLMs in agentic frameworks, getting started from scratch, when to use libraries vs. custom code, open-source training codebases, building a reasoning model |

### Reference (`docs/architecture/`)

Standalone technical references, cross-linked from both tracks.

| Document | Contents |
| -------- | -------- |
| `attention_mechanisms.md` | GQA, MLA, SWA, and sparse attention — mechanics and trade-offs |
| `kv_cache.md` | KV-cache motivation, lifecycle, and quantization techniques |
| `inference_optimization.md` | Batching, quantization, speculative decoding, and serving strategies |
| `model_config_reading.md` | How to read and interpret model config files |
| `llm_architecture_gallery.md` | Side-by-side reference for major model architectures |

---

## Local setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install zensical
zensical serve                # → http://localhost:8000
```
