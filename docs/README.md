# LLM Architecture Documentation

This documentation covers the full content of the video course
**"Was ich beim Implementieren von LLM-Architekturen von Grund auf gelernt habe"**
(YouTube: https://www.youtube.com/watch?v=TXzQ7PGpO6w).

Source material lives in `chapters/` as transcript segments. This `docs/` tree turns those
transcripts into a structured technical reference for developers who want to understand how
modern LLMs are built, configured, debugged, and deployed.

---

## Chapter Documentation

| # | Title | File |
|---|-------|------|
| 00 | Introduction | [00_introduction.md](chapters/00_introduction.md) |
| 01 | Running LLMs Locally in Python | [01_local_llms_in_python.md](chapters/01_local_llms_in_python.md) |
| 02 | What Python Really Means: PyTorch and Hardware Backends | [02_python_pytorch_hardware_backends.md](chapters/02_python_pytorch_hardware_backends.md) |
| 03 | The LLM Ecosystem: Training and Inference Tools | [03_llm_ecosystem_training_inference.md](chapters/03_llm_ecosystem_training_inference.md) |
| 04 | Why Implementation Details Matter | [04_why_implementation_details_matter.md](chapters/04_why_implementation_details_matter.md) |
| 05 | From Model Releases to Architecture Diagrams | [05_model_releases_to_architecture_diagrams.md](chapters/05_model_releases_to_architecture_diagrams.md) |
| 06 | Reading Model Cards and Config Files | [06_reading_model_cards_and_configs.md](chapters/06_reading_model_cards_and_configs.md) |
| 07 | Debugging Architecture Implementations | [07_debugging_architecture_implementations.md](chapters/07_debugging_architecture_implementations.md) |
| 08 | Comparison with Hugging Face Transformers | [08_comparison_with_hf_transformers.md](chapters/08_comparison_with_hf_transformers.md) |
| 09 | The Gemma 3 RMSNorm Example | [09_gemma3_rmsnorm_example.md](chapters/09_gemma3_rmsnorm_example.md) |
| 10 | A 12-Step Workflow for Understanding New Architectures | [10_12step_workflow.md](chapters/10_12step_workflow.md) |
| 11 | The LLM Architecture Gallery | [11_llm_architecture_gallery.md](chapters/11_llm_architecture_gallery.md) |
| 12 | Architecture Trends in Current LLMs | [12_architecture_trends.md](chapters/12_architecture_trends.md) |
| 13 | Motivation for KV Caches | [13_kv_cache_motivation.md](chapters/13_kv_cache_motivation.md) |
| 14 | Grouped-Query Attention | [14_grouped_query_attention.md](chapters/14_grouped_query_attention.md) |
| 15 | Multi-Head Latent Attention | [15_multi_head_latent_attention.md](chapters/15_multi_head_latent_attention.md) |
| 16 | Sliding-Window Attention | [16_sliding_window_attention.md](chapters/16_sliding_window_attention.md) |
| 17 | Sparse and Selective Attention Trends | [17_sparse_selective_attention.md](chapters/17_sparse_selective_attention.md) |
| 18 | KV Cache Quantization | [18_kv_cache_quantization.md](chapters/18_kv_cache_quantization.md) |
| 19 | LLMs in Agentic Software Frameworks | [19_llms_in_agentic_frameworks.md](chapters/19_llms_in_agentic_frameworks.md) |
| 20 | Getting Started with LLMs from Scratch | [20_getting_started_from_scratch.md](chapters/20_getting_started_from_scratch.md) |
| 21 | When to Use Libraries Instead of Custom Code | [21_when_to_use_libraries.md](chapters/21_when_to_use_libraries.md) |
| 22 | Transparent Open-Source Training Codebases | [22_open_source_training_codebases.md](chapters/22_open_source_training_codebases.md) |
| 23 | Building a Reasoning Model from Scratch | [23_building_reasoning_model.md](chapters/23_building_reasoning_model.md) |

---

## Architecture Cross-Reference Docs

| Topic | File |
|-------|------|
| LLM Architecture Gallery | [architecture/llm_architecture_gallery.md](architecture/llm_architecture_gallery.md) |
| Attention Mechanisms (GQA, MLA, SWA, Sparse) | [architecture/attention_mechanisms.md](architecture/attention_mechanisms.md) |
| KV Cache: Motivation, Lifecycle, Quantization | [architecture/kv_cache.md](architecture/kv_cache.md) |
| Inference Optimization | [architecture/inference_optimization.md](architecture/inference_optimization.md) |
| Reading Model Configs | [architecture/model_config_reading.md](architecture/model_config_reading.md) |

---

## How to Use This Documentation

- Start with chapters 00-04 to understand the ecosystem and tooling landscape.
- Chapters 05-10 form a practical workflow for reverse-engineering any new LLM architecture.
- Chapters 11-18 are the technical deep-dives on attention mechanisms and KV-cache strategies.
- Chapters 19-23 cover the practical landscape: agentic frameworks, from-scratch projects, and training codebases.
- The `architecture/` folder contains cross-cutting technical reference material that applies to multiple chapters.

---

## Source

All content is derived from the chapter transcript files located at `../chapters/`.
No content has been invented; all technical claims are grounded in the source transcript.
Where the transcript does not provide code, that is stated explicitly in the corresponding doc.
