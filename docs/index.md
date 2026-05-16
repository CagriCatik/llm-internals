---
icon: lucide/cpu
---

# LLM Internals

Developer reference for LLM architecture implementation: how modern language models are built,
configured, debugged, and deployed — from tokenisation and attention mechanisms to
reasoning models and agentic frameworks.

---

## Recommended Reading Path

!!! tip "Start here"
    Follow the **implementation track** to build intuition before studying production variants:

    1. **[GPT from Scratch](karpathy/00_intro_chatgpt_transformers_nanogpt.md)** (karpathy/00–29) —
       raw text → character tokenisation → bigram baseline → self-attention → multi-head attention →
       feedforward → residual connections → LayerNorm → dropout → a fully trained decoder-only Transformer.
       The mathematical vocabulary for everything that follows is established here.
    2. **[Ecosystem & Tooling](chapters/00_introduction.md)** (chapters/00–04) —
       running open-weight models locally, hardware backends (CUDA / ROCm / MPS / CPU),
       the training-vs-inference tooling split, why reading source code beats reading documentation.
    3. **[Reverse-Engineering Workflow](chapters/05_model_releases_to_architecture_diagrams.md)** (chapters/05–10) —
       turning a model release into an architecture diagram, reading `config.json`, debugging
       layer shapes, the 12-step method applied to Gemma 3.
    4. **[Attention Variants & KV-Cache](chapters/11_llm_architecture_gallery.md)** (chapters/11–18) —
       GQA, MLA, sliding-window attention, sparse/selective attention, KV-cache quantisation.
       Meaningful only once self-attention is understood at the implementation level.
    5. **[Applied & Advanced Topics](chapters/19_llms_in_agentic_frameworks.md)** (chapters/19–23) —
       agentic tool-use loops, training from scratch, open-source training codebases,
       GRPO and distillation for reasoning models.
    6. **Architecture Reference** — cross-cutting reference tables; useful at any stage.

---

## Chapter Overview

| # | Chapter | Topics |
| --- | --- | --- |
| 00 | [Introduction](chapters/00_introduction.md) | Scope, open-weight framing |
| 01 | [Running LLMs Locally](chapters/01_local_llms_in_python.md) | Tokenizer → model → sampler |
| 02 | [PyTorch & Hardware Backends](chapters/02_python_pytorch_hardware_backends.md) | CUDA, ROCm, MPS, CPU |
| 03 | [LLM Ecosystem](chapters/03_llm_ecosystem_training_inference.md) | Training vs inference tooling |
| 04 | [Why Implementation Details Matter](chapters/04_why_implementation_details_matter.md) | Code as ground truth |
| 05 | [Model Releases to Architecture Diagrams](chapters/05_model_releases_to_architecture_diagrams.md) | Manual reverse-engineering |
| 06 | [Reading Model Cards & Configs](chapters/06_reading_model_cards_and_configs.md) | config.json field reference |
| 07 | [Debugging Architecture Implementations](chapters/07_debugging_architecture_implementations.md) | Layer-by-layer harness |
| 08 | [Comparison with HF Transformers](chapters/08_comparison_with_hf_transformers.md) | Abstractions vs exposure |
| 09 | [Gemma 3 RMSNorm Example](chapters/09_gemma3_rmsnorm_example.md) | Full implementation, bug walk |
| 10 | [12-Step Workflow](chapters/10_12step_workflow.md) | Repeatable architecture method |
| 11 | [LLM Architecture Gallery](chapters/11_llm_architecture_gallery.md) | Component variation matrix |
| 12 | [Architecture Trends](chapters/12_architecture_trends.md) | KV-cache scaling, trend timeline |
| 13 | [KV Cache Motivation](chapters/13_kv_cache_motivation.md) | Prefill/decode, KVCache class |
| 14 | [Grouped-Query Attention](chapters/14_grouped_query_attention.md) | GQA shapes, expand logic |
| 15 | [Multi-Head Latent Attention](chapters/15_multi_head_latent_attention.md) | Compression concept, MLA code |
| 16 | [Sliding-Window Attention](chapters/16_sliding_window_attention.md) | Banded masks, eviction cache |
| 17 | [Sparse & Selective Attention](chapters/17_sparse_selective_attention.md) | Learned selection, Mamba, hybrid |
| 18 | [KV Cache Quantization](chapters/18_kv_cache_quantization.md) | Compression math, QuantizedKVCache |
| 19 | [LLMs in Agentic Frameworks](chapters/19_llms_in_agentic_frameworks.md) | Agentic loop, tool use |
| 20 | [Getting Started from Scratch](chapters/20_getting_started_from_scratch.md) | GPT-2 baseline, roadmap |
| 21 | [When to Use Libraries](chapters/21_when_to_use_libraries.md) | Decision table, SFTTrainer |
| 22 | [Open-Source Training Codebases](chapters/22_open_source_training_codebases.md) | Four codebases profiled |
| 23 | [Building a Reasoning Model](chapters/23_building_reasoning_model.md) | GRPO, distillation, scaling |

---

## Architecture Reference

| Topic | Description |
| --- | --- |
| [Attention Mechanisms](architecture/attention_mechanisms.md) | GQA, MLA, SWA, Sparse — unified reference |
| [KV Cache](architecture/kv_cache.md) | Lifecycle, memory formulas, quantization |
| [Inference Optimization](architecture/inference_optimization.md) | Hardware backends, serving, FlashAttention |
| [Model Config Reading](architecture/model_config_reading.md) | Field reference, config parser |
| [LLM Architecture Gallery](architecture/llm_architecture_gallery.md) | Universal template, component matrix |

---

## Karpathy: GPT from Scratch

Step-by-step implementation of a decoder-only Transformer following the nanoGPT codebase —
from raw character data through a fully trained language model. Each chapter corresponds to one
incremental code change, making the causal chain from design decision to loss curve explicit.

| # | Chapter | Topics |
| --- | --- | --- |
| 00 | [Intro: ChatGPT, Transformers, nanoGPT](karpathy/00_intro_chatgpt_transformers_nanogpt.md) | ChatGPT overview, Transformer paper, nanoGPT, Tiny Shakespeare |
| 01 | [Reading and Exploring the Data](karpathy/01_reading_exploring_data.md) | Dataset loading, vocabulary extraction, vocab_size |
| 02 | [Tokenization, Train/Val Split](karpathy/02_tokenization_train_val_split.md) | Character tokeniser, encode/decode, 90/10 split |
| 03 | [Data Loader: Batches of Chunks](karpathy/03_data_loader_batches.md) | get_batch, block_size, batch_size, packed examples |
| 04 | [Bigram Language Model](karpathy/04_bigram_language_model.md) | nn.Embedding, cross-entropy, generate loop |
| 05 | [Training the Bigram Model](karpathy/05_training_bigram_model.md) | AdamW, training loop, loss trajectory |
| 06 | [Port to Script](karpathy/06_port_to_script.md) | estimate_loss, model.eval/train, GPU support |
| 07 | [Self-Attention v1: Averaging](karpathy/07_self_attention_v1_averaging.md) | Bag-of-words, causal constraint, for-loop |
| 08 | [Self-Attention Trick: Matmul](karpathy/08_self_attention_trick_matmul.md) | Lower-triangular matmul, torch.tril, weighted sum |
| 09 | [Self-Attention v2: Matrix Multiply](karpathy/09_self_attention_v2_matmul.md) | Vectorised averaging, torch.allclose verification |
| 10 | [Self-Attention v3: Softmax](karpathy/10_self_attention_v3_softmax.md) | masked_fill(-inf), softmax normalisation |
| 11 | [Minor Code Cleanup](karpathy/11_minor_code_cleanup.md) | n_embed, lm_head, embedding/logit separation |
| 12 | [Positional Encoding](karpathy/12_positional_encoding.md) | position_embedding_table, arange, context crop |
| 13 | [Self-Attention v4: The Crux](karpathy/13_self_attention_v4_crux.md) | Head class, Q/K/V projections, tril buffer |
| 14 | [Note 1: Attention as Communication](karpathy/14_note1_attention_as_communication.md) | Directed graph, weighted sum, data-dependent edges |
| 15 | [Note 2: No Notion of Space](karpathy/15_note2_no_notion_of_space.md) | Permutation invariance, set of vectors, positional fix |
| 16 | [Note 3: No Cross-Batch Communication](karpathy/16_note3_no_cross_batch_communication.md) | Batch independence, batched matmul, data parallelism |
| 17 | [Note 4: Encoder vs. Decoder Blocks](karpathy/17_note4_encoder_vs_decoder_blocks.md) | Causal mask, one-line difference, use cases |
| 18 | [Note 5: Self/Cross-Attention](karpathy/18_note5_self_cross_attention.md) | Self-attention, cross-attention, rectangular wei |
| 19 | [Note 6: Scaled Attention](karpathy/19_note6_scaled_attention.md) | 1/sqrt(head_size), variance control, softmax sharpening |
| 20 | [Inserting Attention Block](karpathy/20_inserting_attention_block.md) | Single Head integration, context crop in generate |
| 21 | [Multi-Headed Self-Attention](karpathy/21_multi_headed_self_attention.md) | MultiHeadAttention, nn.ModuleList, concat + proj |
| 22 | [Feedforward Layers](karpathy/22_feedforward_layers.md) | FeedForward, 4× expansion, ReLU, per-token |
| 23 | [Residual Connections](karpathy/23_residual_connections.md) | Block class, x = x + sublayer(x), gradient highway |
| 24 | [LayerNorm](karpathy/24_layernorm.md) | nn.LayerNorm, pre-norm, BatchNorm comparison |
| 25 | [Scaling Up + Dropout](karpathy/25_scaling_up_dropout.md) | n_embed=384, n_head=6, n_layer=6, nn.Dropout |
| 26 | [Encoder/Decoder/Both](karpathy/26_encoder_decoder_transformer_types.md) | Transformer taxonomy, decoder-only rationale |
| 27 | [nanoGPT Walkthrough](karpathy/27_nanogpt_walkthrough.md) | Batched MHA, 4D tensors, c_attn, GELU |
| 28 | [ChatGPT, GPT-3, RLHF](karpathy/28_chatgpt_gpt3_rlhf.md) | Pretraining, SFT, reward model, PPO |
| 29 | [Conclusions](karpathy/29_conclusions.md) | Summary, exercises, what's next |
