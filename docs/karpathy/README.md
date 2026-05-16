# GPT from Scratch — Chapter Index

Technical documentation for Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out" lecture.

---

| # | File | Title |
|---|---|---|
| 00 | [00_intro_chatgpt_transformers_nanogpt.md](00_intro_chatgpt_transformers_nanogpt.md) | Intro: ChatGPT, Transformers, nanoGPT, Shakespeare |
| 01 | [01_reading_exploring_data.md](01_reading_exploring_data.md) | Reading and Exploring the Data |
| 02 | [02_tokenization_train_val_split.md](02_tokenization_train_val_split.md) | Tokenization, Train/Val Split |
| 03 | [03_data_loader_batches.md](03_data_loader_batches.md) | Data Loader: Batches of Chunks of Data |
| 04 | [04_bigram_language_model.md](04_bigram_language_model.md) | Simplest Baseline: Bigram Language Model, Loss, Generation |
| 05 | [05_training_bigram_model.md](05_training_bigram_model.md) | Training the Bigram Model |
| 06 | [06_port_to_script.md](06_port_to_script.md) | Port Our Code to a Script |
| 07 | [07_self_attention_v1_averaging.md](07_self_attention_v1_averaging.md) | Version 1: Averaging Past Context with For Loops |
| 08 | [08_self_attention_trick_matmul.md](08_self_attention_trick_matmul.md) | The Trick in Self-Attention: Matrix Multiply as Weighted Aggregation |
| 09 | [09_self_attention_v2_matmul.md](09_self_attention_v2_matmul.md) | Version 2: Using Matrix Multiply |
| 10 | [10_self_attention_v3_softmax.md](10_self_attention_v3_softmax.md) | Version 3: Adding Softmax |
| 11 | [11_minor_code_cleanup.md](11_minor_code_cleanup.md) | Minor Code Cleanup |
| 12 | [12_positional_encoding.md](12_positional_encoding.md) | Positional Encoding |
| 13 | [13_self_attention_v4_crux.md](13_self_attention_v4_crux.md) | THE CRUX: Version 4 — Self-Attention |
| 14 | [14_note1_attention_as_communication.md](14_note1_attention_as_communication.md) | Note 1: Attention as Communication |
| 15 | [15_note2_no_notion_of_space.md](15_note2_no_notion_of_space.md) | Note 2: Attention Has No Notion of Space, Operates Over Sets |
| 16 | [16_note3_no_cross_batch_communication.md](16_note3_no_cross_batch_communication.md) | Note 3: There Is No Communication Across the Batch Dimension |
| 17 | [17_note4_encoder_vs_decoder_blocks.md](17_note4_encoder_vs_decoder_blocks.md) | Note 4: Encoder Blocks vs. Decoder Blocks |
| 18 | [18_note5_self_cross_attention.md](18_note5_self_cross_attention.md) | Note 5: Attention vs. Self-Attention vs. Cross-Attention |
| 19 | [19_note6_scaled_attention.md](19_note6_scaled_attention.md) | Note 6: Scaled Self-Attention — Why Divide by sqrt(head_size) |
| 20 | [20_inserting_attention_block.md](20_inserting_attention_block.md) | Inserting a Single Self-Attention Block to Our Network |
| 21 | [21_multi_headed_self_attention.md](21_multi_headed_self_attention.md) | Multi-Headed Self-Attention |
| 22 | [22_feedforward_layers.md](22_feedforward_layers.md) | Feedforward Layers of the Transformer Block |
| 23 | [23_residual_connections.md](23_residual_connections.md) | Residual Connections |
| 24 | [24_layernorm.md](24_layernorm.md) | LayerNorm (and Its Relationship to BatchNorm) |
| 25 | [25_scaling_up_dropout.md](25_scaling_up_dropout.md) | Scaling Up the Model — Creating Variables, Adding Dropout |
| 26 | [26_encoder_decoder_transformer_types.md](26_encoder_decoder_transformer_types.md) | Encoder vs. Decoder vs. Both — Transformer Types |
| 27 | [27_nanogpt_walkthrough.md](27_nanogpt_walkthrough.md) | nanoGPT Walkthrough — Batched Multi-Headed Self-Attention |
| 28 | [28_chatgpt_gpt3_rlhf.md](28_chatgpt_gpt3_rlhf.md) | Back to ChatGPT — GPT-3, Pretraining vs. Finetuning, RLHF |
| 29 | [29_conclusions.md](29_conclusions.md) | Conclusions |
