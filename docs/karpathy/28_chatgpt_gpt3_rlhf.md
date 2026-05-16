# Chapter 28: Back to ChatGPT — GPT-3, Pretraining vs. Finetuning, RLHF

---

## Purpose

Having built a complete GPT from scratch, Karpathy closes the loop by explaining how the lecture's model relates to ChatGPT and GPT-3. He covers the two-stage training pipeline (pretraining + finetuning), the scale difference between the lecture's 10M parameter model and GPT-3's 175B parameters, and the reinforcement learning from human feedback (RLHF) process that transforms a document-completer into a question-answering assistant.

---

## Core Concepts

### Pretraining: what the lecture did (at tiny scale)

**Pre-training** is the first stage of GPT training:

- Train on a massive corpus using next-token prediction (cross-entropy loss).
- The model learns statistical patterns of language, facts, reasoning chains — everything implicit in the text.
- No human supervision of content — just predict the next token.

The lecture's model is pretrained on Tiny Shakespeare (1M characters). GPT-3 is pretrained on approximately 300 billion tokens (CommonCrawl, WebText, Books, Wikipedia, etc.).

Scale comparison:
| | This lecture | GPT-3 (175B) |
|---|---|---|
| Parameters | ~10M | 175B |
| Training tokens | ~300K (OpenAI vocab equiv.) | 300B |
| `n_embed` | 384 | 12,288 |
| `n_head` | 6 | 96 |
| `n_layer` | 6 | 96 |
| `batch_size` | 64 | 3.2M tokens |

The architecture is "nearly identical" — Karpathy explicitly states this. The scale difference is approximately 10,000× to 1,000,000× depending on the metric.

### The pretrained model as a document completer

After pretraining, the model is a **document completer** — given any text prefix, it continues that prefix in the style of internet documents. This is not yet ChatGPT. If you give it a question, it might:

- Follow with more questions (completing a FAQ).
- Output a news article snippet.
- Start a completely different document.

The model has no inherent "assistant" behaviour.

### Finetuning: Stage 1 — Supervised Fine-Tuning (SFT)

The first finetuning step collects documents in the format:
```
Question: [user question]
Answer: [high-quality human-written answer]
```

The model is fine-tuned on thousands of such examples. This teaches the model the format of Q&A and begins aligning it to respond like an assistant. The training objective is still next-token prediction, but now on a curated dataset that looks like helpful responses.

Karpathy notes: "these very large models are very sample efficient during their fine-tuning so this actually somehow works" — meaning a relatively small number of SFT examples can significantly shift the model's behaviour.

### Finetuning: Stage 2 — Reward Model Training

After SFT, the model can generate candidate responses, but some are better than others. Human raters compare pairs of responses and rank them. This ranked data trains a **reward model** — a separate neural network that predicts how desirable any response is.

The reward model is effectively learning: "humans prefer responses with these characteristics."

### Finetuning: Stage 3 — RLHF (PPO)

With a reward model, the final step runs **Reinforcement Learning from Human Feedback**:

- The GPT model is the "policy" that generates text (takes actions).
- The reward model scores each generated response.
- PPO (Proximal Policy Optimization), a policy gradient RL algorithm, updates the GPT model to maximise expected reward.
- A KL divergence penalty prevents the model from drifting too far from the SFT baseline (avoiding reward hacking).

The result: the model learns to generate responses that the reward model (and therefore human raters) prefer. This is what ChatGPT is.

### nanoGPT focuses on pretraining

Karpathy explicitly notes: nanoGPT implements only the pretraining stage. The finetuning stages (SFT, reward model training, PPO) are not implemented. This data (the human preference data) is not publicly available from OpenAI.

---

## Technical Background

### Scale laws (Chinchilla)

Research (Hoffmann et al., 2022 — "Training Compute-Optimal Large Language Models") found that model parameters and training tokens should scale together. GPT-3 may have been underfit relative to its parameter count. Chinchilla-optimal models use roughly 20 training tokens per parameter.

### RLHF overview

The RLHF pipeline (Ouyang et al., 2022 — "Training language models to follow instructions with human feedback"):

1. **SFT**: Fine-tune on human-written demonstrations.
2. **Reward model**: Train on human preference rankings using a classification-like objective.
3. **PPO**: Use RL with the reward model as the reward signal.

Key challenges:

- Reward hacking: the model finds ways to maximise the reward model's score that don't correspond to actual quality.
- KL divergence penalty prevents drift.
- Iterative data collection improves both the reward model and the policy.

### Infrastructure requirements

Training GPT-3 requires:

- Thousands of high-memory GPUs (A100s at 80 GB).
- Inter-GPU communication bandwidth for gradient synchronisation.
- Weeks of wall clock time.
- Hundreds of millions of dollars in compute.

The lecture's model trains in ~15 minutes on one A100.

---

## Code Walkthrough

No new model code is introduced in this chapter. Karpathy does show how to count model parameters:

```python
# Parameter count from the lecture script
model = GPTLanguageModel()
m = model.to(device)
print(sum(p.numel() for p in m.parameters()) / 1e6, "M parameters")
# → 10.788929 M parameters
```

And compares to GPT-3 from the paper:

```python
# GPT-3 175B configuration (from paper)
gpt3_params = {
    "n_params":  175e9,
    "n_layer":   96,
    "n_embd":    12288,
    "n_head":    96,
    "vocab_size": 50257,
    "block_size": 2048,
    "batch_size": 3.2e6,   # tokens per batch
}

lecture_params = {
    "n_params":  10.8e6,
    "n_layer":   6,
    "n_embd":    384,
    "n_head":    6,
    "vocab_size": 65,
    "block_size": 256,
    "batch_size": 64,
}

# Scale difference
print(f"Parameter scale: {175e9 / 10.8e6:.0f}x larger")    # ~16,000x
print(f"Token scale:     {300e9 / 3e5:.0f}x more data")     # ~1,000,000x
```

---

## Implementation Details

- **Architecture is the same**: the transformer architecture in GPT-3 is identical to what the lecture built — token embeddings, positional embeddings, stacked decoder-only blocks, final layer norm, lm_head. The only differences are scale.
- **Vocabulary**: GPT-3 uses BPE with 50,257 tokens vs. the lecture's 65 characters. This changes `vocab_size` but nothing else architecturally.
- **RLHF is not in nanoGPT**: nanoGPT implements only the pretraining step. Finetuning (SFT + RLHF) requires additional infrastructure, data, and reward models.
- **SFT training objective**: SFT uses the same cross-entropy next-token prediction loss as pretraining, just on a different (curated) dataset. The loss function does not change.
- **Reward model architecture**: the reward model is usually a pretrained LM with the `lm_head` replaced by a scalar regression head. It takes the conversation context + response and outputs a scalar reward.

---

## Code Examples

```python
# Conceptual RLHF pipeline (not implemented in nanoGPT)
# Shown here for understanding

# Stage 1: SFT
sft_data = [
    {"question": "What is AI?", "answer": "AI is the simulation of intelligence..."},
    # ... thousands of examples
]
# train model on (question + answer) pairs using cross-entropy
# model.forward(encode(q + a), targets=encode(a with ignore_index for q))

# Stage 2: Reward model
def score_response(response: str) -> float:
    """Reward model: outputs scalar score for a response."""
    # trained on human preference comparisons
    return reward_model(encode(response))

# Stage 3: PPO (conceptual)
for episode in range(n_ppo_steps):
    prompt     = sample_prompt()
    response   = model.generate(encode(prompt), max_new_tokens=200)
    reward     = score_response(decode(response))
    # PPO update: increase probability of generating 'response' if reward is high
    ppo_update(model, prompt, response, reward, kl_penalty=0.02)
```

---

## Mermaid Diagrams

### ChatGPT training pipeline

```mermaid
flowchart TD
    A["Massive internet text\n~300B tokens"] --> B["Pre-training\nNext-token prediction\n(decoder-only Transformer)"]
    B --> C["Pre-trained LM\n'Document completer'\nNo chat behaviour"]
    C --> D["SFT\nFine-tune on Q&A demonstrations\n~thousands of examples"]
    D --> E["SFT model\nCan answer questions\nbut quality varies"]
    E --> F["Human raters\nRank response pairs\nPreference data"]
    F --> G["Reward model training\nClassify 'better vs worse' response\nOutputs scalar reward"]
    G --> H["PPO (RLHF)\nOptimize policy to maximize\nexpected reward"]
    H --> I["ChatGPT\nAssistant behaviour aligned\nwith human preferences"]

    style B fill:#4a90d9,color:#fff
    style H fill:#e8a838,color:#fff
    style I fill:#27ae60,color:#fff
```

### Scale comparison

```mermaid
xychart-beta
    title "Model Scale Comparison"
    x-axis ["This lecture", "GPT-3"]
    y-axis "Parameters (billions)" 0 --> 200
    bar [0.0108, 175]
```

---

## Debugging Notes

This chapter introduces no new code. Conceptual understanding is the focus. Common misconceptions to address:

- **ChatGPT is not just "GPT-3"**: ChatGPT is GPT-3 (or GPT-3.5/GPT-4) that has gone through SFT + RLHF. The base pretrained model behaves very differently.
- **Bigger model ≠ better always**: scale helps with pretraining quality, but the RLHF stage dramatically changes the model's helpfulness regardless of base quality.
- **RLHF data is proprietary**: OpenAI's preference rankings, SFT demonstrations, and reward model are not public. Replicating ChatGPT requires either collecting your own data or using alternatives (e.g., open-source RLHF datasets like Anthropic HH-RLHF).
- **"Pretraining" the lecture model**: at 10M parameters on 1M characters, the lecture model is not genuinely pretrained in the GPT-3 sense — it is trained until convergence on a tiny dataset. Real pretraining runs at scale that would take months on consumer hardware.

---

## Practical Takeaways

1. The lecture builds a complete pretraining-stage GPT. The architecture is correct and scales to GPT-3 size with no changes other than hyperparameters.
2. GPT-3 = 175B parameters trained on 300B tokens. The lecture's model = 10M parameters trained on 300K tokens. The architecture is the same.
3. ChatGPT = GPT-3 (pretrained) + SFT (supervised fine-tuning on demonstrations) + RLHF (reward model + PPO). Two additional training stages transform the document completer into an assistant.
4. RLHF is not part of nanoGPT. It requires human preference data, a separate reward model, and PPO infrastructure.
5. The RLHF process can be viewed as: (1) what do humans prefer? → reward model. (2) train the LM to generate things humans prefer → PPO.

---

## Further Work

- Implement a simple reward model: take the last hidden state of the GPT model, add a linear head that outputs a scalar, and train it on synthetic preference data (e.g., longer responses are preferred).
- Read the InstructGPT paper (Ouyang et al., 2022) — the paper behind ChatGPT. What specific SFT and RLHF procedures are described?
- Try supervised fine-tuning: take the trained Shakespeare model and fine-tune it on a small dataset of (prompt → desired completion) pairs. Does the model learn the new format?
- Compute the FLOPs required to train GPT-3 (using the formula 6 × N × D where N = parameters and D = training tokens). How does this compare to the lecture model?
