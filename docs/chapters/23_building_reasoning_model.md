# Chapter 23: Building a Reasoning Model from Scratch

---

## Purpose

This chapter is the concluding segment of the talk, serving two purposes: it
introduces the speaker's book "Build a Reasoning Model from Scratch" and it provides
a high-level description of what a reasoning model is, how it differs from a base LLM,
and what the building blocks are. This is the expert-level endpoint of the learning
roadmap from Chapter 20.

---

## Core Concepts

### What a reasoning model is

A reasoning model is a base LLM that has been post-trained (fine-tuned) to:
1. **Generate extended thinking traces**: Before producing a final answer, the model
   produces a chain of thought — intermediate reasoning steps visible in the output.
2. **Solve harder problems**: The extended thinking helps with math, coding, logic, and
   multi-step reasoning where direct answers are prone to errors.
3. **Scale inference-time compute**: By generating more tokens (longer thinking traces),
   the model can improve accuracy on hard problems. This is "inference-time scaling."

Key quote from the speaker:
> "Reasoning models are more expensive to run. They are essentially beefed-up LLMs
> where they are trained usually to generate more tokens like the thinking trace and
> that helps often helps with coming up with more correct answers or coming up with
> correct answers more often, working through more complex problems, but it's also
> more expensive to run because we have longer context and hence the KV cache
> reduction motivation."

### The building blocks of reasoning model training

The speaker's book covers three algorithmic pillars:

1. **Reinforcement Learning (RL)**: The model is trained with a reward signal to
   produce correct answers. The training loop:
   - Generate multiple answer candidates for a problem.
   - Check which candidates are correct (verifiable reward, e.g., math answer matches).
   - Update the model to make correct answers more likely and incorrect ones less likely.
   - The dominant algorithm currently is GRPO (Group Relative Policy Optimization),
     used by DeepSeek R1.

2. **Distillation**: Train a smaller model by having it imitate a larger, stronger
   reasoning model's outputs. The smaller model learns from the stronger model's
   thinking traces.

3. **Inference scaling methods**: Methods that improve accuracy without retraining the
   model:
   - **Best-of-N sampling**: Generate N answers to a question, use a reward model
     (or verifier) to select the best one.
   - **Process reward models (PRMs)**: A separate model that scores each step in a
     reasoning chain (not just the final answer).
   - **Chain-of-thought prompting**: Prompt the model to show reasoning steps.

### The base model used in the book

The speaker uses Qwen 3 as the pre-trained base model for the book's examples. The
reasons: it is open-weight, well-documented, and has a clean implementation in the
community.

### The scale of the project

The speaker describes the book as "my most ambitious project":
- 528 pages.
- Worked on for more than a year and a half.
- Hundreds of experiments.
- Covers inference scaling, reinforcement learning, and distillation in depth.

---

## Technical Background

### GRPO: Group Relative Policy Optimization

GRPO is the RL algorithm used in DeepSeek R1 and adopted widely for reasoning model
training. The core idea:

1. For each training problem, generate G answer candidates (a "group").
2. Evaluate each candidate: correct = positive reward, incorrect = negative reward.
3. The reward for each candidate is normalized relative to the group's average reward
   (hence "group relative").
4. Update the policy to increase the probability of positively rewarded answers and
   decrease the probability of negatively rewarded ones.

GRPO avoids the need for a separate value function (unlike PPO), making it simpler
and more memory-efficient.

```python
# GRPO conceptual pseudocode (highly simplified)
def grpo_step(model, problem: str, G: int = 8) -> float:
    """
    One GRPO training step.
    
    Args:
        model: The language model being trained.
        problem: A math or reasoning problem with a verifiable answer.
        G: Number of candidates to generate per group.
    
    Returns:
        loss: GRPO objective loss.
    """
    # Generate G candidates
    candidates = [model.generate(problem) for _ in range(G)]
    
    # Evaluate each candidate (verifiable reward)
    rewards = [verify_answer(problem, c) for c in candidates]
    # rewards: list of 0/1 (incorrect/correct) or continuous scores
    
    # Normalize within the group
    mean_reward = sum(rewards) / len(rewards)
    std_reward = (sum((r - mean_reward)**2 for r in rewards) / len(rewards)) ** 0.5
    normalized_rewards = [
        (r - mean_reward) / (std_reward + 1e-8) for r in rewards
    ]
    
    # Policy gradient: increase probability of candidates with positive relative reward
    loss = 0.0
    for candidate, normalized_r in zip(candidates, normalized_rewards):
        log_prob = model.log_prob(problem, candidate)
        loss -= normalized_r * log_prob  # policy gradient
    
    return loss / G
```

### Distillation for reasoning

Distillation for reasoning models:
1. A strong teacher model (e.g., DeepSeek R1 671B) generates thinking traces for
   a large set of problems.
2. A smaller student model is trained on these (problem, thinking trace, answer) triples.
3. The student learns to mimic the teacher's reasoning style.

This is more data-efficient than training the student with RL from scratch, and can
produce surprisingly capable small models (e.g., DeepSeek R1 7B distilled from R1 671B).

### Inference time scaling

Inference scaling does not change the model; it changes how inference is done:

```python
def best_of_n(
    model,
    problem: str,
    n: int = 8,
    reward_model = None,  # or verifier function
) -> str:
    """
    Generate N answers and return the one with the highest reward.
    """
    candidates = [model.generate(problem) for _ in range(n)]
    
    if reward_model is not None:
        scores = [reward_model.score(problem, c) for c in candidates]
    else:
        # If no reward model, use verifier (only works for math/code)
        scores = [verify(problem, c) for c in candidates]
    
    best_idx = max(range(n), key=lambda i: scores[i])
    return candidates[best_idx]
```

Best-of-N is a simple but effective approach: generate more, select the best. It
scales with N (more compute = better answers) but requires a reliable scoring method.

---

## Code Walkthrough

No code file is provided in the chapter transcript. The chapter is a summary and
resource pointer.

### What a complete reasoning model training pipeline looks like

```
Stage 1: Start with a pre-trained base model (e.g., Qwen 3 7B)
           - The model can generate text but has no special reasoning behavior.

Stage 2: Supervised fine-tuning (SFT) on thinking traces
           - Collect examples with (problem, thinking_trace, answer) format.
           - Fine-tune the base model to produce thinking traces.
           - Use TRL's SFTTrainer.

Stage 3: RL with verifiable rewards (GRPO)
           - Sample problems with verifiable answers (math, code).
           - Generate G candidates per problem.
           - Reward correct answers, penalize incorrect ones.
           - Update the model with GRPO.
           - Use TRL's GRPOTrainer.

Stage 4: Distillation (optional)
           - Generate teacher model's thinking traces at scale.
           - Fine-tune a smaller model on these traces.

Stage 5: Evaluate with inference scaling
           - Use best-of-N sampling on evaluation benchmarks.
           - Compare with direct sampling to measure scaling benefit.
```

---

## Implementation Details

### The thinking trace format

Reasoning models typically use special tokens to delimit thinking from answering:

```
<|begin_of_thought|>
Let me work through this step by step.
The question asks for the area of a circle with radius 5.
Area = π × r² = π × 25 ≈ 78.54
<|end_of_thought|>

The area of the circle is approximately 78.54 square units.
```

The model is trained to produce the `<|begin_of_thought|>...<|end_of_thought|>` section
before the final answer. During inference, users may or may not see this section
depending on the application.

### Verifiable rewards for math and code

GRPO requires a reward signal. For math:
```python
def verify_math(problem: str, candidate: str) -> float:
    """
    Check if the candidate's final numerical answer matches the expected answer.
    """
    # Extract the final answer from candidate
    # (parse the last equation or number)
    expected = problem.ground_truth_answer
    predicted = extract_final_answer(candidate)
    return 1.0 if predicted == expected else 0.0
```

For code:
```python
def verify_code(problem: str, candidate: str) -> float:
    """
    Check if the candidate's code passes unit tests.
    """
    code = extract_code_block(candidate)
    test_results = run_tests(code, problem.test_cases)
    return sum(test_results) / len(test_results)  # fraction of passing tests
```

### Why longer context = more compute = more KV cache pressure

The RL training loop generates multiple long thinking traces per problem:
- Average thinking trace length: 500-5,000 tokens.
- G candidates per problem: 8-32.
- Total tokens per training step: G × (prompt length + thinking length).
- At G=8 and 2,000 token traces: 16,000+ tokens per step.

This is why the KV cache optimizations (GQA, SWA, MLA, quantization) are critical for
reasoning model training, not just inference.

---

## Mermaid Diagrams

### Reasoning model training pipeline

```mermaid
flowchart TD
    Base[Pre-trained Base Model - Qwen 3, Llama 3, etc.] --> SFT[Stage 2: SFT on Thinking Traces]
    SFT --> GRPO[Stage 3: RL with GRPO - verifiable rewards]
    GRPO --> Distill[Stage 4: Distillation to smaller model - optional]
    GRPO --> InfScale[Stage 5: Inference Scaling - Best-of-N, PRM]
    Distill --> InfScale
    InfScale --> Eval[Benchmark Evaluation]
```

### GRPO training loop

```mermaid
sequenceDiagram
    participant Problem as Problem Sampler
    participant Model as LLM Policy
    participant Verifier as Answer Verifier
    participant Optimizer as GRPO Optimizer

    Problem->>Model: Sample problem with known answer
    loop Generate G candidates
        Model->>Verifier: Candidate answer
        Verifier->>Model: Reward (0 or 1)
    end
    Model->>Optimizer: G candidates with rewards
    Optimizer->>Optimizer: Normalize rewards within group
    Optimizer->>Model: Policy gradient update
```

---

## Debugging Notes

**Problem:** GRPO training has high variance and training loss oscillates.
- Reduce the learning rate. GRPO is sensitive to learning rate.
- Increase G (more candidates per group) for more stable reward estimates.
- Add a KL divergence penalty to keep the policy close to the reference model
  (prevents mode collapse).

**Problem:** The model generates thinking traces that do not lead to correct answers.
- The reward signal may not be informative enough early in training (most candidates
  are wrong, so most rewards are 0). Use curriculum learning: start with easy problems.

**Problem:** Memory OOM during GRPO training.
- G × (prompt + response) tensors are in GPU memory simultaneously. Reduce G or use
  gradient checkpointing.
- Offload the reference policy to CPU (used for KL penalty computation).

**Problem:** Distilled model does not reason as well as the teacher.
- Check that the thinking traces in the training data are from the teacher model, not
  just the teacher's final answers.
- Verify that the `<|begin_of_thought|>...<|end_of_thought|>` format is preserved
  correctly in tokenization.

---

## Comparison With Hugging Face Transformers

TRL's GRPOTrainer implements GRPO on top of transformers models:

```python
from trl import GRPOTrainer, GRPOConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

def reward_fn(completions, **kwargs) -> list[float]:
    # Custom reward function for math verification
    return [verify_math_answer(c) for c in completions]

config = GRPOConfig(
    output_dir="./grpo-reasoning-model",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    num_generations=8,  # G = 8 candidates per group
    learning_rate=1e-6,
)

trainer = GRPOTrainer(
    model=model,
    tokenizer=tokenizer,
    args=config,
    reward_funcs=[reward_fn],
    train_dataset=math_dataset,
)
trainer.train()
```

The speaker's book goes beyond TRL to implement GRPO from scratch in PyTorch, providing
the same level of understanding as implementing attention from scratch.

---

## Practical Takeaways

- A reasoning model is a base LLM post-trained with RL to generate thinking traces.
- GRPO is the dominant RL algorithm for reasoning model training (used by DeepSeek R1).
- Distillation enables smaller models to reason like larger ones by training on teacher
  model thinking traces.
- Inference scaling (best-of-N, process reward models) improves accuracy without
  retraining.
- Long thinking traces make KV cache optimization critical for reasoning model training.
- The speaker's book "Build a Reasoning Model from Scratch" is the recommended resource
  for implementing all of these from scratch.
- TRL's GRPOTrainer is the recommended library for those who want a working
  implementation without implementing GRPO from scratch.

---

## Further Work

- Read the DeepSeek R1 paper (arXiv:2501.12948) for the full GRPO motivation and
  training details.
- Run TRL's GRPO example on a small model and a small math dataset.
- Implement best-of-N sampling on a math benchmark (e.g., GSM8K) and plot accuracy
  vs N.
- Study the difference between outcome reward models (correct/incorrect final answer)
  and process reward models (step-by-step correctness).
- Pre-order or purchase "Build a Reasoning Model from Scratch" by Sebastian Raschka
  (Manning Publications) for the full from-scratch implementation.
