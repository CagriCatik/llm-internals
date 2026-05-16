# Chapter 10: A 12-Step Workflow for Understanding New Architectures

---

## Purpose

This chapter formalizes the ad-hoc process demonstrated in Chapters 05-09 into a
repeatable 12-step workflow. The workflow applies to any new open-weight LLM release.
The speaker notes that not every model requires all 12 steps — for minor variants of
familiar architectures, steps 1-4 may be sufficient.

---

## Core Concepts

### The 12-step workflow (reconstructed from the chapter)

The chapter presents this as a slide but the transcript only explicitly mentions "12
steps" without enumerating all of them. Based on the complete course content (Chapters
05-09 and the broader arc of the talk), the full workflow is:

1. **Find the release** — monitor social media, arXiv, or lab blogs for new model announcements.
2. **Read the technical report** — find the arXiv paper or technical report. Extract design
   motivation, benchmark context, and any architectural innovations described.
3. **Visit the model hub page** — find the model weights, model card, and config.json on
   Hugging Face.
4. **Read the model card** — get benchmark results, intended use, and any additional
   architectural context.
5. **Inspect config.json** — extract all architecture hyperparameters. Map them to
   components using the table in Chapter 06.
6. **Select a reference diagram** — choose the closest prior architecture diagram you
   have (e.g., from lmg.gallery).
7. **Update the diagram with config.json** — modify each component based on config fields.
   Activation function, GQA ratio, layer count, embedding dimension, sliding window pattern.
8. **Read the transformers source code** — fill in the remaining gaps not exposed by
   config.json. Normalization placement, exact formulas, weight tying, special operations.
9. **Update the diagram with code details** — finalize the architecture diagram.
10. **Implement from scratch** — starting from a close prior implementation, update it to
    match the new architecture.
11. **Run layer-by-layer comparison** — verify your implementation against transformers
    using random weights on a 2-layer model.
12. **Validate with pre-trained weights** — load actual pre-trained weights and confirm
    that generated text matches the reference implementation.

### When to shortcut the workflow

The speaker notes: "I don't do this for every model. For some models, I take more of a
shortcut and just look at the config file because the config file is already so
self-explanatory that we don't really need to reimplement it."

Decision heuristic:
- Novel architecture (new attention mechanism, new normalization, new MLP type): do all
  12 steps.
- Familiar architecture with only hyperparameter changes (same GQA, same RMSNorm,
  different sizes): steps 1-7 may be sufficient.
- Very close variant of a model you already implemented: steps 1-5 and step 12 only.

---

## Technical Background

### Why 12 steps instead of fewer

The workflow is designed to:
1. **Build intuition before committing to implementation** (steps 1-7): reading papers
   and config files before writing a line of code prevents implementing the wrong thing.
2. **Use incremental updates instead of starting from scratch** (step 10): saves 80% of
   the implementation work.
3. **Detect errors early with minimal compute** (step 11): 2-layer random-weight
   comparison runs in seconds.
4. **Confirm with real behavior** (step 12): text generation with pre-trained weights
   is the final integration test.

### The value of the gallery as step 6

The speaker maintains a gallery of architecture diagrams (lmg.gallery — see Chapter 11).
This gallery serves step 6: instead of drawing a diagram from scratch, you select the
nearest existing diagram and update it. The gallery encodes prior knowledge that
otherwise would have to be reconstructed from scratch each time.

### The cost of skipping steps

| Skipped step | Likely consequence |
|---|---|
| Skip step 2 (technical report) | Miss design motivation; may misunderstand why a feature exists |
| Skip step 8 (transformers source) | Miss implementation details not in config; encounter bugs at step 11 |
| Skip step 11 (layer comparison) | Only discover bugs at step 12, with pre-trained weights (harder to debug) |
| Skip step 12 (text generation) | Cannot confirm the weight loading is correct |

---

## Code Walkthrough

No code file is provided. The chapter is a meta-level description of the workflow.

A minimal automation of the workflow steps that can be scripted:

```python
from pathlib import Path
import json
import requests

def download_config(model_id: str, save_dir: str = ".") -> dict:
    """Step 5: Download and parse config.json from the Hub."""
    url = f"https://huggingface.co/{model_id}/raw/main/config.json"
    response = requests.get(url)
    config = response.json()
    
    Path(save_dir).mkdir(exist_ok=True)
    with open(f"{save_dir}/config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    return config

def summarize_for_diagram(config: dict) -> None:
    """Step 7: Print what to update in the architecture diagram."""
    print("=== Architecture Diagram Update Summary ===")
    print(f"Layers:       {config.get('num_hidden_layers')}")
    print(f"Hidden dim:   {config.get('hidden_size')}")
    print(f"Q heads:      {config.get('num_attention_heads')}")
    print(f"KV heads:     {config.get('num_key_value_heads', 'same as Q (MHA)')} ")
    print(f"Intermediate: {config.get('intermediate_size')}")
    print(f"Vocab:        {config.get('vocab_size')}")
    print(f"Activation:   {config.get('hidden_act')}")
    print(f"RoPE theta:   {config.get('rope_theta')}")
    print(f"SWA pattern:  {config.get('sliding_window_pattern', 'N/A (full attention)')}")
    
    q = config.get("num_attention_heads", 1)
    kv = config.get("num_key_value_heads", q)
    if kv < q:
        print(f"\nNOTE: GQA with ratio {q//kv}:1 ({kv} KV heads for {q} Q heads)")
    else:
        print("\nNOTE: Standard MHA (no KV head sharing)")

# Example usage
config = download_config("google/gemma-3-1b")
summarize_for_diagram(config)
```

---

## Implementation Details

### Automating step 10 (incremental implementation)

The incremental implementation approach uses Git:

```bash
# Tag your working implementation of the prior architecture
git tag qwen3-implementation

# Create a new branch for the new architecture
git checkout -b gemma3-implementation

# Now update the code file by file, referring to config.json and transformers source
# At any point you can diff against the prior implementation
git diff qwen3-implementation -- model.py
```

This makes the changes explicit and reversible.

### Automating step 11 (layer comparison)

A reusable comparison harness (see Chapter 07 for the full version):

```python
def run_comparison(
    my_model,
    ref_model,
    input_ids: torch.Tensor,
    layer_names: list[str],
    tolerance: float = 1e-3,
) -> dict[str, bool]:
    """
    Compare intermediate activations layer by layer.
    Returns dict of {layer_name: passed}.
    """
    results = {}
    
    with torch.no_grad():
        my_outputs = my_model.forward_with_intermediates(input_ids)
        ref_outputs = ref_model.forward_with_intermediates(input_ids)
    
    for name in layer_names:
        my_tensor = my_outputs[name]
        ref_tensor = ref_outputs[name]
        max_err = (my_tensor.float() - ref_tensor.float()).abs().max().item()
        passed = max_err < tolerance
        results[name] = passed
        status = "OK" if passed else f"FAIL (max_err={max_err:.6f})"
        print(f"{name:40s}: {status}")
    
    return results
```

---

## Mermaid Diagrams

### The 12-step workflow

```mermaid
flowchart TD
    S1[1. Find the release - social media, arXiv, blogs] --> S2[2. Read the technical report]
    S2 --> S3[3. Visit the Model Hub page]
    S3 --> S4[4. Read the model card - README]
    S4 --> S5[5. Inspect config.json]
    S5 --> S6[6. Select nearest prior diagram from gallery]
    S6 --> S7[7. Update diagram with config.json fields]
    S7 --> S8[8. Read transformers source code]
    S8 --> S9[9. Update diagram with code details]
    S9 --> S10[10. Implement from scratch - update prior implementation]
    S10 --> S11[11. Layer-by-layer comparison with random weights - 2 layers]
    S11 --> Check{All layers match?}
    Check -->|No| Fix[Fix discrepancy - debug one layer]
    Fix --> S11
    Check -->|Yes| S12[12. Validate with pre-trained weights - text generation]
    S12 --> Done[Architecture understood and verified]
```

---

## Debugging Notes

**Problem:** Step 11 reveals a discrepancy but you cannot find it in transformers source.
- Use Python's `inspect` module to find the exact source file and line:
  ```python
  import inspect
  from transformers.models.gemma3.modeling_gemma3 import Gemma3DecoderLayer
  print(inspect.getsourcefile(Gemma3DecoderLayer))
  ```

**Problem:** Step 12 (text generation) succeeds but the outputs differ slightly.
- Minor differences with float16 (a few tokens differ at the end of a long sequence)
  are acceptable. Differences in the first 5 tokens are not — investigate weight loading.

**Problem:** New model has an architecture component not in any prior implementation.
- For truly novel components (e.g., first implementation of MLA), you cannot use the
  incremental approach for that component. You must read the original paper and/or the
  transformers implementation from scratch for that component only.

---

## Comparison With Hugging Face Transformers

The workflow uses transformers as the reference (step 11) and optionally as the text
generation comparator (step 12). The workflow is designed to produce a from-scratch
implementation that:

- Is numerically equivalent to transformers.
- Is simpler and more readable than transformers.
- Serves as a standalone learning artifact.

The from-scratch implementation is not intended to replace transformers — it is a
complementary educational artifact.

---

## Practical Takeaways

- The 12-step workflow is a structured approach to reverse-engineering any open-weight
  LLM architecture.
- Steps 1-5 are reading steps. Steps 6-9 are diagram steps. Steps 10-12 are
  implementation steps.
- You can shortcut to step 5 or 7 for architectures you already understand well.
- The 2-layer random-weight comparison (step 11) is the highest-value debugging step.
- The workflow produces two deliverables: an architecture diagram and a verified
  from-scratch implementation.

---

## Further Work

- Apply the 12-step workflow to a model you use regularly (e.g., Llama 3.1-8B or
  Qwen 2.5-7B).
- Document each step in a personal log as you proceed.
- Contribute your architecture diagram to the lmg.gallery (see Chapter 11) if it is
  not already present.
- Time yourself on the full workflow for a simple model, then a more complex model.
  Note which steps take the most time.
