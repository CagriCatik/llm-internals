# Chapter 07: Debugging Architecture Implementations

---

## Purpose

This chapter presents the concrete debugging workflow used when a from-scratch
implementation produces incorrect outputs (e.g., generating nonsensical or
foreign-language text instead of coherent English). The method is systematic:
start at the first layer, compare each layer's output tensor against the reference
implementation, and narrow down where the deviation first appears.

---

## Core Concepts

### Symptom: the model generates garbage

The chapter opens with a specific failure: an implementation of Gemma 3 running with
pre-trained weights but generating meaningless tokens (or tokens in an unexpected
language). This symptom tells you:

1. Weight loading probably worked (if it were completely broken, you would get a shape
   error or uniform/random output).
2. The computation is wrong somewhere, probably early in the network (since errors
   propagate and amplify through layers).

### The layer-by-layer comparison strategy

The diagnostic approach:

1. Use **random weights** (not pre-trained weights) for the comparison. This isolates
   the computation from any weight-loading issues.
2. Use a **small model** — reduce `num_hidden_layers` to 2 for fast iteration. If the
   bug exists at layer 0, you do not need to run 18 layers.
3. Run the **same input** through both your implementation and the reference
   (transformers).
4. At each component, compare the output tensor using absolute/maximum error.
5. The first layer where the error exceeds tolerance is the bug location.

### The specific finding in the Gemma 3 case

The speaker ran this comparison and found:

- **Embedding layer**: outputs match exactly.
- **Block 0, input layer norm (pre-attention RMSNorm)**: outputs diverge.
  - Mean absolute error: 0.88
  - Maximum absolute error: 2.3

An error of 2.3 in a neural network activation is large — typical activations are
in the range -5 to 5, so a 2.3 maximum error is roughly a 50% discrepancy. This
error propagates through every subsequent computation, making the final output
completely wrong.

The root cause: the speaker copied the standard RMSNorm from a prior implementation
without knowing that Gemma uses a modified formula. See Chapter 09 for the fix.

---

## Technical Background

### Error propagation in transformer networks

A transformer is a composition of functions:

```
output = block_N(block_{N-1}(...block_0(embedding(input_ids))...))
```

If block_0 introduces a relative error of ε, then:
- After block_1: error is roughly ε * (1 + Jacobian magnitude)
- After N blocks: error is roughly ε^N at best, potentially much larger

In practice, errors at layer 0 make the final output essentially uncorrelated with
the correct output. This is why even small implementation mistakes produce completely
nonsensical outputs.

### Why using random weights for comparison

Pre-trained weights can mask or amplify bugs in unexpected ways. With random weights:
- Both implementations have identical weight tensors (you copy one set into both).
- Any output difference is definitionally a computation difference, not a weight
  difference.
- The test runs in seconds for a 2-layer model.

### What "matching" means numerically

Due to floating-point non-determinism (different kernel implementations, different
order of operations), exact bit-level matching is not expected. The tolerance:

- float32: mean absolute error < 1e-5, max absolute error < 1e-4.
- float16: mean absolute error < 1e-3, max absolute error < 5e-3.

If errors are below these thresholds, the implementation is correct.

---

## Code Walkthrough

No code file is provided in the chapter transcript. Below is a reconstruction of the
comparison script the speaker describes.

### Layer-by-layer comparison script

```python
import torch
from transformers import AutoConfig, Gemma3ForCausalLM
from my_gemma3 import MyGemma3Model, MyGemma3Config

def compare_tensors(a: torch.Tensor, b: torch.Tensor, name: str) -> bool:
    """Compare two tensors and print diagnostics."""
    diff = (a.float() - b.float()).abs()
    mean_err = diff.mean().item()
    max_err = diff.max().item()
    ok = max_err < 1e-3
    status = "OK" if ok else "MISMATCH"
    print(f"[{status}] {name}: mean={mean_err:.6f}, max={max_err:.6f}")
    return ok

# Set up: 2-layer minimal model with random weights
hf_config = AutoConfig.from_pretrained("google/gemma-3-1b")
hf_config.num_hidden_layers = 2  # reduce for speed

ref_model = Gemma3ForCausalLM(hf_config).eval()
my_config = MyGemma3Config.from_hf_config(hf_config)
my_model = MyGemma3Model(my_config).eval()

# Copy random weights from reference into custom model
# (actual weight copying depends on your weight naming)
with torch.no_grad():
    for (ref_name, ref_param), (my_name, my_param) in zip(
        ref_model.named_parameters(),
        my_model.named_parameters()
    ):
        my_param.copy_(ref_param)

# Test input
input_ids = torch.randint(0, hf_config.vocab_size, (1, 16))

# Compare embedding
with torch.no_grad():
    ref_embed = ref_model.model.embed_tokens(input_ids)
    my_embed = my_model.embedding(input_ids)
    compare_tensors(ref_embed, my_embed, "embedding")

    # Compare block 0 pre-attention norm
    ref_normed = ref_model.model.layers[0].input_layernorm(ref_embed)
    my_normed = my_model.blocks[0].pre_attention_norm(my_embed)
    compare_tensors(ref_normed, my_normed, "block0_pre_attn_norm")

    # Compare block 0 attention output
    # (implementation-specific — pass appropriate masks)
    # ...

    # Compare block 0 full output
    ref_block_out, _, _ = ref_model.model.layers[0](
        ref_embed,
        attention_mask=None,
        position_ids=torch.arange(16).unsqueeze(0),
    )
    my_block_out = my_model.blocks[0](my_embed)
    compare_tensors(ref_block_out, my_block_out, "block0_output")
```

### Output format (as described by the speaker)

```
[OK]       embedding:                mean=0.000000, max=0.000000
[MISMATCH] block0_pre_attn_norm:     mean=0.312451, max=2.301823
[MISMATCH] block0_attention_output:  mean=1.482341, max=8.234512
[MISMATCH] block0_output:            mean=2.341234, max=15.234512
```

The first MISMATCH identifies the bug location.

---

## Implementation Details

### Tensor shapes at each comparison point

| Layer | Tensor | Shape |
|-------|--------|-------|
| Embedding output | `hidden_states` | `[B, T, d_model]` |
| Pre-attention RMSNorm output | `normed` | `[B, T, d_model]` |
| QKV projections | `query, key, value` | `[B, T, n_heads*head_dim]`, `[B, T, n_kv_heads*head_dim]` |
| Attention output | `attn_out` | `[B, T, d_model]` |
| Post-residual (after attention) | `hidden_states` | `[B, T, d_model]` |
| Pre-MLP RMSNorm output | `normed` | `[B, T, d_model]` |
| MLP output | `mlp_out` | `[B, T, d_model]` |
| Block output | `hidden_states` | `[B, T, d_model]` |

Where: B=batch size, T=sequence length, d_model=hidden_size.

### Common locations of bugs

In order of most common occurrence:

1. **Normalization formula** (most common): standard vs Gemma-style RMSNorm, LayerNorm
   vs RMSNorm, wrong epsilon, wrong dimension to normalize over.
2. **Attention mask construction**: causal mask shape, dtype, or value (1e-9 vs
   `-inf` vs bool mask) differs.
3. **RoPE application**: wrong head dimension, wrong rotation implementation, wrong
   position IDs.
4. **GQA head expansion**: when num_kv_heads < num_heads, KV tensors must be repeated
   before computing attention. Missing or wrong repetition.
5. **MLP gating**: SwiGLU vs GeGLU, wrong split axis, wrong order of gate and up
   projections.
6. **Residual connection**: missing one of the two residuals, or adding the wrong tensor.
7. **Weight loading**: wrong mapping between saved weight names and module attribute
   names.

---

## Mermaid Diagrams

### Debugging decision tree

```mermaid
flowchart TD
    Start[Model generates nonsensical output] --> Step1[Set up 2-layer test with random weights]
    Step1 --> Step2[Compare embedding output]
    Step2 --> Check2{Match?}
    Check2 -->|No| FixEmbed[Fix embedding layer - check vocab_size, tie_embeddings]
    Check2 -->|Yes| Step3[Compare pre-attention RMSNorm output]
    Step3 --> Check3{Match?}
    Check3 -->|No| FixNorm[Fix normalization - check formula, epsilon, dimension]
    Check3 -->|Yes| Step4[Compare QKV projection outputs]
    Step4 --> Check4{Match?}
    Check4 -->|No| FixAttn[Fix attention projections - check weight shapes, GQA expansion]
    Check4 -->|Yes| Step5[Compare attention output]
    Step5 --> Check5{Match?}
    Check5 -->|No| FixAttn2[Fix attention computation - RoPE, mask, softmax scale]
    Check5 -->|Yes| Step6[Compare MLP output]
    Step6 --> Check6{Match?}
    Check6 -->|No| FixMLP[Fix MLP - check activation function, gating mechanism]
    Check6 -->|Yes| Step7[Compare full block output]
    Step7 --> Check7{Match?}
    Check7 -->|No| FixResid[Fix residual connections]
    Check7 -->|Yes| Done[Block verified - test next block or test with pre-trained weights]
```

---

## Debugging Notes

**Problem:** Embedding matches, but pre-attention norm does not match.
- Almost certainly a normalization formula issue. Compare your RMSNorm implementation
  character-by-character against the transformers source.

**Problem:** All layers match but generated text is still wrong.
- Check the weight loading: some weight names may be swapped (e.g., `gate_proj` vs
  `up_proj` in the MLP). Even if computation is correct, wrong weights produce wrong
  outputs.

**Problem:** Attention output matches but full block output does not.
- Check the residual connections. There are two residuals in a standard transformer
  block. Missing either one causes a significant deviation.

**Problem:** Layer 0 matches but layer 1 does not.
- The input to layer 1 depends on the output of layer 0. If the inputs are identical
  (same weights in both implementations), layer 1 should match if layer 0 does.
  A mismatch at layer 1 after layer 0 matches suggests layer 1 has a separate bug
  (e.g., different attention mask or position IDs for the second layer).

**Problem:** Mean error is 0 but max error is large.
- A few outlier positions diverge significantly. Check attention softmax — in float16,
  softmax with large attention scores can overflow or underflow, creating NaN or Inf
  at specific positions.

---

## Comparison With Hugging Face Transformers

The reference implementation (transformers) is the ground truth for this comparison.
The key insight: you do not need to understand every line of transformers code. You
only need to:

1. Extract the output tensor at each intermediate layer.
2. Compare it numerically to your output.
3. When a mismatch is found, read only the code for that specific layer.

This is far more efficient than reading transformers end-to-end.

Accessing intermediate activations in transformers:

```python
# Use output_hidden_states to get per-layer outputs
with torch.no_grad():
    outputs = model(input_ids, output_hidden_states=True)
    
# outputs.hidden_states is a tuple of [batch, seq, hidden_size] tensors
# Index 0: after embedding
# Index 1: after block 0
# Index 2: after block 1
# ...
for i, hidden in enumerate(outputs.hidden_states):
    print(f"Layer {i}: {hidden.shape}, mean={hidden.mean().item():.4f}")
```

---

## Practical Takeaways

- Never debug a from-scratch LLM by only looking at final generated text. Compare
  intermediate tensors.
- Use random weights, not pre-trained weights, for the initial comparison.
- Use a 2-layer model for speed. The bug at layer 0 will be the same in a 18-layer
  model.
- The first layer that diverges is the bug location.
- For Gemma-family models specifically: check the RMSNorm formula first.
- Mean and max absolute error are the useful diagnostics. Print both.

---

## Further Work

- Write a general-purpose comparison harness that automatically compares all layers
  of any two PyTorch `nn.Module` objects given identical inputs and weights.
- Add gradient comparison: verify that gradients backpropagate identically through
  both implementations (useful for training, not just inference).
- Extend the harness to compare attention weights (the softmax output) for debugging
  attention mask issues.
