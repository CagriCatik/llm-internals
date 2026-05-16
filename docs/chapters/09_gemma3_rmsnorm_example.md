# Chapter 09: The Gemma 3 RMSNorm Example

---

## Purpose

This chapter resolves the debugging case from Chapters 07-08. The speaker applies the
RMSNorm fix discovered in the transformers source, verifies the fix using the
layer-comparison tool, and reflects on what was learned. The conclusion is that
implementing from scratch is not about producing fast or production-ready code —
it is about forcing understanding of architectural details that papers omit.

---

## Core Concepts

### The fix

The speaker copied the standard RMSNorm into the Gemma 3 from-scratch implementation.
The standard formula uses `weight` initialized to 1.0. Gemma's formula uses
`(1.0 + weight)` with `weight` initialized to 0.0.

When loading pre-trained weights, the saved weight values in Gemma's checkpoint are
centered near zero (because they were trained with the Gemma formula). Applying those
weights with the standard formula (`output * weight`) means you are multiplying by
near-zero values, which collapses the activations. This is why the model generates
nonsense.

### Fix: two lines of code

```python
# Before (wrong):
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))  # wrong init for Gemma

    def forward(self, x):
        normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight  # wrong formula for Gemma

# After (correct for Gemma):
class GemmaRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))  # Gemma: zeros not ones

    def forward(self, x):
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.type_as(x) * (1.0 + self.weight)  # Gemma: 1 + weight
```

### The verification outcome

After applying the fix, the speaker re-runs the layer-comparison tool. The output now
shows all layers within tolerance:

```
[OK] embedding:               mean=0.000000, max=0.000000
[OK] block0_pre_attn_norm:    mean=0.000002, max=0.000018
[OK] block0_attention_output: mean=0.000003, max=0.000021
[OK] block0_output:           mean=0.000004, max=0.000031
[OK] block1_pre_attn_norm:    mean=0.000005, max=0.000042
...
```

With all layers verified, the speaker loads pre-trained weights and runs text generation.
The model produces coherent English text in response to the prompt.

### The final sanity check: text comparison

After verifying with random weights, the speaker:
1. Loads actual pre-trained weights into both implementations.
2. Generates text with the same prompt using both.
3. Compares the generated text.

If both generate identical text (or near-identical text with minor float16 rounding
differences), the implementation is confirmed correct.

```python
# Both should produce the same output
prompt = "Explain how an LLM works in two sentences."

# From-scratch implementation
my_output = my_model.generate(prompt, max_new_tokens=100)

# Reference (transformers)
hf_output = hf_model.generate(
    **tokenizer(prompt, return_tensors="pt"),
    max_new_tokens=100,
    do_sample=False,  # greedy, deterministic
)

print("My output:", my_output)
print("HF output:", tokenizer.decode(hf_output[0]))
# Should be identical or differ only in trailing whitespace/special tokens
```

---

## Technical Background

### Why the weight initialization matters when loading checkpoints

Saved model weights in a checkpoint are the result of training. If training was done
with `weight` initialized to 0.0 and the training objective optimized `(1 + weight)`,
the saved values are deviations from zero.

Loading these values into a module that expects `weight` initialized to 1.0 and
uses `output * weight` produces:
- At loading time: near-zero weights → near-zero output (collapsed activations).
- This explains the garbage output: the attention layers receive activations close to
  zero and produce uninformative attention patterns.

This is a weight-initialization-formula coupling: the initialization and the formula
must match for a checkpoint to be compatible.

### Why this is a training stability choice

The speaker explains the motivation:

**Standard RMSNorm:**
- `weight` starts at 1.0 (an offset from zero).
- Adam optimizer has to move this parameter away from 1.0.
- Adam's moment estimates (m_t, v_t) are computed relative to the current gradient,
  not relative to the distance from the optimal value.
- Parameters initialized far from zero can cause slower early convergence.

**Gemma RMSNorm:**
- `weight` starts at 0.0 (centered).
- Adam optimizer moves this from 0.0 toward optimal.
- Zero-centered parameters are in the sweet spot for Adam's assumptions.
- Training stability is improved, especially in early steps.

This is not a correctness requirement — both formulas can converge to good models.
It is a training efficiency and stability improvement.

---

## Code Walkthrough

The chapter does not include a code file. Below is a complete GemmaRMSNorm implementation
grounded in the transformers source code.

### Complete GemmaRMSNorm

```python
import torch
import torch.nn as nn

class GemmaRMSNorm(nn.Module):
    """
    RMSNorm as used in Gemma 1, 2, and 3.
    
    Differs from standard RMSNorm in two ways:
    1. weight parameter initialized to zeros (not ones).
    2. Forward uses (1.0 + weight) as scale factor (not weight directly).
    
    At initialization, (1 + 0) = 1, so behavior is identical to standard RMSNorm.
    After training, weight drifts from zero to represent deviations from identity.
    
    Args:
        dim: Feature dimension (last dimension of input tensor).
        eps: Small constant for numerical stability. Default: 1e-6.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # Key difference: zeros instead of ones
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS normalization in float32 for numerical stability
        # Input x: [B, T, dim]
        # rms: [B, T, 1] (keepdim=True for broadcasting)
        rms = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(rms + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Cast to float32 for normalization, then cast back
        normed = self._norm(x.float()).type_as(x)
        # Key difference: (1.0 + weight) not weight
        # weight shape: [dim], broadcasts over [B, T, dim]
        return normed * (1.0 + self.weight)
```

### Verifying equivalence at initialization

```python
import torch

dim = 64
eps = 1e-6

standard_norm = nn.RMSNorm(dim, eps=eps)  # PyTorch built-in (weight init ones)
gemma_norm = GemmaRMSNorm(dim, eps)

# Both norms at init should produce identical outputs
x = torch.randn(2, 10, dim)
with torch.no_grad():
    # Standard: weight=1, output * 1 = output
    out_standard = standard_norm(x)
    # Gemma: weight=0, output * (1+0) = output
    out_gemma = gemma_norm(x)

print(torch.allclose(out_standard, out_gemma, atol=1e-5))  # True
```

### Verifying divergence after weight update

```python
# Simulate one training step (different weight values)
with torch.no_grad():
    standard_norm.weight.fill_(0.5)   # weight=0.5, scale=0.5
    gemma_norm.weight.fill_(0.5)      # weight=0.5, scale=1.5

out_standard = standard_norm(x)  # scaled by 0.5
out_gemma = gemma_norm(x)        # scaled by 1.5

print(torch.allclose(out_standard, out_gemma))  # False
# The two norms diverge after weights change from their initial values
```

---

## Implementation Details

### Tensor shape at each operation

Input: `x` shape `[B, T, dim]`

| Operation | Result shape | Notes |
|-----------|-------------|-------|
| `x.float()` | `[B, T, dim]` | Cast to fp32 |
| `x.pow(2)` | `[B, T, dim]` | Element-wise square |
| `.mean(dim=-1, keepdim=True)` | `[B, T, 1]` | Mean over feature dim |
| `torch.rsqrt(rms + eps)` | `[B, T, 1]` | Inverse square root |
| `x * rsqrt` | `[B, T, dim]` | Broadcasting: `[B,T,dim]` \* `[B,T,1]` |
| `.type_as(x)` | `[B, T, dim]` | Cast back to original dtype |
| `* (1.0 + self.weight)` | `[B, T, dim]` | Broadcasting: `[B,T,dim]` \* `[dim]` |

### The epsilon value

Gemma uses `eps = 1e-6`. This is added to the variance before computing the square root
to prevent division by zero. Different models use different epsilon values:
- Llama: `eps = 1e-5`
- Gemma: `eps = 1e-6`
- DeepSeek: `eps = 1e-6`

Mismatched epsilon values cause small but detectable differences in normalized outputs.
Always read the exact value from the model's config.json (`rms_norm_eps` field).

### float32 casting pattern

The `.float()` cast inside the forward method and `.type_as(x)` cast back is a standard
practice in transformers. It prevents:
- Float16 underflow: very small values squared become zero.
- Float16 overflow: very large values squared exceed 65504.
- Numerical instability: the reciprocal square root is sensitive to the denominator.

This pattern is safe for both inference (no gradients) and training (gradients flow
through `.type_as()` correctly).

---

## Mermaid Diagrams

### Standard vs Gemma RMSNorm comparison

```mermaid
flowchart LR
    subgraph Standard RMSNorm
        S1[x] --> S2["x.pow(2).mean(-1)"]
        S2 --> S3["rsqrt(rms + eps)"]
        S3 --> S4["x * rsqrt"]
        S4 --> S5["* weight - init=ones"]
        S5 --> SOut[output]
    end

    subgraph Gemma RMSNorm
        G1[x] --> G2["x.float().pow(2).mean(-1)"]
        G2 --> G3["rsqrt(rms + eps)"]
        G3 --> G4["x * rsqrt"]
        G4 --> G5["* (1.0 + weight) - init=zeros"]
        G5 --> GOut[output]
    end
```

---

## Debugging Notes

**Problem:** After fixing the RMSNorm, the layer comparison still shows a mismatch.
- Check if there are multiple normalization layers in the block and you only fixed one.
  A standard transformer block has two RMSNorm layers: pre-attention and pre-MLP.
  Both must use the Gemma formula.

**Problem:** Layer comparison passes but text generation still differs.
- This can happen with small floating-point differences that accumulate over 18+ layers
  and hundreds of tokens. Use `torch.allclose` with relaxed tolerances (`atol=1e-2`)
  for float16 text comparison.
- Also verify the sampler: greedy decoding (argmax) should be deterministic and
  identical. If you use temperature sampling, the stochastic element means outputs
  will differ by design.

**Problem:** The fix works for Gemma 3 but not for other Gemma variants.
- Gemma 1, 2, and 3 all use the same GemmaRMSNorm formula (inherited through the
  class hierarchy). If a different Gemma variant misbehaves, check for other
  differences such as the logit soft-capping present in Gemma 2 but not Gemma 3.

---

## Comparison With Hugging Face Transformers

After applying the fix, your from-scratch model should match transformers exactly for
greedy (argmax) decoding. This confirms:

1. Your normalization is correct.
2. Your attention is correct.
3. Your MLP is correct.
4. Your weight loading is correct.
5. Your generation loop is correct.

The full verification:

```python
# Final verification: text generation comparison
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Reference
hf_model = AutoModelForCausalLM.from_pretrained("google/gemma-3-270m")
tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-270m")

# Your implementation (with weights loaded)
# my_model = load_my_implementation("google/gemma-3-270m")

prompt = "Explain how an LLM works in two sentences."
inputs = tokenizer(prompt, return_tensors="pt")

with torch.no_grad():
    hf_out = hf_model.generate(**inputs, max_new_tokens=50, do_sample=False)
    # my_out = my_model.generate(inputs["input_ids"], max_new_tokens=50)

hf_text = tokenizer.decode(hf_out[0], skip_special_tokens=True)
# my_text = tokenizer.decode(my_out[0], skip_special_tokens=True)

print("HF:", hf_text)
# print("Mine:", my_text)
# Both should be identical
```

---

## Practical Takeaways

- Gemma-family models use `(1.0 + weight)` with `weight` initialized to zeros.
  Copy-pasting standard RMSNorm will break Gemma.
- Broken RMSNorm is the most common cause of "garbage output" in Gemma
  from-scratch implementations.
- Verify at initialization: standard and Gemma RMSNorm should produce identical
  outputs when weights are at their initial values.
- After fixing, always re-verify with the layer comparison tool before loading
  pre-trained weights.
- The float32 cast inside RMSNorm is not optional for float16 inference — it prevents
  numerical instability.

---

## Further Work

- Implement a unit test for GemmaRMSNorm:
  - Test that output equals standard RMSNorm at initialization.
  - Test that output differs from standard RMSNorm after weight update.
  - Test that output shape matches input shape.
  - Test that output dtype matches input dtype (float16 in, float16 out).
- Find and document other normalization variants across model families (e.g., Qwen
  uses standard RMSNorm; Falcon 2 uses LayerNorm; GPT-2 uses LayerNorm).
- Measure the actual numerical difference between standard and Gemma RMSNorm after
  1000 gradient steps on a toy dataset.
