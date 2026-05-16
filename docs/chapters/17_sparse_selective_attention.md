# Chapter 17: Sparse and Selective Attention Trends

---

## Purpose

This chapter describes two related ideas that go beyond the fixed-window restriction
of SWA: sparse attention (where the set of attended positions is determined by a
learned selection mechanism) and the broader trend of replacing attention layers with
alternative operators (Mamba/SSM layers). Both approaches aim to reduce KV cache size
while maintaining or improving model quality.

---

## Core Concepts

### Sparse attention: learned vs fixed windows

Standard Sliding-Window Attention (SWA) uses a fixed, deterministic window. For each
token at position i, it attends to positions max(0, i-W) through i.

DeepSeek V3's sparse attention (called "deep sparse attention" by the speaker) uses the
same restriction concept but makes the selection learned:

- Instead of always attending to the W most recent tokens, the model learns a selection
  function that identifies which past W (or fewer) tokens are most informative.
- The selection module outputs a set of position indices for each query token.
- Only the K and V entries at the selected positions participate in attention.
- Unselected positions are masked out.

The speaker summarizes:
> "The idea is the same. We restrict some tokens we can attend in the past. But instead
> of choosing them in a deterministic way, it's learned. It's still deterministic but
> it's like learned during training."

### Why learned selection is better than fixed windows

A fixed window of size W always includes positions i-W through i. But position i-W
may be completely irrelevant, and position i-2W may be crucially important.

A learned selection can choose, for a given token, the W positions that matter most
based on the context learned during training. This is more flexible than a fixed window.

However, learned selection is more complex to implement and train:
- The selection must be differentiable or use approximate gradients.
- The selection pattern must generalize across different inputs.

### GLM 5.1 and the convergence of sparse + latent attention

The speaker highlights GLM 5.1 (released around the time of recording, May 2025)
as the leading open-weight model for coding and general use at that time, and notes
that it uses both MLA (latent attention) and sparse attention together:

> "GLM 5.1 is the flagship model, the best open-weight model when it comes to coding
> and also jetting and so forth. So if you go to the benchmarks right now, that's the
> strongest model and it is also using both latent attention and sparse attention."

This represents a convergence: combining MLA (for K/V compression) with sparse
selection (for further reducing the effective number of K/V entries accessed per step).

### Mamba/SSM replacement layers

Beyond modifying attention, some architectures replace attention layers entirely in
some positions with Mamba 2 layers (a state-space model / SSM):

- **Mamba** (Gu and Dao, 2023) is a selective SSM that processes sequences in O(N)
  time and O(1) memory (constant recurrent state, no K/V cache).
- **Mamba 2** extends this with more efficient implementations and better scaling.

Neotron 3 (NVIDIA, based on Megatron-LM) uses a hybrid architecture:
- Some layers use GQA-based attention.
- Some layers are replaced by Mamba 2 layers.

Benefits of Mamba layers:
- No KV cache (O(1) memory per layer, regardless of sequence length).
- O(N) inference time (vs O(N²) for full attention).

Drawbacks:
- Less expressive than attention for tasks requiring selective access to arbitrary
  past positions.
- Harder to fine-tune from attention-only checkpoints.

### Mixture-of-experts (MoE) hybrid

Neotron 3 also uses a "latent mixture of experts" — a variant of MoE that applies
the latent compression idea (from MLA) to the experts as well. The speaker notes:

> "They also have a modification of the mixture of experts using this latent idea,
> kind of like analogous to Multi-Latent Attention."

This is a more advanced architectural variation that the chapter touches on briefly
without full detail.

---

## Technical Background

### What makes a selection mechanism trainable

For learned token selection to be trainable:

**Option 1: Top-k softmax routing (hard selection with straight-through estimator)**
```
selection_scores = query @ W_select         # [T, T] score per (query, key) pair
selected_mask = top_k_mask(selection_scores, k=W)  # Binary mask: top-k positions
```

The top-k operation is not differentiable. Common workarounds:
- Straight-through estimator: forward pass uses hard selection, backward pass
  uses gradient of the continuous selection scores.
- Gumbel-softmax relaxation.
- Attention-based routing with a smaller auxiliary attention head.

**Option 2: Learned positional patterns**
The selection can be a learned set of offsets relative to the current position,
optimized during training but fixed at inference. This is the approach described
for DeepSeek V3's sparse attention.

### Mamba 2 state-space model

Mamba compresses the past into a fixed-size recurrent state `h` of size `d_state`:

```
At each step t:
  h_t = A * h_{t-1} + B * x_t   # recurrent update
  y_t = C * h_t + D * x_t       # output
```

Where A, B, C, D are learned matrices (in Mamba 2, these are heads-like parallel
structures). The state `h` has fixed size regardless of sequence length.

The trade-off vs attention:
- Attention: O(N) cache, O(N) decode FLOPs, O(N²) prefill FLOPs per layer.
- Mamba: O(1) cache (recurrent state), O(1) decode FLOPs, O(N) prefill FLOPs per layer.
- Mamba is much cheaper at long sequences but less flexible (the recurrent state
  compresses the full past into a fixed bottleneck).

---

## Code Walkthrough

No code file is provided in this chapter transcript. The chapter is primarily a trend
survey.

### Schematic sparse attention mask

```python
import torch

def learned_sparse_mask(
    T: int,
    k: int,
    selection_indices: torch.Tensor,  # [T, k] — selected past positions per query
) -> torch.Tensor:
    """
    Build a sparse attention mask from learned selections.
    
    Args:
        T: Sequence length.
        k: Number of selected positions per query.
        selection_indices: For each of T queries, the k past positions to attend to.
                           Shape: [T, k].
    Returns:
        mask: [T, T] additive mask (0 or -inf).
    """
    mask = torch.full((T, T), float("-inf"))
    for i in range(T):
        # Always attend to self
        mask[i, i] = 0.0
        # Attend to selected positions
        selected = selection_indices[i]  # [k] position indices
        valid = selected[selected <= i]  # only past positions (causal)
        mask[i, valid] = 0.0
    return mask
```

### Mamba-like recurrent state update (pseudocode)

```python
def mamba_step(x_t, h_prev, A, B, C, D):
    """
    One step of a Mamba-like SSM.
    
    x_t: [d_model] — current input
    h_prev: [d_state] — previous state
    A, B, C, D: learned matrices
    """
    # State update
    h_t = A @ h_prev + B @ x_t  # [d_state]
    # Output
    y_t = C @ h_t + D * x_t    # [d_model]
    return y_t, h_t
```

---

## Implementation Details

### Why Mamba and attention are combined in hybrid architectures

Full Mamba models perform well on many language modeling benchmarks, but they struggle
on tasks that require attending to specific past positions based on current context
(e.g., in-context learning, multi-hop reasoning that references specific prior
information).

Attention excels at these tasks but has O(N) memory cost.

Hybrid architectures use Mamba for the majority of layers (cheap, O(1) memory) and
attention for a smaller number of layers (expensive but necessary for recall). The
result: strong performance at much lower memory cost than pure attention models.

### Neotron 3 architecture summary

Based on the speaker's description:
- Built on Megatron-LM codebase.
- Uses GQA in attention layers.
- Replaces some attention layers with Mamba 2 layers.
- Uses latent MoE (mixture of experts with latent compression).
- Released by NVIDIA, competes with larger models due to efficiency.

---

## Mermaid Diagrams

### Fixed window vs learned sparse attention

```mermaid
flowchart TD
    subgraph Fixed SWA - Sliding Window
        Q_swa[Query at position 10] --> Past4[Position 9]
        Q_swa --> Past3[Position 8]
        Q_swa --> Past2[Position 7]
        Q_swa -. "masked" .-> Past1[Position 6]
        Q_swa -. "masked" .-> Past0[Position 5 and earlier]
    end

    subgraph Learned Sparse Attention
        Q_sparse[Query at position 10] --> Sel1[Position 9 - selected]
        Q_sparse -. "skipped" .-> Skip1[Position 8]
        Q_sparse --> Sel2[Position 7 - selected]
        Q_sparse -. "skipped" .-> Skip2[Position 6]
        Q_sparse --> Sel3[Position 4 - selected far back]
    end
```

### Hybrid architecture (attention + Mamba)

```mermaid
flowchart TD
    Input[Token Embeddings] --> L0[Layer 0: Attention GQA]
    L0 --> L1[Layer 1: Mamba 2 - no KV cache]
    L1 --> L2[Layer 2: Mamba 2 - no KV cache]
    L2 --> L3[Layer 3: Attention GQA]
    L3 --> L4[Layer 4: Mamba 2 - no KV cache]
    L4 --> Dots[...]
    Dots --> Output[Output Logits]
    
    style L0 fill:#cce5ff
    style L3 fill:#cce5ff
    style L1 fill:#d4edda
    style L2 fill:#d4edda
    style L4 fill:#d4edda
```

---

## Debugging Notes

**Problem:** Learned sparse selection produces different patterns at each input,
causing non-deterministic KV cache structure.
- This is expected behavior. The selection is input-dependent. For debugging, use a
  fixed selection (e.g., always the nearest W tokens) and verify correctness, then
  introduce the learned selection.

**Problem:** Hybrid Mamba/attention model produces correct outputs at short sequences
but drifts at long sequences.
- Mamba's recurrent state has fixed size. At very long sequences, information that
  is important early on may be "forgotten" by the state compression. This is a
  fundamental limitation of SSMs, not a bug. Global attention layers help mitigate
  this, but the model may still underperform pure attention at very long sequences
  for recall-intensive tasks.

**Problem:** Cannot find the sparse attention selection module in the DeepSeek V3
transformers implementation.
- DeepSeek V3's architecture was released after the speaker's recording (December 2024).
  Check the current `transformers` repository for `modeling_deepseek_v3.py` or the
  official DeepSeek GitHub.

---

## Comparison With Hugging Face Transformers

As of early 2025:
- **Mamba 2** is available in transformers via `MambaMixer` and the `Jamba`/`Zamba`
  model families (hybrid Mamba+attention models from AI21 Labs).
- **Learned sparse attention** (DeepSeek V3 style) is available in the DeepSeek V3
  model implementation in transformers.
- **Standard SWA** is well-supported across Mistral, Gemma, and others.

For study purposes, the Jamba model in transformers is a good reference for hybrid
attention+Mamba architectures.

---

## Practical Takeaways

- Sparse attention (like SWA) restricts which past tokens are accessed, but the learned
  variant selects based on content rather than position.
- DeepSeek V3 uses learned sparse selection and is one of the strongest models using this.
- GLM 5.1 (as of the recording's date) combines MLA + sparse attention.
- Mamba/SSM layers are a fundamentally different alternative to attention: O(1) memory
  but less flexible retrieval.
- Hybrid architectures (Neotron 3, Jamba) use both attention and Mamba/SSM layers.
- The trend in 2025 is toward combining multiple techniques: GQA + SWA + sparse selection
  + KV quantization, often in the same model.

---

## Further Work

- Read the Jamba model card and architecture description (AI21 Labs, 2024) for a
  concrete hybrid attention+Mamba implementation.
- Read the Mamba paper (Gu and Dao, 2023, arXiv:2312.00752) for the SSM recurrence.
- Read the DeepSeek V3 technical report for the sparse attention selection mechanism.
- Implement a simple recurrent SSM layer in PyTorch and compare its memory usage
  to attention at 10K and 100K sequence lengths.
