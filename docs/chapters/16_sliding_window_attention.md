# Chapter 16: Sliding-Window Attention (SWA)

---

## Purpose

This chapter explains Sliding-Window Attention (SWA), which reduces KV cache size
by restricting each token's attention to only a fixed window of recent past tokens
rather than the full context. The key implementation insight is that tokens outside
the window can be evicted from the KV cache entirely, capping cache size at the
window size regardless of sequence length.

---

## Core Concepts

### Standard (full) causal attention

In standard causal self-attention, each token attends to all prior tokens:

```
Token at position i can attend to positions: 0, 1, 2, ..., i
```

The attention weight matrix is lower-triangular. For a sequence of length N, the KV
cache stores N × (overhead per token) bytes.

### Sliding-window restriction

SWA restricts each token's attention window:

```
Token at position i can attend to positions: max(0, i-W), ..., i
```

where W is the window size (e.g., 512, 1024, 4096).

Tokens at positions j < (i - W) are outside the window and cannot be attended to.
Because they will never be attended to again, their K and V entries can be evicted
from the cache. This caps the KV cache size at W × (overhead per token), regardless
of sequence length.

### The 5:1 layer mixing pattern in Gemma 3/4

Pure SWA has a limitation: important information from early in the sequence (e.g.,
the system prompt at position 0) is inaccessible to tokens far into the sequence.

The solution: interleave SWA layers with full global attention layers:

- **Gemma 3/4**: 5 SWA layers → 1 global attention layer → 5 SWA layers → 1 global...
  (`sliding_window_pattern: [true, true, true, true, true, false]`)
- **Mistral 7B**: alternating SWA/global layers.
- **Gemma 2**: SWA and global layers mixed.

The global layers provide access to the full context, ensuring important information
is not permanently lost. The SWA layers provide compute/cache efficiency for the
majority of computations.

### KV cache reduction numbers

From the speaker's benchmark (a specific architecture setup):

| Configuration | KV cache at context length |
|---|---|
| MHA (baseline) | 77 GB |
| MHA + SWA | 13.9 GB |
| GQA (standalone) | 19.3 GB |
| GQA + SWA | 3.5 GB |

SWA provides a roughly 5-6× cache reduction in this example, and combining GQA +
SWA gives a roughly 22× total reduction compared to baseline MHA.

---

## Technical Background

### The attention mask for SWA

Standard causal attention uses a lower-triangular mask. SWA uses a banded mask:

```
Standard causal (full):      Sliding window (W=3):
[[1, 0, 0, 0, 0],            [[1, 0, 0, 0, 0],
 [1, 1, 0, 0, 0],             [1, 1, 0, 0, 0],
 [1, 1, 1, 0, 0],             [1, 1, 1, 0, 0],
 [1, 1, 1, 1, 0],             [0, 1, 1, 1, 0],
 [1, 1, 1, 1, 1]]             [0, 0, 1, 1, 1]]

1 = attend, 0 = mask out (set to -inf before softmax)
```

Row 3 (0-indexed) in the sliding window case attends only to positions 1, 2, 3
(a window of 3), not to position 0.

In additive mask form (added before softmax):
```python
import torch

def sliding_window_mask(seq_len: int, window: int) -> torch.Tensor:
    """
    Returns additive attention mask for sliding window.
    0 where attention is allowed, -inf where it is masked.
    Shape: [seq_len, seq_len]
    """
    mask = torch.full((seq_len, seq_len), float("-inf"))
    for i in range(seq_len):
        start = max(0, i - window + 1)
        mask[i, start:i+1] = 0.0
    return mask
```

### KV cache eviction in SWA

During autoregressive decode with SWA:
- Window size = W
- At step N (generating token N): only the K and V for tokens N-W+1 through N are needed.
- K and V for tokens 0 through N-W are outside the window and can be dropped.

A sliding window KV cache:

```python
class SlidingWindowKVCache:
    """KV cache for a sliding window attention layer."""
    
    def __init__(self, window_size: int):
        self.window_size = window_size
        self.k = None  # [batch, n_heads, window, head_dim]
        self.v = None
    
    def update(self, k_new, v_new):
        """Append new K/V and evict entries outside the window."""
        if self.k is None:
            self.k = k_new
            self.v = v_new
        else:
            self.k = torch.cat([self.k, k_new], dim=2)
            self.v = torch.cat([self.v, v_new], dim=2)
        
        # Evict entries older than the window
        if self.k.shape[2] > self.window_size:
            self.k = self.k[:, :, -self.window_size:, :]
            self.v = self.v[:, :, -self.window_size:, :]
        
        return self.k, self.v
    
    @property
    def current_len(self) -> int:
        return 0 if self.k is None else self.k.shape[2]
```

The cache never grows beyond `window_size`, regardless of sequence length.

### SWA does not reduce prefill FLOPs significantly

SWA reduces KV cache size (memory) and decode step cost (memory bandwidth). However,
during the prefill phase (processing the full prompt), the attention computation is
still O(T × W) per layer, not O(T²). For large T and reasonable W, this is a
meaningful compute reduction, but the primary benefit is memory.

---

## Code Walkthrough

No code file is provided in the chapter transcript.

### Implementing SWA in a transformer block

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SlidingWindowAttention(nn.Module):
    """
    Self-attention with sliding window restriction.
    
    Args:
        d_model: Hidden dimension.
        n_heads: Number of attention heads.
        window_size: Number of past tokens each position can attend to
                     (including itself).
    """
    
    def __init__(self, d_model: int, n_heads: int, window_size: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
    
    def _build_sliding_mask(self, T: int, device) -> torch.Tensor:
        """
        Build sliding window causal mask.
        Returns: [T, T] additive mask (0 or -inf).
        """
        # Start with standard causal mask
        causal = torch.triu(
            torch.full((T, T), float("-inf"), device=device),
            diagonal=1
        )
        # Apply window: also mask out positions more than window_size steps back
        if self.window_size < T:
            window_mask = torch.tril(
                torch.full((T, T), float("-inf"), device=device),
                diagonal=-(self.window_size)
            )
            causal = causal + window_mask
        return causal  # [T, T]
    
    def forward(
        self,
        x: torch.Tensor,  # [B, T, d_model]
    ) -> torch.Tensor:
        B, T, _ = x.shape
        
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # q, k, v: [B, n_heads, T, head_dim]
        
        # Build sliding window mask
        mask = self._build_sliding_mask(T, x.device)  # [T, T]
        mask = mask.unsqueeze(0).unsqueeze(0)           # [1, 1, T, T]
        
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        # scores: [B, n_heads, T, T]
        scores = scores + mask
        
        weights = F.softmax(scores, dim=-1)
        output = torch.matmul(weights, v)  # [B, n_heads, T, head_dim]
        
        output = output.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(output)


class HybridTransformerLayer(nn.Module):
    """
    Transformer layer that can be either sliding-window or full attention,
    controlled by the is_sliding parameter.
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: int,
        is_sliding: bool,
    ):
        super().__init__()
        self.is_sliding = is_sliding
        self.norm1 = nn.RMSNorm(d_model)
        self.norm2 = nn.RMSNorm(d_model)
        
        if is_sliding:
            self.attn = SlidingWindowAttention(d_model, n_heads, window_size)
        else:
            # Full global attention (standard MHA or GQA)
            self.attn = nn.MultiheadAttention(
                d_model, n_heads, batch_first=True, bias=False
            )
        
        # Standard MLP (omitted for brevity)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=False),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=False),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm + attention + residual
        normed = self.norm1(x)
        if self.is_sliding:
            attn_out = self.attn(normed)
        else:
            attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + attn_out
        
        # Pre-norm + MLP + residual
        x = x + self.mlp(self.norm2(x))
        return x


def build_gemma3_layers(
    n_layers: int,
    d_model: int,
    n_heads: int,
    window_size: int,
    pattern: list[bool],  # e.g. [True, True, True, True, True, False]
) -> nn.ModuleList:
    """Build transformer layers with Gemma 3's sliding window pattern."""
    layers = []
    for i in range(n_layers):
        is_sliding = pattern[i % len(pattern)]
        layers.append(HybridTransformerLayer(d_model, n_heads, window_size, is_sliding))
    return nn.ModuleList(layers)
```

---

## Implementation Details

### Sliding window mask construction

Two equivalent approaches:

**Approach 1: Loop-based (clear but slow)**
```python
def swa_mask_loop(T: int, W: int) -> torch.Tensor:
    mask = torch.full((T, T), float("-inf"))
    for i in range(T):
        start = max(0, i - W + 1)
        mask[i, start:i+1] = 0.0
    return mask
```

**Approach 2: Diagonal-based (fast)**
```python
def swa_mask_fast(T: int, W: int, device="cpu") -> torch.Tensor:
    # Standard causal: mask future (upper triangle)
    future_mask = torch.triu(torch.ones(T, T, device=device), diagonal=1).bool()
    # Window mask: mask positions more than W steps in the past
    past_mask = torch.tril(torch.ones(T, T, device=device), diagonal=-(W)).bool()
    
    # Combine: mask = -inf where either is True
    combined = future_mask | past_mask
    mask = torch.zeros(T, T, device=device)
    mask[combined] = float("-inf")
    return mask
```

### Position IDs in SWA during decode

During the decode phase with SWA, the position ID of the current token is its absolute
position in the sequence (e.g., token 1500 has position ID 1500), not its position
within the window. RoPE must use absolute positions to correctly encode relative
distances. Only the KV cache is windowed; the position encoding is not.

### Interaction with GQA in the same layer

GQA and SWA are orthogonal and can be combined in the same layer:

```python
# Both GQA (n_kv_heads < n_heads) and SWA (window restriction) in one layer:
class GQA_SWA(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, window_size):
        # Q projection: n_heads
        # K, V projections: n_kv_heads (GQA)
        # Window mask: window_size (SWA)
        ...
```

---

## Mermaid Diagrams

### Standard vs sliding-window attention pattern

```mermaid
flowchart TD
    subgraph Full Causal Attention
        T5a["Token 5"] --> T4a["Token 4"]
        T5a --> T3a["Token 3"]
        T5a --> T2a["Token 2"]
        T5a --> T1a["Token 1"]
        T5a --> T0a["Token 0 - all past accessible"]
    end

    subgraph Sliding-Window Attention W=3
        T5b["Token 5"] --> T4b["Token 4"]
        T5b --> T3b["Token 3"]
        T5b --> T2b["Token 2 (window edge)"]
        T5b -. "masked out" .-> T1b["Token 1"]
        T5b -. "masked out" .-> T0b["Token 0"]
    end
```

### Gemma 3 layer pattern (5:1 SWA:global)

```mermaid
flowchart LR
    L0[Layer 0 SWA] --> L1[Layer 1 SWA]
    L1 --> L2[Layer 2 SWA]
    L2 --> L3[Layer 3 SWA]
    L3 --> L4[Layer 4 SWA]
    L4 --> L5[Layer 5 GLOBAL]
    L5 --> L6[Layer 6 SWA]
    L6 --> L7[Layer 7 SWA]
    L7 --> L8[Layer 8 SWA]
    L8 --> L9[Layer 9 SWA]
    L9 --> L10[Layer 10 SWA]
    L10 --> L11[Layer 11 GLOBAL]
    L11 --> L12[...]
    style L5 fill:#ffcccc
    style L11 fill:#ffcccc
```

---

## Debugging Notes

**Problem:** SWA produces wrong outputs compared to full attention.
- Check the mask construction. A common error: using a fixed-size window that does not
  adjust for short sequences (when `seq_len < window_size`, the mask should be the
  standard causal mask, not a banded mask).

**Problem:** The first few layers look correct but later layers diverge.
- If later SWA layers do not have access to information they need (because it was
  outside their window), and no global layer is nearby, information is permanently
  lost. Check that global layers are correctly implemented and spaced.

**Problem:** `nan` values in attention weights.
- If the entire row of the sliding window mask is `-inf` (e.g., window=0 by accident),
  softmax of all-`-inf` produces `nan`. Check window size > 0.

**Problem:** KV cache grows beyond window size.
- The SlidingWindowKVCache above evicts old entries. If you use the standard
  DynamicCache from transformers, it does not evict — it stores the full sequence.
  For SWA layers, use a specialized cache that respects the window boundary.

---

## Comparison With Hugging Face Transformers

The `transformers` library handles SWA through the `sliding_window` config parameter.
For Gemma-family models, the `sliding_window_pattern` list is used to assign each layer
as SWA or global.

In newer transformers (4.36+), the cache class `SlidingWindowCache` handles eviction:

```python
from transformers import SlidingWindowCache

# SlidingWindowCache automatically evicts old entries for SWA layers
cache = SlidingWindowCache()
outputs = model(input_ids, past_key_values=cache, use_cache=True)
```

A from-scratch implementation must replicate this eviction behavior manually.

---

## Practical Takeaways

- SWA restricts each token's attention to the most recent W tokens.
- K and V outside the window can be evicted, capping cache size at W × overhead_per_token.
- SWA is most powerful when combined with periodic global layers (Gemma 3/4 use 5:1).
- The attention mask for SWA is a band matrix: causal on the upper triangle, windowed
  on the lower triangle.
- GQA and SWA are independent and stack multiplicatively: GQA+SWA at 4× and 5×
  reduction gives ~20× total cache reduction vs baseline MHA.
- Position IDs use absolute positions during decode; only the KV cache is windowed.

---

## Further Work

- Implement the sliding window mask and verify it produces the correct band pattern.
- Build a SlidingWindowKVCache and verify that it never exceeds the window size.
- Measure the speed and memory difference between full causal attention and SWA at
  different sequence lengths (512, 2K, 8K, 32K tokens).
- Study the Mistral 7B paper (arXiv:2310.06825) for the original SWA motivation and
  initial results in production models.
