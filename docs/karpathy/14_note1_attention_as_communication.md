# Chapter 14: Note 1 — Attention as Communication

---

## Purpose

This is the first of six conceptual notes Karpathy delivers after implementing the self-attention head. Each note clarifies a specific aspect of how attention works. Note 1 reframes attention as a **communication mechanism on a directed graph**. This abstraction is more general than the "weighted average" framing and helps explain why attention is such a powerful and general mechanism.

---

## Core Concepts

### Attention as a graph operation

The most general way to think about attention is as an operation on a **directed graph**:

- Each token is a **node**.
- Directed **edges** indicate which tokens can communicate with which other tokens.
- Each node has a vector of information.
- Each node aggregates information from all nodes that have edges pointing to it, via a weighted sum.
- The weights on the edges are **data-dependent** — they are computed from the content of the nodes.

### The specific graph for causal language modelling

In the decoder (causal) attention used for language modelling:

- With `block_size = 8`, there are 8 nodes.
- Token 0 is pointed to only by itself (no past).
- Token 1 is pointed to by tokens 0 and 1.
- Token 2 is pointed to by tokens 0, 1, and 2.
- ...
- Token 7 is pointed to by all 8 tokens.

This gives a lower-triangular directed graph structure — each node can only receive information from its past.

### Generality of attention

Karpathy explicitly states: attention is not limited to this specific graph structure. It supports **arbitrary directed graphs**. Depending on the connectivity you define (through the attention mask), you can:

- Allow all-to-all communication (encoder attention — every node sees every other).
- Allow causal (past-to-present only) communication (decoder attention).
- Allow sliding window communication (each node sees only nearby nodes).
- Allow cross-source communication (cross-attention — keys and values from a different set of nodes).

This generality is what makes attention such a universal building block.

### Data-dependent aggregation

The edge weights in the graph are not fixed — they depend on the content of the nodes. The query-key dot product measures "how much does this node's query align with that node's key?" and produces the edge weight. This is fundamentally different from convolution (fixed spatial kernels) or recurrence (fixed recurrent weights).

---

## Technical Background

### Graph notation

Let $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ where:

- $\mathcal{V} = \{0, 1, \ldots, T-1\}$ — token nodes.
- $\mathcal{E} = \{(s, t) : s \leq t\}$ — directed edges (source → target) for causal attention.

At each node $t$, the output is:

$$\text{out}_t = \sum_{s: (s,t) \in \mathcal{E}} \alpha_{ts} \cdot v_s$$

where $\alpha_{ts}$ = softmax$(q_t \cdot k_s / \sqrt{d})$ over all $s \in \mathcal{N}(t)$ (the incoming neighbours of $t$).

For encoder attention, $\mathcal{E}$ includes all pairs $(s, t)$ — a fully connected graph.

### Self-attention is not a fixed filter

A convolution with kernel size 3 always applies the same weights to tokens at offsets {-1, 0, +1}. Self-attention's "filter" changes for every input — a token attending to a consonant in one sequence might attend to a vowel in another sequence. This adaptivity is the key advantage.

### The batch dimension

Karpathy notes: the `B` batch dimension contains `B` **independent** pools of tokens. Tokens in different batch elements never communicate. The batch dimension is purely for computational efficiency (parallelism), not a communication channel.

---

## Code Walkthrough

No new code is introduced in this note. The `Head` class from Chapter 13 already implements this communication mechanism.

To inspect the directed graph structure, examine the attention weight matrix:

```python
# After forward pass, inspect wei for one batch element and one step
# (Before the tril masking in the Head):
with torch.no_grad():
    # Hypothetical: extract wei before softmax
    x = torch.randn(1, 8, 32)   # B=1, T=8, C=32
    head = Head(16)
    k = head.key(x)    # [1, 8, 16]
    q = head.query(x)  # [1, 8, 16]
    wei_raw = q @ k.transpose(-2, -1) * 16**-0.5   # [1, 8, 8]
    print(wei_raw[0])   # [8, 8] raw attention logits before masking
```

The non-zero lower-triangular structure after masking + softmax shows the graph connectivity.

---

## Implementation Details

- **Graph structure is encoded in the mask**: the `tril` mask is the adjacency matrix of the directed graph. Different mask shapes create different graph topologies.
- **Self-loops**: the diagonal of `tril` is 1 (token `t` can attend to itself). This means every node has a self-loop — a token can incorporate its own information into its output.
- **Edge weights sum to 1**: after softmax, the outgoing edge weights from each node (i.e., the row of the attention weight matrix) sum to 1. This is a normalised aggregation (a weighted average, not a sum).
- **Multiple heads**: in multi-head attention (Chapter 21), there are multiple directed graphs simultaneously — each head learns a different pattern of communication. They are like different "channels" of communication running in parallel.

---

## Code Examples

```python
# Visualise the communication graph for T=5
import torch

T = 5
tril = torch.tril(torch.ones(T, T))

print("Adjacency matrix (who can communicate with whom):")
print(tril.int())
# tensor([[1, 0, 0, 0, 0],   # token 0 receives from: {0}
#         [1, 1, 0, 0, 0],   # token 1 receives from: {0,1}
#         [1, 1, 1, 0, 0],   # token 2 receives from: {0,1,2}
#         [1, 1, 1, 1, 0],   # token 3 receives from: {0,1,2,3}
#         [1, 1, 1, 1, 1]])  # token 4 receives from: {0,1,2,3,4}

# For encoder attention (all-to-all):
encoder_adj = torch.ones(T, T)
print("\nEncoder adjacency:")
print(encoder_adj.int())
```

---

## Mermaid Diagrams

### Directed graph for T=4 causal attention

```mermaid
graph LR
    T0((Token 0)) -->|self| T0
    T0 -->|attend| T1((Token 1))
    T0 -->|attend| T2((Token 2))
    T0 -->|attend| T3((Token 3))
    T1 -->|attend| T1
    T1 -->|attend| T2
    T1 -->|attend| T3
    T2 -->|attend| T2
    T2 -->|attend| T3
    T3 -->|attend| T3

    note["Arrows show: source token can be\nattended to by destination token\n(information flows along arrow direction)"]
```

### Attention as weighted aggregation on graph

```mermaid
flowchart TD
    subgraph "At token 3 (T=4)"
        A["Token 0\nv_0"] -->|"weight α_{3,0}"| S["Weighted sum\nout_3 = Σ α_{3,s} · v_s"]
        B["Token 1\nv_1"] -->|"weight α_{3,1}"| S
        C["Token 2\nv_2"] -->|"weight α_{3,2}"| S
        D["Token 3\nv_3"] -->|"weight α_{3,3}"| S
    end
    note["α_{3,s} = softmax(q_3 · k_s / √d)\nData-dependent edge weights"]
```

---

## Debugging Notes

- **Communication direction confusion**: in the attention matrix `wei[t, s]`, the row index `t` is the "receiver" and column index `s` is the "sender". High `wei[t, s]` means token `t` attends strongly to token `s`. This can be confusing: information flows from `s` to `t` even though `s < t` in the causal case.
- **Self-loop importance**: if you accidentally mask the diagonal, each token cannot attend to itself. At position 0, the entire row would be masked to `-inf`, causing NaN in softmax.
- **Batch as independent graphs**: do not mistake the batch dimension for inter-sequence communication. `B=4` means 4 independent sequences running in parallel, each with their own 8-node graph. They never share information.

---

## Practical Takeaways

1. Attention is a message-passing algorithm on a directed graph: each node aggregates messages from its neighbours (via a weighted sum), where the weights are computed from the nodes' content.
2. The causal language modelling graph is lower triangular: token `t` can only receive from positions `0` through `t`.
3. The mask defines the graph topology. Changing the mask changes which tokens communicate — enabling encoder, decoder, or arbitrary topologies.
4. The batch dimension contains independent graphs. Tokens across different batch elements never communicate.
5. The adaptivity of attention (data-dependent edge weights) is its key advantage over fixed operations like convolution.

---

## Further Work

- Implement sliding-window attention: allow each token to attend only to the `k` most recent tokens. What mask shape does this require?
- Implement a star-topology attention: one designated "global" token can attend to all others, but non-global tokens can only attend to the global token and themselves. How would you construct this mask?
- Read about graph attention networks (GATs): how do they compare to Transformer self-attention? What are the differences in the graph topology and aggregation?
- What is the maximum number of edges in a causal attention graph with T nodes? What fraction of edges are used vs. the maximum (fully connected)?
