"""
gpt.py — Character-level decoder-only GPT trained on Tiny Shakespeare.

Architecture chapters (docs/karpathy/):
  02-03  tokeniser, train/val split, get_batch
  06     estimate_loss, AdamW training loop, GPU support
  12     token + positional embeddings, generate() with context crop
  13     single self-attention head: Q/K/V projections, causal mask, softmax
  21     multi-head attention: parallel heads concatenated + output projection
  22     feedforward block: 4× expansion → ReLU → contraction
  23     residual connections wrapping attention and feedforward (Block class)
  24     pre-norm LayerNorm inside each block, final LN before lm_head
  25     scaled hyperparameters (384/6/6/0.2), dropout throughout

Setup:
  pip install torch --index-url https://download.pytorch.org/whl/cu126
  pip install rich
  wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

Run:
  python gpt.py

After training:
  gpt_checkpoint.pt  — full checkpoint (weights + config + vocabulary)
  training.log       — tab-separated loss values for every eval step
"""

import logging
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    Progress, SpinnerColumn, TextColumn,
    BarColumn, MofNCompleteColumn, TimeElapsedColumn, TimeRemainingColumn,
)
from rich.table import Table

# ---------------------------------------------------------------------------
# Console + file logger
# ---------------------------------------------------------------------------
# rich.Console handles all terminal output (colour, panels, tables).
# logging writes a plain-text record to training.log — one line per eval step.
console = Console()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s\t%(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.FileHandler("training.log", mode="w")],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hyperparameters  (ch 25 — final scaled model)
# ---------------------------------------------------------------------------
batch_size    = 64      # B: independent sequences processed in parallel
block_size    = 256     # T: maximum context window in tokens
max_iters     = 5000    # total gradient steps
eval_interval = 500     # how often to pause and measure loss
learning_rate = 3e-4    # AdamW step size; lower than the bigram lr (1e-3)
eval_iters    = 200     # batches averaged per loss estimate (reduces noise)
n_embd        = 384     # C: embedding / residual-stream dimension
n_head        = 6       # number of attention heads  →  head_size = 384/6 = 64
n_layer       = 6       # number of stacked transformer blocks
dropout       = 0.2     # fraction of activations randomly zeroed during training

device        = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint    = Path("gpt_checkpoint.pt")

torch.manual_seed(1337)  # reproducibility across runs

# ---------------------------------------------------------------------------
# Data  (ch 01-02)
# ---------------------------------------------------------------------------
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Build character vocabulary: every distinct character becomes one token.
# sorted() gives a deterministic ordering so stoi/itos are stable across runs.
chars      = sorted(list(set(text)))
vocab_size = len(chars)                     # 65 for Tiny Shakespeare

stoi   = {ch: i for i, ch in enumerate(chars)}   # char → int
itos   = {i: ch for i, ch in enumerate(chars)}   # int  → char
encode = lambda s: [stoi[c] for c in s]           # string  → list[int]
decode = lambda l: "".join([itos[i] for i in l])  # list[int] → string

# Encode the entire dataset as a 1-D integer tensor.
data       = torch.tensor(encode(text), dtype=torch.long)  # shape [1_115_394]
n          = int(0.9 * len(data))
train_data = data[:n]   # 90 % — used for gradient updates
val_data   = data[n:]   # 10 % — never seen during training, used for eval

# ---------------------------------------------------------------------------
# Data loader  (ch 03)
# ---------------------------------------------------------------------------
def get_batch(split: str):
    """Sample a random mini-batch of (input, target) sequences.

    Both x and y have shape [batch_size, block_size].
    y[b, t] = x[b, t+1] — the target for every position is simply the next token.
    This is the self-supervised signal: no human labels required.
    """
    src  = train_data if split == "train" else val_data
    # Sample batch_size random starting positions, ensuring a full block fits.
    ix   = torch.randint(len(src) - block_size, (batch_size,))
    x    = torch.stack([src[i     : i + block_size    ] for i in ix])  # [B, T]
    y    = torch.stack([src[i + 1 : i + block_size + 1] for i in ix])  # [B, T]
    return x.to(device), y.to(device)

# ---------------------------------------------------------------------------
# Evaluation helper  (ch 06)
# ---------------------------------------------------------------------------
@torch.no_grad()  # disable gradient tracking — saves memory and time
def estimate_loss() -> dict:
    """Average cross-entropy loss over eval_iters batches for each split.

    Switching to model.eval() disables dropout so the measurement reflects
    the model's deterministic behaviour, not a stochastic sample of it.
    """
    out = {}
    model.eval()
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y      = get_batch(split)
            _, loss   = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()  # re-enable dropout before returning
    return out

# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------

class Head(nn.Module):
    """Single causal self-attention head.  (ch 13, dropout from ch 25)

    Each token at position t produces three vectors:
      q[t] — "what am I looking for?"
      k[t] — "what do I contain?"
      v[t] — "what will I communicate if attended to?"

    Affinity a[t,s] = q[t]·k[s] / √head_size.
    Dividing by √head_size keeps the dot-product variance ≈1 regardless of
    head_size, preventing softmax from saturating to a one-hot distribution.
    Future positions are masked to −∞ before softmax (causal / decoder-only).
    """

    def __init__(self, head_size: int):
        super().__init__()
        # Linear projections without bias — standard in transformer literature.
        self.key     = nn.Linear(n_embd, head_size, bias=False)
        self.query   = nn.Linear(n_embd, head_size, bias=False)
        self.value   = nn.Linear(n_embd, head_size, bias=False)
        # Lower-triangular mask registered as a buffer (not a parameter):
        # not updated by the optimiser, but moves to GPU with the model.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)  # randomly zero attention weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # C = n_embd (residual stream width)
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)

        # Scaled dot-product attention scores.
        # k.shape[-1] is head_size — the correct scale factor (not n_embd).
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T, T)

        # Apply causal mask: tokens cannot attend to future positions.
        # tril[:T, :T] handles sequences shorter than block_size at generation time.
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # (B, T, T)

        # Softmax turns scores into a proper probability distribution per row.
        wei = F.softmax(wei, dim=-1)   # (B, T, T)
        wei = self.dropout(wei)

        # Weighted sum of value vectors — the actual information aggregation.
        v   = self.value(x)            # (B, T, head_size)
        return wei @ v                 # (B, T, head_size)


class MultiHeadAttention(nn.Module):
    """num_heads independent attention heads run in parallel, then concatenated.  (ch 21)

    Multiple heads let the model attend to different aspects of the context
    simultaneously (e.g. one head for syntax, another for semantics).
    The concatenation is projected back to n_embd so the output fits the
    residual stream without changing its width.
    """

    def __init__(self, num_heads: int, head_size: int):
        super().__init__()
        self.heads   = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        # Output projection: maps [n_embd] → [n_embd] back into residual stream.
        self.proj    = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Run all heads independently and concatenate along the channel axis.
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, n_embd)
        return self.dropout(self.proj(out))                   # (B, T, n_embd)


class FeedForward(nn.Module):
    """Per-token position-wise MLP: expand 4×, ReLU, contract.  (ch 22)

    After attention (tokens "talk to each other"), each token independently
    processes the information it gathered. The 4× expansion comes from the
    original Transformer paper (Vaswani et al. 2017, §3.3).
    """

    def __init__(self, n_embd: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),  # expand:   384 → 1536
            nn.ReLU(),                        # non-linearity; GELU in GPT-2/nanoGPT
            nn.Linear(4 * n_embd, n_embd),   # contract: 1536 → 384
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # (B, T, n_embd) — shape unchanged


class Block(nn.Module):
    """One transformer block: pre-norm attention then pre-norm feedforward.  (ch 23-24)

    Pre-norm (LayerNorm before each sub-layer) is more stable than post-norm
    and is what modern LLMs use. Each sub-layer is wrapped in a residual
    connection so gradients flow directly from output to embedding layer
    without passing through attention or FFN weights (gradient highway).
    """

    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        head_size = n_embd // n_head          # 384 // 6 = 64
        self.sa   = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1  = nn.LayerNorm(n_embd)      # normalise before attention
        self.ln2  = nn.LayerNorm(n_embd)      # normalise before feedforward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x + f(LN(x)) is the pre-norm residual formulation.
        x = x + self.sa(self.ln1(x))    # attention sub-layer  (B, T, n_embd)
        x = x + self.ffwd(self.ln2(x))  # feedforward sub-layer (B, T, n_embd)
        return x


class GPT(nn.Module):
    """Decoder-only character-level language model.  (ch 12, 24, 25)

    Input tokens are embedded into n_embd-dimensional vectors and summed with
    learned positional embeddings (one per position 0..block_size-1).
    The sum passes through n_layer transformer blocks, a final LayerNorm,
    and a linear projection to vocab_size logits.
    """

    def __init__(self):
        super().__init__()
        # Token embedding table: maps token id → n_embd vector.
        # Shape [vocab_size, n_embd] — each row is the embedding for one character.
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embd)

        # Positional embedding table: maps position 0..block_size-1 → n_embd vector.
        # Learned (not sinusoidal) — simpler and works equally well at this scale.
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

        # Stack of transformer blocks.
        self.blocks  = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])

        # Final layer norm applied after all blocks, before the linear head.
        # Stabilises the residual stream before the vocabulary projection.
        self.ln_f    = nn.LayerNorm(n_embd)

        # Language model head: projects n_embd → vocab_size to produce logits.
        # No softmax here — F.cross_entropy expects raw logits.
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        B, T = idx.shape

        # Look up token embeddings for every position in the batch.
        tok_emb = self.token_embedding_table(idx)                              # (B, T, n_embd)

        # Look up positional embeddings for positions 0, 1, …, T-1.
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # (T, n_embd)

        # Add token and positional information. Broadcasting handles the batch dim.
        x = tok_emb + pos_emb   # (B, T, n_embd)

        x = self.blocks(x)      # (B, T, n_embd) — refined by n_layer blocks
        x = self.ln_f(x)        # (B, T, n_embd) — normalise residual stream

        # Project to vocabulary logits.
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            # cross_entropy expects (N, C) and (N,) — flatten the batch×time dims.
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Autoregressively sample max_new_tokens tokens from the model.

        idx: (B, T) tensor of current context token ids.
        Returns (B, T + max_new_tokens).
        """
        for _ in range(max_new_tokens):
            # Crop context to block_size so position embedding table is never exceeded.
            idx_cond  = idx[:, -block_size:]               # (B, ≤ block_size)
            logits, _ = self(idx_cond)
            # Take only the last time-step's logits — that's the prediction for next token.
            logits    = logits[:, -1, :]                   # (B, vocab_size)
            probs     = F.softmax(logits, dim=-1)          # (B, vocab_size)
            # Sample from the distribution — multinomial gives stochastic generation.
            idx_next  = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx       = torch.cat([idx, idx_next], dim=1)  # (B, T+1)
        return idx


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(model: GPT, path: Path) -> None:
    """Save model weights, architecture config, and vocabulary to a .pt file.

    The checkpoint is self-contained: everything needed to reconstruct and
    run the model is stored in a single file.
    """
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {
            "vocab_size": vocab_size,
            "n_embd":     n_embd,
            "n_head":     n_head,
            "n_layer":    n_layer,
            "block_size": block_size,
            "dropout":    dropout,
        },
        "stoi": stoi,
        "itos": itos,
    }, path)
    log.info("checkpoint saved  path=%s", path)


def load_checkpoint(path: Path) -> tuple[GPT, dict, dict]:
    """Reconstruct a GPT model from a checkpoint file.

    Returns (model, stoi, itos) — everything needed for inference.

    Example:
        model, stoi, itos = load_checkpoint(Path("gpt_checkpoint.pt"))
        encode = lambda s: [stoi[c] for c in s]
        decode = lambda l: "".join([itos[i] for i in l])
        ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
        print(decode(model.generate(ctx, max_new_tokens=200)[0].tolist()))
    """
    ckpt = torch.load(path, map_location=device)
    cfg  = ckpt["config"]

    # Patch the module-level hyperparameters so the model classes use the
    # saved values, not whatever is set at the top of this file.
    global vocab_size, n_embd, n_head, n_layer, block_size, dropout
    vocab_size = cfg["vocab_size"]
    n_embd     = cfg["n_embd"]
    n_head     = cfg["n_head"]
    n_layer    = cfg["n_layer"]
    block_size = cfg["block_size"]
    dropout    = cfg["dropout"]

    m = GPT().to(device)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m, ckpt["stoi"], ckpt["itos"]


# ---------------------------------------------------------------------------
# Build model
# ---------------------------------------------------------------------------
model     = GPT().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

n_params = sum(p.numel() for p in model.parameters())
log.info("model ready  params=%d  device=%s", n_params, device)

console.print(Panel(
    f"[bold]Parameters[/bold]  {n_params / 1e6:.2f} M\n"
    f"[bold]Device[/bold]      {device}\n"
    f"[bold]n_layer[/bold]     {n_layer}   "
    f"[bold]n_head[/bold] {n_head}   "
    f"[bold]n_embd[/bold] {n_embd}\n"
    f"[bold]block_size[/bold]  {block_size}   "
    f"[bold]batch_size[/bold] {batch_size}",
    title="[cyan]LLM Internals — GPT",
    border_style="cyan",
))

# ---------------------------------------------------------------------------
# Training loop  (ch 06, 25)
# ---------------------------------------------------------------------------
progress = Progress(
    SpinnerColumn(),
    TextColumn("[progress.description]{task.description}"),
    BarColumn(),
    MofNCompleteColumn(),
    TimeElapsedColumn(),
    TimeRemainingColumn(),
    console=console,
)

loss_table = Table(
    "step", "train loss", "val ppl", "val loss", "gap", "status",
    title="[cyan]Training metrics", show_header=True, header_style="bold cyan",
)

with progress:
    task = progress.add_task("[cyan]Training…", total=max_iters)

    for step in range(max_iters):

        # ── Periodic evaluation ────────────────────────────────────────────
        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss()
            train_l, val_l = losses["train"], losses["val"]

            gap      = val_l - train_l          # >0.2 → overfitting risk
            val_ppl  = math.exp(val_l)          # perplexity: effective choice set
            # Diagnose training health from the two loss numbers alone.
            if train_l > 3.5:
                status, s_colour = "underfitting", "yellow"
            elif gap > 0.3:
                status, s_colour = "overfitting",  "red"
            elif val_l < 1.6:
                status, s_colour = "good",          "green"
            else:
                status, s_colour = "learning",      "cyan"

            gap_colour = "red" if gap > 0.3 else "green"
            loss_table.add_row(
                str(step),
                f"{train_l:.4f}",
                f"{val_ppl:.1f}",
                f"{val_l:.4f}",
                f"[{gap_colour}]{gap:+.4f}[/{gap_colour}]",
                f"[{s_colour}]{status}[/{s_colour}]",
            )
            progress.print(loss_table)
            log.info(
                "step=%d\ttrain=%.4f\tval=%.4f\tppl=%.2f\tgap=%.4f\tstatus=%s",
                step, train_l, val_l, val_ppl, gap, status,
            )

            # Save a checkpoint at every eval point so training can be resumed.
            save_checkpoint(model, checkpoint)

        # ── Forward + backward + update ────────────────────────────────────
        xb, yb   = get_batch("train")
        _, loss  = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)  # set_to_none saves a memset call
        loss.backward()
        optimizer.step()

        progress.advance(task)

# ---------------------------------------------------------------------------
# Generation sample  (ch 12)
# ---------------------------------------------------------------------------
model.eval()
context   = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = decode(model.generate(context, max_new_tokens=500)[0].tolist())

console.print(Panel(generated, title="[green]Generated text", border_style="green"))
console.print(f"\n[bold green]Checkpoint saved →[/bold green] {checkpoint.resolve()}")
log.info("training complete  checkpoint=%s", checkpoint.resolve())
