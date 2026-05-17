"""
sft.py — Supervised fine-tuning (SFT) on top of a pretrained GPT checkpoint.

What SFT does:
  The pretrained model (gpt_checkpoint.pt) already knows Shakespeare-style
  language. SFT teaches it to respond to a specific instruction template
  (QUESTION / ANSWER) by showing it labeled examples and only computing the
  loss on the *answer* tokens — not the question tokens.

  This is mechanically identical to what OpenAI did for InstructGPT, just
  at 1/1000th the scale and domain-constrained to Shakespeare.

Loss masking (answer-only loss):
  Full sequence:     QUESTION: Who is Hamlet? ANSWER: Hamlet is...
  Loss mask:         0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1
                     ←── no gradient ──────────→ ←── learn this ──→

  The model reads the question as context but is only penalised for
  wrong answer tokens. This prevents the model from "wasting" capacity
  trying to predict question text.

Run after training:
  python sft.py

Output:
  sft_checkpoint.pt   — fine-tuned weights + vocab + config
  sft.log             — per-step loss log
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

from nanogpt.dataset import EXAMPLES, format_example, question_prefix_len, ANSWER_PREFIX

# ---------------------------------------------------------------------------
# Console + logger
# ---------------------------------------------------------------------------
console = Console()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s\t%(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.FileHandler("sft.log", mode="w")],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# SFT hyperparameters
# ---------------------------------------------------------------------------
# Lower learning rate than pretraining to avoid catastrophic forgetting.
# Fewer steps because the SFT dataset is tiny (~20 examples).
sft_lr        = 1e-4    # 3× smaller than pretrain lr (3e-4)
sft_iters     = 300     # enough to learn the template without overfitting
eval_interval = 50
eval_iters    = 20      # fewer — dataset is small
batch_size    = 4       # small — SFT dataset doesn't support large batches
dropout_sft   = 0.1     # slightly less dropout than pretrain (0.2)

pretrain_ckpt = Path("gpt_checkpoint.pt")
sft_ckpt      = Path("sft_checkpoint.pt")
device        = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(42)

# ---------------------------------------------------------------------------
# Load pretrained vocabulary and config from checkpoint
# ---------------------------------------------------------------------------
if not pretrain_ckpt.exists():
    console.print(f"[red]Pretrained checkpoint not found:[/red] {pretrain_ckpt}\n"
                  "Train the base model first:  python gpt.py")
    raise SystemExit(1)

raw = torch.load(pretrain_ckpt, map_location=device)
cfg = raw["config"]

vocab_size = cfg["vocab_size"]
n_embd     = cfg["n_embd"]
n_head     = cfg["n_head"]
n_layer    = cfg["n_layer"]
block_size = cfg["block_size"]
stoi       = raw["stoi"]
itos       = raw["itos"]

encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: "".join([itos[i] for i in l])

# ---------------------------------------------------------------------------
# Validate dataset characters against vocabulary
# ---------------------------------------------------------------------------
unknown = set()
for ex in EXAMPLES:
    for ch in ex["question"] + ex["answer"]:
        if ch not in stoi:
            unknown.add(repr(ch))
if unknown:
    console.print(f"[red]Dataset contains characters not in vocabulary:[/red] {unknown}")
    raise SystemExit(1)

# ---------------------------------------------------------------------------
# Build token sequences and loss masks
# ---------------------------------------------------------------------------
# Each example becomes:
#   tokens:  [q_tok_0, ..., q_tok_n, a_tok_0, ..., a_tok_m]
#   mask:    [0,        ..., 0,       1,        ..., 1      ]
#
# During training we compute loss only where mask == 1.

sequences: list[torch.Tensor] = []   # token id sequences
masks:     list[torch.Tensor] = []   # 1 = compute loss, 0 = ignore

for ex in EXAMPLES:
    text      = format_example(ex["question"], ex["answer"])
    token_ids = encode(text)

    # Everything up to and including "ANSWER: " is question context.
    q_len = question_prefix_len(ex["question"])   # chars before answer text
    q_tok = len(encode(text[:q_len]))              # tokens before answer text

    mask = torch.zeros(len(token_ids), dtype=torch.float)
    mask[q_tok:] = 1.0  # answer tokens get loss weight 1

    sequences.append(torch.tensor(token_ids, dtype=torch.long))
    masks.append(mask)

# Verify at least one answer token exists per example.
for i, m in enumerate(masks):
    assert m.sum() > 0, f"Example {i} has no answer tokens — check template chars"

console.print(
    f"Dataset: [cyan]{len(EXAMPLES)}[/cyan] examples  |  "
    f"avg answer tokens: [cyan]{sum(m.sum().item() for m in masks)/len(masks):.0f}[/cyan]"
)

# ---------------------------------------------------------------------------
# Model (identical architecture to gpt.py — must match for state_dict to load)
# ---------------------------------------------------------------------------

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key     = nn.Linear(n_embd, head_size, bias=False)
        self.query   = nn.Linear(n_embd, head_size, bias=False)
        self.value   = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout_sft)

    def forward(self, x):
        B, T, C = x.shape
        k   = self.key(x)
        q   = self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        return wei @ self.value(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads   = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj    = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout_sft)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout_sft),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks  = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f    = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None, loss_mask=None):
        B, T   = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x       = (tok_emb + pos_emb)
        x       = self.blocks(x)
        x       = self.ln_f(x)
        logits  = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits_2d  = logits.view(B * T, C)
            targets_1d = targets.view(B * T)

            if loss_mask is not None:
                # Per-token cross-entropy, then zero out question tokens.
                per_token = F.cross_entropy(logits_2d, targets_1d, reduction="none")  # (B*T,)
                mask_1d   = loss_mask.view(B * T)
                # Mean only over answer tokens (mask == 1).
                loss = (per_token * mask_1d).sum() / mask_1d.sum().clamp(min=1)
            else:
                loss = F.cross_entropy(logits_2d, targets_1d)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            idx_cond  = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits    = logits[:, -1, :] / temperature
            probs     = F.softmax(logits, dim=-1)
            idx_next  = torch.multinomial(probs, num_samples=1)
            idx       = torch.cat([idx, idx_next], dim=1)
        return idx


# ---------------------------------------------------------------------------
# Load pretrained weights
# ---------------------------------------------------------------------------
model = GPT().to(device)
model.load_state_dict(raw["model_state_dict"])
console.print(f"Loaded pretrained weights from [cyan]{pretrain_ckpt}[/cyan]")
log.info("loaded pretrain checkpoint  path=%s", pretrain_ckpt)

# ---------------------------------------------------------------------------
# SFT data sampler
# ---------------------------------------------------------------------------
# Sample a mini-batch by randomly picking examples and extracting windows.
# Because examples are short, we often use the full sequence as one sample.

def get_sft_batch():
    """Return (x, y, mask) tensors of shape (batch_size, T)."""
    xs, ys, ms = [], [], []
    indices = torch.randint(len(sequences), (batch_size,))

    for idx in indices:
        seq  = sequences[idx]   # (L,)
        mask = masks[idx]       # (L,)
        L    = len(seq)

        if L > block_size:
            # Sequence longer than context window — sample a window.
            # Try to always include at least some answer tokens.
            start = torch.randint(0, L - block_size, (1,)).item()
            seq   = seq[start : start + block_size]
            mask  = mask[start : start + block_size]
            L     = block_size

        # Pad to block_size with zeros if shorter.
        pad  = block_size - L
        x    = torch.cat([seq[:-1],  torch.zeros(pad + 1, dtype=torch.long)])
        y    = torch.cat([seq[1:],   torch.zeros(pad + 1, dtype=torch.long)])
        m    = torch.cat([mask[1:],  torch.zeros(pad + 1)])

        xs.append(x[:block_size])
        ys.append(y[:block_size])
        ms.append(m[:block_size])

    return (
        torch.stack(xs).to(device),
        torch.stack(ys).to(device),
        torch.stack(ms).to(device),
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def estimate_sft_loss() -> float:
    model.eval()
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
        xb, yb, mb = get_sft_batch()
        _, loss    = model(xb, yb, loss_mask=mb)
        losses[k]  = loss.item()
    model.train()
    return losses.mean().item()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
optimizer = torch.optim.AdamW(model.parameters(), lr=sft_lr)

console.print(Panel(
    f"[bold]Pretrain LR[/bold]  3e-4  →  [bold]SFT LR[/bold]  {sft_lr}\n"
    f"[bold]Steps[/bold]        {sft_iters}  (pretrain was 5000)\n"
    f"[bold]Loss masking[/bold] answer tokens only\n"
    f"[bold]Device[/bold]       {device}",
    title="[cyan]SFT — Supervised Fine-Tuning",
    border_style="cyan",
))

loss_table = Table(
    "step", "sft loss", "ppl", "status",
    title="[cyan]SFT metrics", show_header=True, header_style="bold cyan",
)

progress = Progress(
    SpinnerColumn(),
    TextColumn("[progress.description]{task.description}"),
    BarColumn(),
    MofNCompleteColumn(),
    TimeElapsedColumn(),
    TimeRemainingColumn(),
    console=console,
)

with progress:
    task = progress.add_task("[cyan]Fine-tuning…", total=sft_iters)

    for step in range(sft_iters):

        if step % eval_interval == 0 or step == sft_iters - 1:
            loss_val = estimate_sft_loss()
            ppl      = math.exp(loss_val)

            if loss_val > 2.5:
                status, colour = "warming up", "yellow"
            elif loss_val > 1.5:
                status, colour = "learning",   "cyan"
            else:
                status, colour = "good",        "green"

            loss_table.add_row(
                str(step), f"{loss_val:.4f}", f"{ppl:.1f}",
                f"[{colour}]{status}[/{colour}]",
            )
            progress.print(loss_table)
            log.info("step=%d\tloss=%.4f\tppl=%.2f\tstatus=%s", step, loss_val, ppl, status)

        xb, yb, mb = get_sft_batch()
        _, loss    = model(xb, yb, loss_mask=mb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        progress.advance(task)

# ---------------------------------------------------------------------------
# Save SFT checkpoint
# ---------------------------------------------------------------------------
torch.save({
    "model_state_dict": model.state_dict(),
    "config": cfg,
    "stoi":   stoi,
    "itos":   itos,
}, sft_ckpt)
console.print(f"\n[bold green]SFT checkpoint saved →[/bold green] {sft_ckpt.resolve()}")
log.info("sft complete  checkpoint=%s", sft_ckpt.resolve())

# ---------------------------------------------------------------------------
# Quick sanity-check: generate answers to the first 3 training questions
# ---------------------------------------------------------------------------
console.print("\n[bold cyan]Sample completions from SFT model:[/bold cyan]\n")
model.eval()

for ex in EXAMPLES[:3]:
    prompt     = f"QUESTION: {ex['question']}\nANSWER: "
    prompt_ids = encode(prompt)
    ctx        = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out        = model.generate(ctx, max_new_tokens=120, temperature=0.8)
    answer     = decode(out[0][len(prompt_ids):].tolist())
    console.print(Panel(
        f"[dim]{prompt}[/dim][white]{answer}[/white]",
        title=f"[green]{ex['question']}",
        border_style="green",
    ))
