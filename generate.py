"""
generate.py — Interactive text completion using a saved gpt_checkpoint.pt.

This model is a character-level next-token predictor trained on Tiny Shakespeare.
It cannot answer questions — it completes text in the style of its training data.

Give it a Shakespeare-style prompt and it will continue it:
  Prompt: "HAMLET:\n"      → soliloquy in Hamlet's voice
  Prompt: "JULIET:\n"      → speech in Juliet's voice
  Prompt: "To be or not"   → continues the famous line
  Prompt: ""               → generates from scratch (newline = token 0)

Run:
  python generate.py
  python generate.py --checkpoint gpt_checkpoint.pt --tokens 300 --temperature 0.8
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

console = Console()
device  = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Model definition  (must match gpt.py exactly so state_dict loads correctly)
# ---------------------------------------------------------------------------
# These are overwritten by the values stored in the checkpoint before the
# model is instantiated, so the architecture always matches what was trained.
vocab_size = 65
n_embd     = 384
n_head     = 6
n_layer    = 6
block_size = 256
dropout    = 0.0   # disabled at inference time


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key     = nn.Linear(n_embd, head_size, bias=False)
        self.query   = nn.Linear(n_embd, head_size, bias=False)
        self.value   = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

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
        self.dropout = nn.Dropout(dropout)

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
            nn.Dropout(dropout),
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

    def forward(self, idx, targets=None):
        B, T   = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x       = tok_emb + pos_emb
        x       = self.blocks(x)
        x       = self.ln_f(x)
        logits  = self.lm_head(x)
        loss    = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        """Generate max_new_tokens tokens autoregressively.

        temperature > 1  →  flatter distribution, more random / creative
        temperature < 1  →  sharper distribution, more repetitive / focused
        temperature = 1  →  unchanged softmax (default)
        """
        for _ in range(max_new_tokens):
            idx_cond  = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits    = logits[:, -1, :] / temperature   # scale before softmax
            probs     = F.softmax(logits, dim=-1)
            idx_next  = torch.multinomial(probs, num_samples=1)
            idx       = torch.cat([idx, idx_next], dim=1)
        return idx


# ---------------------------------------------------------------------------
# Checkpoint loader
# ---------------------------------------------------------------------------

def load_checkpoint(path: Path):
    """Restore model, stoi, and itos from a checkpoint saved by gpt.py."""
    global vocab_size, n_embd, n_head, n_layer, block_size, dropout

    ckpt = torch.load(path, map_location=device)
    cfg  = ckpt["config"]

    # Overwrite module-level hyperparams with the saved values so the model
    # architecture exactly matches what was trained.
    vocab_size = cfg["vocab_size"]
    n_embd     = cfg["n_embd"]
    n_head     = cfg["n_head"]
    n_layer    = cfg["n_layer"]
    block_size = cfg["block_size"]
    dropout    = 0.0  # always off at inference

    model = GPT().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt["stoi"], ckpt["itos"]


# ---------------------------------------------------------------------------
# Interactive completion loop
# ---------------------------------------------------------------------------

def complete(model, stoi, itos, prompt: str, max_new_tokens: int, temperature: float) -> str:
    encode = lambda s: [stoi[c] for c in s if c in stoi]
    decode = lambda l: "".join([itos[i] for i in l])

    # Unknown characters are silently dropped — the model only knows its 65 chars.
    token_ids = encode(prompt)

    if not token_ids:
        # Empty prompt: start from token 0 (newline) — the model's "blank slate".
        ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
    else:
        ctx = torch.tensor([token_ids], dtype=torch.long, device=device)  # (1, T)

    output_ids = model.generate(ctx, max_new_tokens, temperature)[0].tolist()
    # Return only the newly generated part (strip the prompt).
    return decode(output_ids[len(token_ids):])


def main():
    parser = argparse.ArgumentParser(description="Interactive generation from a GPT checkpoint")
    parser.add_argument("--checkpoint",  type=Path,  default=Path("sft_checkpoint.pt"),
                        help="Path to checkpoint (sft_checkpoint.pt or gpt_checkpoint.pt)")
    parser.add_argument("--tokens",      type=int,   default=500,
                        help="Number of new tokens to generate per prompt")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature (0.5=focused, 1.0=default, 1.5=creative)")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        console.print(f"[red]Checkpoint not found:[/red] {args.checkpoint}\n"
                      "Train the model first:  python gpt.py")
        return

    console.print(f"Loading [cyan]{args.checkpoint}[/cyan] …", end=" ")
    model, stoi, itos = load_checkpoint(args.checkpoint)
    console.print("[green]done[/green]\n")

    is_sft = "sft" in args.checkpoint.name
    if is_sft:
        hint = (
            "[bold]SFT model loaded — use the instruction template:[/bold]\n\n"
            "  [cyan]QUESTION: Who is Hamlet?\\nANSWER: [/cyan]\n"
            "  [cyan]QUESTION: What is love?\\nANSWER: [/cyan]\n\n"
            "The model will complete the ANSWER portion in Shakespeare's style."
        )
    else:
        hint = (
            "[bold]Base model loaded — free text completion.[/bold]\n\n"
            "Good prompts:  [cyan]HAMLET:\\n[/cyan]  |  "
            "[cyan]To be or not[/cyan]  |  [cyan]JULIET:\\n[/cyan]"
        )
    console.print(Panel(
        hint + "\n\nCommands:  [yellow]quit[/yellow] to stop  |  "
        "[yellow]temp=0.8[/yellow] to change temperature",
        title="[cyan]LLM Internals — Interactive Generation",
        border_style="cyan",
    ))

    temperature = args.temperature
    tokens      = args.tokens

    while True:
        try:
            prompt = Prompt.ask("\n[bold cyan]Prompt[/bold cyan]")
        except (KeyboardInterrupt, EOFError):
            break

        if prompt.lower() in ("quit", "exit", "q"):
            break

        # Allow inline temperature changes: temp=0.8
        if prompt.startswith("temp="):
            try:
                temperature = float(prompt.split("=")[1])
                console.print(f"Temperature set to [yellow]{temperature}[/yellow]")
            except ValueError:
                console.print("[red]Invalid temperature[/red]")
            continue

        # Replace literal \n so the user can type "HAMLET:\n" in the prompt.
        prompt = prompt.replace("\\n", "\n")

        generated = complete(model, stoi, itos, prompt, tokens, temperature)
        console.print(Panel(
            f"[dim]{prompt}[/dim][white]{generated}[/white]",
            title=f"[green]Generated  (temp={temperature}  tokens={tokens})",
            border_style="green",
        ))

    console.print("\n[dim]Goodbye.[/dim]")


if __name__ == "__main__":
    main()
