"""Chapter 2 script: working with text data for LLMs.

This is a cleaned, runnable Python script version of a notebook export from
"Build a Large Language Model From Scratch" supplementary Chapter 2 code.

It demonstrates:
- regex-based tokenization
- vocabulary creation
- simple tokenizer classes
- special tokens for unknown/end-of-text handling
- GPT-2 Byte Pair Encoding via tiktoken
- sliding-window input/target sampling
- PyTorch Dataset/DataLoader construction
- token and positional embeddings

Run:
    python ch02_working_with_text_data.py

Optional:
    python ch02_working_with_text_data.py --text-file the-verdict.txt
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable

import requests


DEFAULT_TEXT_URL = (
    "https://raw.githubusercontent.com/rasbt/"
    "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
    "the-verdict.txt"
)
DEFAULT_TEXT_FILE = "the-verdict.txt"
TOKEN_SPLIT_PATTERN = r"([,.:;?_!\"()']|--|\s)"
GPT2_END_OF_TEXT = "<|endoftext|>"
UNK_TOKEN = "<|unk|>"


@dataclass(frozen=True)
class DataloaderConfig:
    batch_size: int = 4
    max_length: int = 256
    stride: int = 128
    shuffle: bool = True
    drop_last: bool = True
    num_workers: int = 0


class SimpleTokenizerV1:
    """Simple word/punctuation tokenizer backed by a fixed vocabulary."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.str_to_int = vocab
        self.int_to_str = {idx: token for token, idx in vocab.items()}

    def encode(self, text: str) -> list[int]:
        tokens = split_text(text)
        return [self.str_to_int[token] for token in tokens]

    def decode(self, ids: Iterable[int]) -> str:
        text = " ".join(self.int_to_str[idx] for idx in ids)
        return remove_spaces_before_punctuation(text)


class SimpleTokenizerV2:
    """Simple tokenizer with unknown-token fallback."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.str_to_int = vocab
        self.int_to_str = {idx: token for token, idx in vocab.items()}

    def encode(self, text: str) -> list[int]:
        tokens = [token if token in self.str_to_int else UNK_TOKEN for token in split_text(text)]
        return [self.str_to_int[token] for token in tokens]

    def decode(self, ids: Iterable[int]) -> str:
        text = " ".join(self.int_to_str[idx] for idx in ids)
        return remove_spaces_before_punctuation(text)


class GPTDatasetV1:
    """Dataset that creates next-token-prediction samples using a sliding window."""

    def __init__(self, text: str, tokenizer, max_length: int, stride: int) -> None:
        token_ids = tokenizer.encode(text, allowed_special={GPT2_END_OF_TEXT})
        if len(token_ids) <= max_length:
            raise ValueError(
                "Number of tokenized inputs must be greater than max_length. "
                f"Got {len(token_ids)} tokens and max_length={max_length}."
            )

        torch = require_torch()
        self.input_ids: list[Any] = []
        self.target_ids: list[Any] = []

        for start_idx in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[start_idx : start_idx + max_length]
            target_chunk = token_ids[start_idx + 1 : start_idx + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> tuple[Any, Any]:
        return self.input_ids[idx], self.target_ids[idx]


def split_text(text: str) -> list[str]:
    """Split text into words and punctuation tokens."""
    return [item.strip() for item in re.split(TOKEN_SPLIT_PATTERN, text) if item.strip()]


def remove_spaces_before_punctuation(text: str) -> str:
    """Clean spacing introduced while joining decoded tokens."""
    return re.sub(r"\s+([,.:;?!\"()'])", r"\1", text)


def build_vocab(tokens: Iterable[str], extra_tokens: Iterable[str] = ()) -> dict[str, int]:
    """Create a stable token-to-id vocabulary."""
    unique_tokens = sorted(set(tokens))
    unique_tokens.extend(extra_tokens)
    return {token: idx for idx, token in enumerate(unique_tokens)}


def download_file_if_missing(file_path: Path, url: str = DEFAULT_TEXT_URL) -> None:
    """Download the sample text only when it does not already exist."""
    if file_path.exists():
        return

    response = requests.get(url, timeout=30)
    response.raise_for_status()
    file_path.write_bytes(response.content)


def read_text(file_path: Path) -> str:
    """Read UTF-8 text from disk."""
    return file_path.read_text(encoding="utf-8")


def require_tiktoken():
    """Import tiktoken only when BPE functionality is needed."""
    try:
        import tiktoken
    except ModuleNotFoundError as exc:
        raise RuntimeError("Missing dependency: install tiktoken with `pip install tiktoken`.") from exc
    return tiktoken


def require_torch():
    """Import torch only when tensor or dataloader functionality is needed."""
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError("Missing dependency: install PyTorch from https://pytorch.org/get-started/locally/.") from exc
    return torch


def print_package_versions() -> None:
    """Print package versions used by this script."""
    for package_name in ("torch", "tiktoken"):
        try:
            print(f"{package_name} version: {version(package_name)}")
        except PackageNotFoundError:
            print(f"{package_name} version: not installed")


def create_dataloader_v1(text: str, config: DataloaderConfig | None = None) -> Any:
    """Create a GPT-style dataloader for next-token prediction."""
    require_torch()
    from torch.utils.data import DataLoader

    config = config or DataloaderConfig()
    tokenizer = require_tiktoken().get_encoding("gpt2")
    dataset = GPTDatasetV1(
        text=text,
        tokenizer=tokenizer,
        max_length=config.max_length,
        stride=config.stride,
    )
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=config.shuffle,
        drop_last=config.drop_last,
        num_workers=config.num_workers,
    )


def demo_regex_tokenization(raw_text: str) -> list[str]:
    """Show the progression from simple splitting to reusable tokenization."""
    print("\n## 2.2 Tokenizing text")
    print("Total number of characters:", len(raw_text))
    print("Text preview:", raw_text[:99])

    sample_text = "Hello, world. Is this-- a test?"
    sample_tokens = split_text(sample_text)
    print("Sample tokens:", sample_tokens)

    preprocessed = split_text(raw_text)
    print("First 30 tokens:", preprocessed[:30])
    print("Total number of tokens:", len(preprocessed))
    return preprocessed


def demo_simple_tokenizer(preprocessed: list[str]) -> None:
    """Create a vocabulary and demonstrate the first simple tokenizer."""
    print("\n## 2.3 Converting tokens into token IDs")
    vocab = build_vocab(preprocessed)
    print("Vocabulary size:", len(vocab))
    print("First 10 vocabulary entries:", list(vocab.items())[:10])

    tokenizer = SimpleTokenizerV1(vocab)
    sample_text = '"It\'s the last he painted, you know," Mrs. Gisburn said with pardonable pride.'
    ids = tokenizer.encode(sample_text)
    print("Encoded sample:", ids)
    print("Decoded sample:", tokenizer.decode(ids))


def demo_special_tokens(preprocessed: list[str]) -> None:
    """Demonstrate unknown-token handling and end-of-text separators."""
    print("\n## 2.4 Adding special context tokens")
    vocab = build_vocab(preprocessed, extra_tokens=[GPT2_END_OF_TEXT, UNK_TOKEN])
    print("Vocabulary size with special tokens:", len(vocab))
    print("Last 5 vocabulary entries:", list(vocab.items())[-5:])

    tokenizer = SimpleTokenizerV2(vocab)
    text1 = "Hello, do you like tea?"
    text2 = "In the sunlit terraces of the palace."
    combined_text = f" {GPT2_END_OF_TEXT} ".join((text1, text2))

    ids = tokenizer.encode(combined_text)
    print("Combined text:", combined_text)
    print("Encoded combined text:", ids)
    print("Decoded combined text:", tokenizer.decode(ids))


def demo_bpe_tokenizer() -> None:
    """Demonstrate GPT-2 Byte Pair Encoding through tiktoken."""
    print("\n## 2.5 Byte Pair Encoding")
    tokenizer = require_tiktoken().get_encoding("gpt2")
    text = (
        "Hello, do you like tea? <|endoftext|> In the sunlit terraces "
        "of someunknownPlace."
    )
    ids = tokenizer.encode(text, allowed_special={GPT2_END_OF_TEXT})
    print("BPE token IDs:", ids)
    print("BPE decoded text:", tokenizer.decode(ids))


def demo_sliding_window(raw_text: str) -> None:
    """Show input/target construction for next-token prediction."""
    print("\n## 2.6 Data sampling with a sliding window")
    tokenizer = require_tiktoken().get_encoding("gpt2")
    encoded_text = tokenizer.encode(raw_text)
    print("Total BPE tokens:", len(encoded_text))

    encoded_sample = encoded_text[50:]
    context_size = 4
    inputs = encoded_sample[:context_size]
    targets = encoded_sample[1 : context_size + 1]
    print("x:", inputs)
    print("y:", targets)

    for end_idx in range(1, context_size + 1):
        context = encoded_sample[:end_idx]
        desired = encoded_sample[end_idx]
        print(tokenizer.decode(context), "---->", tokenizer.decode([desired]))


def demo_dataloader(raw_text: str) -> None:
    """Create small dataloader batches for inspection."""
    print("\n## 2.6 Dataset and DataLoader")
    single_item_loader = create_dataloader_v1(
        raw_text,
        DataloaderConfig(batch_size=1, max_length=4, stride=1, shuffle=False),
    )
    single_item_iter = iter(single_item_loader)
    print("First single-item batch:", next(single_item_iter))
    print("Second single-item batch:", next(single_item_iter))

    batch_loader = create_dataloader_v1(
        raw_text,
        DataloaderConfig(batch_size=8, max_length=4, stride=4, shuffle=False),
    )
    inputs, targets = next(iter(batch_loader))
    print("Inputs:\n", inputs)
    print("\nTargets:\n", targets)


def demo_token_embeddings() -> None:
    """Demonstrate a small token embedding lookup table."""
    print("\n## 2.7 Creating token embeddings")
    torch = require_torch()
    input_ids = torch.tensor([2, 3, 5, 1], dtype=torch.long)
    vocab_size = 6
    output_dim = 3

    torch.manual_seed(123)
    embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
    print("Embedding matrix:\n", embedding_layer.weight)
    print("Embedding for token ID 3:\n", embedding_layer(torch.tensor([3])))
    print("Embeddings for all input IDs:\n", embedding_layer(input_ids))


def demo_positional_embeddings(raw_text: str) -> None:
    """Combine token embeddings with absolute positional embeddings."""
    print("\n## 2.8 Encoding word positions")
    vocab_size = 50_257
    output_dim = 256
    max_length = 4

    torch = require_torch()
    token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
    dataloader = create_dataloader_v1(
        raw_text,
        DataloaderConfig(batch_size=8, max_length=max_length, stride=max_length, shuffle=False),
    )
    inputs, _targets = next(iter(dataloader))

    token_embeddings = token_embedding_layer(inputs)
    pos_embedding_layer = torch.nn.Embedding(max_length, output_dim)
    pos_embeddings = pos_embedding_layer(torch.arange(max_length))
    input_embeddings = token_embeddings + pos_embeddings

    print("Token IDs:\n", inputs)
    print("Input IDs shape:", inputs.shape)
    print("Token embeddings shape:", token_embeddings.shape)
    print("Position embeddings shape:", pos_embeddings.shape)
    print("Combined input embeddings shape:", input_embeddings.shape)


def run_all_demos(text_file: Path, download: bool) -> None:
    """Run the complete script flow."""
    if download:
        download_file_if_missing(text_file)

    raw_text = read_text(text_file)
    print_package_versions()
    preprocessed = demo_regex_tokenization(raw_text)
    demo_simple_tokenizer(preprocessed)
    demo_special_tokens(preprocessed)
    demo_bpe_tokenizer()
    demo_sliding_window(raw_text)
    demo_dataloader(raw_text)
    demo_token_embeddings()
    demo_positional_embeddings(raw_text)


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Chapter 2 text-data preparation demo script.")
    parser.add_argument(
        "--text-file",
        type=Path,
        default=Path(DEFAULT_TEXT_FILE),
        help="Path to the sample text file. Default: the-verdict.txt",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not download the sample text if the file is missing.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    run_all_demos(text_file=args.text_file, download=not args.no_download)


if __name__ == "__main__":
    main()
