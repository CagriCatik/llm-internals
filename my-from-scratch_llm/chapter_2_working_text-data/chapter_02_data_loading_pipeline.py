"""Data loading utilities for GPT-style language model training.

This script is a cleaned-up, importable version of the data-loading notebook
from Chapter 2 of *Build a Large Language Model From Scratch*.

It provides:
- GPTDatasetV1: sliding-window next-token prediction dataset
- create_dataloader_v1: DataLoader factory using the GPT-2 tokenizer
- create_input_embeddings: token + positional embedding demo
- a small CLI demo for validating shapes

Expected input file by default: the-verdict.txt
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Iterable

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset


GPT2_VOCAB_SIZE = 50_257
DEFAULT_EMBEDDING_DIM = 256
DEFAULT_CONTEXT_LENGTH = 1_024
DEFAULT_SPECIAL_TOKENS = {"<|endoftext|>"}


@dataclass(frozen=True)
class DataLoaderConfig:
    """Configuration for GPT-style sliding-window batching."""

    batch_size: int = 8
    max_length: int = 4
    stride: int = 4
    shuffle: bool = True
    drop_last: bool = True
    num_workers: int = 0


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for token and positional embeddings."""

    vocab_size: int = GPT2_VOCAB_SIZE
    embedding_dim: int = DEFAULT_EMBEDDING_DIM
    context_length: int = DEFAULT_CONTEXT_LENGTH


class GPTDatasetV1(Dataset):
    """Dataset that turns text into overlapping input-target token chunks.

    Each item is a tuple `(input_ids, target_ids)`. The target sequence is the
    input sequence shifted by one token, which is the standard next-token
    prediction setup for autoregressive language models.
    """

    def __init__(
        self,
        txt: str,
        tokenizer,
        max_length: int,
        stride: int,
        allowed_special: set[str] | None = None,
    ) -> None:
        validate_dataset_arguments(txt, max_length, stride)

        self.input_ids: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []

        special_tokens = allowed_special or DEFAULT_SPECIAL_TOKENS
        token_ids = tokenizer.encode(txt, allowed_special=special_tokens)

        if len(token_ids) <= max_length:
            raise ValueError(
                "Text is too short for the requested max_length. "
                f"Need more than {max_length} tokens, got {len(token_ids)}."
            )

        self._build_chunks(token_ids, max_length=max_length, stride=stride)

    def _build_chunks(self, token_ids: list[int], max_length: int, stride: int) -> None:
        for start_idx in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[start_idx : start_idx + max_length]
            target_chunk = token_ids[start_idx + 1 : start_idx + max_length + 1]

            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.input_ids[idx], self.target_ids[idx]


def validate_dataset_arguments(txt: str, max_length: int, stride: int) -> None:
    """Validate arguments before tokenization and chunking."""

    if not isinstance(txt, str) or not txt.strip():
        raise ValueError("txt must be a non-empty string.")
    if max_length <= 0:
        raise ValueError("max_length must be greater than zero.")
    if stride <= 0:
        raise ValueError("stride must be greater than zero.")


def get_gpt2_tokenizer():
    """Return the GPT-2 tokenizer from tiktoken."""

    return tiktoken.get_encoding("gpt2")


def create_dataset_v1(txt: str, max_length: int, stride: int) -> GPTDatasetV1:
    """Create a GPTDatasetV1 using the GPT-2 tokenizer."""

    tokenizer = get_gpt2_tokenizer()
    return GPTDatasetV1(txt, tokenizer, max_length=max_length, stride=stride)


def create_dataloader_v1(
    txt: str,
    batch_size: int = 8,
    max_length: int = 4,
    stride: int = 4,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create a PyTorch DataLoader for GPT-style next-token training."""

    dataset = create_dataset_v1(txt, max_length=max_length, stride=stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )


def create_dataloader_from_config(txt: str, config: DataLoaderConfig) -> DataLoader:
    """Create a dataloader from a typed config object."""

    return create_dataloader_v1(
        txt,
        batch_size=config.batch_size,
        max_length=config.max_length,
        stride=config.stride,
        shuffle=config.shuffle,
        drop_last=config.drop_last,
        num_workers=config.num_workers,
    )


def create_embedding_layers(config: EmbeddingConfig) -> tuple[torch.nn.Embedding, torch.nn.Embedding]:
    """Create token and positional embedding layers."""

    token_embedding_layer = torch.nn.Embedding(config.vocab_size, config.embedding_dim)
    positional_embedding_layer = torch.nn.Embedding(config.context_length, config.embedding_dim)
    return token_embedding_layer, positional_embedding_layer


def create_input_embeddings(
    token_ids: torch.Tensor,
    token_embedding_layer: torch.nn.Embedding,
    positional_embedding_layer: torch.nn.Embedding,
) -> torch.Tensor:
    """Combine token embeddings and positional embeddings for one batch."""

    if token_ids.ndim != 2:
        raise ValueError(
            "token_ids must have shape [batch_size, sequence_length], "
            f"got {tuple(token_ids.shape)}."
        )

    sequence_length = token_ids.shape[1]
    position_ids = torch.arange(sequence_length, device=token_ids.device)

    token_embeddings = token_embedding_layer(token_ids)
    positional_embeddings = positional_embedding_layer(position_ids)

    return token_embeddings + positional_embeddings


def read_text_file(path: str | Path) -> str:
    """Read a UTF-8 text file."""

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Text file not found: {file_path}")
    return file_path.read_text(encoding="utf-8")


def print_package_versions(package_names: Iterable[str] = ("torch", "tiktoken")) -> None:
    """Print installed package versions without failing on missing packages."""

    for package_name in package_names:
        try:
            print(f"{package_name} version: {version(package_name)}")
        except PackageNotFoundError:
            print(f"{package_name} version: not installed")


def run_embedding_demo(
    raw_text: str,
    dataloader_config: DataLoaderConfig,
    embedding_config: EmbeddingConfig,
) -> torch.Tensor:
    """Run one dataloader batch through token + positional embeddings."""

    dataloader = create_dataloader_from_config(raw_text, dataloader_config)
    token_embedding_layer, positional_embedding_layer = create_embedding_layers(embedding_config)

    inputs, _targets = next(iter(dataloader))
    return create_input_embeddings(inputs, token_embedding_layer, positional_embedding_layer)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create GPT-style data batches and demonstrate input embeddings."
    )
    parser.add_argument(
        "--text-file",
        type=Path,
        default=Path("the-verdict.txt"),
        help="Path to the UTF-8 training text file.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=4)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBEDDING_DIM)
    parser.add_argument("--context-length", type=int, default=DEFAULT_CONTEXT_LENGTH)
    parser.add_argument(
        "--no-shuffle",
        action="store_true",
        help="Disable shuffling for deterministic demonstration output.",
    )
    parser.add_argument(
        "--keep-last",
        action="store_true",
        help="Keep the final incomplete batch instead of dropping it.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of DataLoader worker processes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print_package_versions()

    raw_text = read_text_file(args.text_file)

    dataloader_config = DataLoaderConfig(
        batch_size=args.batch_size,
        max_length=args.max_length,
        stride=args.stride,
        shuffle=not args.no_shuffle,
        drop_last=not args.keep_last,
        num_workers=args.num_workers,
    )
    embedding_config = EmbeddingConfig(
        embedding_dim=args.embedding_dim,
        context_length=args.context_length,
    )

    input_embeddings = run_embedding_demo(raw_text, dataloader_config, embedding_config)
    print("Input embeddings shape:", tuple(input_embeddings.shape))


if __name__ == "__main__":
    main()
