"""
Dataset loading and chunking for training.
"""

from typing import TYPE_CHECKING

import torch
from torch.utils.data import Dataset

if TYPE_CHECKING:
    from .tokenizer import SemanticTokenizer


class TextDataset(Dataset):
    """Dataset for text corpus with fixed-length sequence chunking."""

    def __init__(self, corpus_path: str, tokenizer: "SemanticTokenizer", seq_len: int = 128):
        """
        Initialize dataset.

        Args:
            corpus_path: Path to text corpus
            tokenizer: Tokenizer to use
            seq_len: Sequence length for chunking
        """
        self.seq_len = seq_len
        self.tokenizer = tokenizer

        # Load and tokenize corpus
        with open(corpus_path, "r", encoding="utf-8") as f:
            text = f.read()

        self.token_ids = tokenizer.encode(text)

        # Calculate number of sequences
        self.num_sequences = len(self.token_ids) // seq_len

    def __len__(self) -> int:
        """Return number of sequences."""
        return max(1, self.num_sequences)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        Get a sequence.

        Args:
            idx: Sequence index

        Returns:
            Dictionary with input_ids and target_ids
        """
        # Get chunk
        start = idx * self.seq_len
        end = start + self.seq_len + 1  # +1 for target

        # Handle edge case
        if end > len(self.token_ids):
            # Pad or truncate
            chunk = self.token_ids[start : len(self.token_ids)]
            chunk = chunk + [0] * (self.seq_len + 1 - len(chunk))
        else:
            chunk = self.token_ids[start:end]

        # Split into input and target
        input_ids = chunk[:-1]
        target_ids = chunk[1:]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "target_ids": torch.tensor(target_ids, dtype=torch.long),
        }
