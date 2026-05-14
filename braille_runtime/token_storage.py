"""
Memory-mapped token stream storage (.npy/.bin).

Stores token IDs efficiently using numpy memory-mapped arrays for large corpora.
Supports byte, braille_cell, and symbol tokenization modes.
"""

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .tokenizer import SemanticTokenizer
    from .corpus import CorpusManifest


@dataclass
class TokenStreamMetadata:
    """Metadata for a token stream."""
    corpus_id: str
    corpus_version: str
    tokenizer_mode: str
    total_tokens: int
    vocab_size: int
    dtype: str
    shape: tuple[int, ...]
    created_at: str


class TokenStream:
    """Memory-mapped token stream for efficient access."""

    def __init__(self, data_path: str, metadata_path: str):
        """
        Initialize token stream.

        Args:
            data_path: Path to .npy data file
            metadata_path: Path to metadata JSON file
        """
        self.data_path = Path(data_path)
        self.metadata_path = Path(metadata_path)
        self._metadata = self._load_metadata()
        self._mmap = None

    def _load_metadata(self) -> TokenStreamMetadata:
        """Load metadata from JSON file."""
        with open(self.metadata_path, "r") as f:
            metadata_dict = json.load(f)
        return TokenStreamMetadata(**metadata_dict)

    def load(self) -> np.ndarray:
        """
        Load token array with memory mapping.

        Returns:
            Memory-mapped numpy array of token IDs
        """
        if self._mmap is None:
            self._mmap = np.load(self.data_path, mmap_mode="r")
        return self._mmap

    @property
    def metadata(self) -> TokenStreamMetadata:
        """Get token stream metadata."""
        return self._metadata

    def close(self) -> None:
        """Close memory-mapped file."""
        if self._mmap is not None:
            del self._mmap
            self._mmap = None


def prepare_token_stream(
    manifest: "CorpusManifest",
    tokenizer: "SemanticTokenizer",
    output_dir: str,
    split: str = "train",
    split_ratio: float = 0.9,
    add_eos_at_boundaries: bool = False,
) -> TokenStream:
    """
    Prepare and save token stream from corpus manifest.

    Args:
        manifest: Corpus manifest
        tokenizer: Tokenizer to use
        output_dir: Directory to save token stream
        split: Data split ("train" or "val")
        split_ratio: Ratio for train/val split
        add_eos_at_boundaries: If True, add EOS token at document boundaries

    Returns:
        TokenStream instance
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load and normalize text from all files
    from .corpus import normalize_text

    all_text = []
    for file_info in manifest.files:
        with open(file_info.path, "r", encoding="utf-8") as f:
            text = f.read()
        normalized = normalize_text(text, manifest.normalization_config)
        all_text.append(normalized)

    combined_text = "\n".join(all_text)

    # Tokenize with EOS at document boundaries if requested
    if add_eos_at_boundaries and tokenizer.use_special_tokens:
        # Split by document boundaries (double newlines)
        documents = combined_text.split("\n\n")
        all_token_ids = []
        for doc in documents:
            if doc.strip():  # Skip empty documents
                doc_ids = tokenizer.encode(doc, add_eos=True)
                all_token_ids.extend(doc_ids)
        token_ids = all_token_ids
    else:
        token_ids = tokenizer.encode(combined_text)
    
    token_array = np.array(token_ids, dtype=np.uint32)

    # Train/val split
    split_idx = int(len(token_array) * split_ratio)
    if split == "train":
        token_array = token_array[:split_idx]
    elif split == "val":
        token_array = token_array[split_idx:]
    else:
        raise ValueError(f"Unknown split: {split}")

    # Generate filename with special suffix
    special_suffix = "_special" if tokenizer.use_special_tokens else ""
    stream_id = f"{manifest.corpus_id}_{manifest.version}_{tokenizer.mode}{special_suffix}_{split}"

    # Save as memory-mapped .npy
    data_path = output_dir / f"{stream_id}.npy"
    metadata_path = output_dir / f"{stream_id}.json"

    np.save(data_path, token_array)

    # Save metadata
    metadata = TokenStreamMetadata(
        corpus_id=manifest.corpus_id,
        corpus_version=manifest.version,
        tokenizer_mode=tokenizer.mode,
        total_tokens=len(token_array),
        vocab_size=tokenizer.vocab_size,
        dtype=str(token_array.dtype),
        shape=token_array.shape,
        created_at="",
    )

    with open(metadata_path, "w") as f:
        json.dump(asdict(metadata), f, indent=2)

    return TokenStream(str(data_path), str(metadata_path))


class MemmapDataset:
    """Dataset using memory-mapped token streams."""

    def __init__(
        self,
        token_stream: TokenStream,
        seq_len: int,
        stride: int | None = None,
    ):
        """
        Initialize memory-mapped dataset.

        Args:
            token_stream: TokenStream instance
            seq_len: Sequence length
            stride: Stride between sequences (defaults to seq_len)
        """
        self.token_stream = token_stream
        self.seq_len = seq_len
        self.stride = stride if stride is not None else seq_len

        self.tokens = token_stream.load()
        self.num_sequences = max(0, (len(self.tokens) - seq_len) // self.stride + 1)

    def __len__(self) -> int:
        """Return number of sequences."""
        return self.num_sequences

    def __getitem__(self, idx: int) -> dict:
        """
        Get a sequence.

        Args:
            idx: Sequence index

        Returns:
            Dictionary with input_ids and target_ids
        """
        start = idx * self.stride
        end = start + self.seq_len + 1

        if end > len(self.tokens):
            # Pad or truncate
            chunk = self.tokens[start : len(self.tokens)]
            chunk = np.concatenate([chunk, np.zeros(self.seq_len + 1 - len(chunk), dtype=np.uint32)])
        else:
            chunk = self.tokens[start:end]

        input_ids = chunk[:-1].astype(np.int64)
        target_ids = chunk[1:].astype(np.int64)

        return {
            "input_ids": input_ids,
            "target_ids": target_ids,
        }

    def close(self) -> None:
        """Close memory-mapped file."""
        self.token_stream.close()
