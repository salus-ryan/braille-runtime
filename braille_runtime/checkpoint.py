"""
Checkpoint save/load functionality.

Transparent checkpoint format:
{
  "config": asdict(config),
  "model_state_dict": model.state_dict(),
  "tokenizer_mode": tokenizer.mode,
  "vocab": optional_vocab,
  "metadata": {
    "created_at": "...",
    "runtime": "braille-runtime",
    "version": "0.1.0"
  }
}
"""

from dataclasses import asdict
from datetime import datetime
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .model import SemanticTransformer
    from .tokenizer import SemanticTokenizer


def save_checkpoint(
    path: str,
    model: "SemanticTransformer",
    tokenizer: "SemanticTokenizer",
    metadata: dict | None = None,
) -> None:
    """
    Save model checkpoint.

    Args:
        path: Path to save checkpoint
        model: Model to save
        tokenizer: Tokenizer to save
        metadata: Optional additional metadata
    """
    checkpoint = {
        "config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "tokenizer_mode": tokenizer.mode,
        "vocab": tokenizer.vocab,
        "metadata": {
            "created_at": datetime.utcnow().isoformat(),
            "runtime": "braille-runtime",
            "version": "0.1.0",
        },
    }

    if metadata is not None:
        checkpoint["metadata"].update(metadata)

    torch.save(checkpoint, path)


def load_checkpoint(
    path: str, device: str = "cpu"
) -> tuple["SemanticTransformer", "SemanticTokenizer", dict]:
    """
    Load model checkpoint.

    Args:
        path: Path to checkpoint
        device: Device to load model on

    Returns:
        Tuple of (model, tokenizer, metadata)
    """
    from .model import SemanticTransformer, ModelConfig
    from .tokenizer import SemanticTokenizer

    checkpoint = torch.load(path, map_location=device, weights_only=False)

    # Load config
    config_dict = checkpoint["config"]
    config = ModelConfig(**config_dict)

    # Create model
    model = SemanticTransformer(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    # Create tokenizer
    tokenizer_mode = checkpoint["tokenizer_mode"]
    vocab = checkpoint.get("vocab")
    tokenizer = SemanticTokenizer(mode=tokenizer_mode, vocab_path=None)
    if vocab is not None:
        tokenizer.vocab = vocab
        tokenizer.id_to_token = {v: k for k, v in vocab.items()}
        tokenizer.vocab_size = len(vocab)
        if tokenizer_mode == "symbol":
            tokenizer.special_tokens = {
                "<pad>": vocab["<pad>"],
                "<bos>": vocab["<bos>"],
                "<eos>": vocab["<eos>"],
                "<unk>": vocab["<unk>"],
            }

    return model, tokenizer, checkpoint["metadata"]
