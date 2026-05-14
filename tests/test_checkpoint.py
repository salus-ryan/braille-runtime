"""
Tests for checkpoint save/load.
"""

import tempfile

import torch

from braille_runtime.checkpoint import load_checkpoint, save_checkpoint
from braille_runtime.model import ModelConfig, SemanticTransformer
from braille_runtime.tokenizer import SemanticTokenizer


def test_checkpoint_save_load():
    """Test checkpoint save and load."""
    config = ModelConfig(vocab_size=256, d_model=64, n_layers=1, n_heads=2, d_ff=256)
    model = SemanticTransformer(config)
    tokenizer = SemanticTokenizer(mode="byte")

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        checkpoint_path = f.name

    # Save checkpoint
    save_checkpoint(checkpoint_path, model, tokenizer, metadata={"test": "data"})

    # Load checkpoint
    loaded_model, loaded_tokenizer, metadata = load_checkpoint(checkpoint_path)

    # Check config
    assert loaded_model.config.vocab_size == config.vocab_size
    assert loaded_model.config.d_model == config.d_model

    # Check tokenizer
    assert loaded_tokenizer.mode == tokenizer.mode

    # Check metadata
    assert metadata["test"] == "data"
    assert metadata["runtime"] == "braille-runtime"


def test_checkpoint_model_state():
    """Test that model state is preserved in checkpoint."""
    config = ModelConfig(vocab_size=256, d_model=64, n_layers=1, n_heads=2, d_ff=256)
    model = SemanticTransformer(config)
    tokenizer = SemanticTokenizer(mode="byte")

    # Set a specific parameter value
    with torch.no_grad():
        model.layers[0].norm.weight.fill_(1.5)

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        checkpoint_path = f.name

    save_checkpoint(checkpoint_path, model, tokenizer)
    loaded_model, _, _ = load_checkpoint(checkpoint_path)

    # Check that parameter value is preserved
    assert torch.allclose(loaded_model.layers[0].norm.weight, torch.tensor([1.5] * 64))
