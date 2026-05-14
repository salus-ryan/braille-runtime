"""
Tests for model forward pass.
"""

import torch

from braille_runtime.model import ModelConfig, SemanticTransformer


def test_model_forward_shape():
    """Test model forward output shape."""
    config = ModelConfig(
        vocab_size=256,
        d_model=128,
        n_layers=2,
        n_heads=4,
        d_ff=512,
        max_seq_len=512,
    )
    model = SemanticTransformer(config)

    batch_size = 2
    seq_len = 10
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    logits, _ = model(input_ids, use_cache=False)

    assert logits.shape == (batch_size, seq_len, config.vocab_size)


def test_model_forward_with_cache():
    """Test model forward with cache."""
    config = ModelConfig(
        vocab_size=256,
        d_model=128,
        n_layers=2,
        n_heads=4,
        d_ff=512,
        max_seq_len=512,
    )
    model = SemanticTransformer(config)

    batch_size = 1
    seq_len = 10
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    logits, cache = model(input_ids, use_cache=True)

    assert logits.shape == (batch_size, seq_len, config.vocab_size)
    assert cache is not None
    assert cache.length(0) == seq_len


def test_model_config_defaults():
    """Test model config defaults."""
    config = ModelConfig()
    assert config.vocab_size == 256
    assert config.d_model == 128
    assert config.n_layers == 2
    assert config.n_heads == 4
