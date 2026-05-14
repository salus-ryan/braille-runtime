"""
Tests for embeddings.
"""

import pytest
import torch

from braille_runtime.embeddings import SemanticEmbedding


def test_lookup_embedding_shape():
    """Test lookup embedding output shape."""
    vocab_size = 256
    d_model = 128
    embedding = SemanticEmbedding(vocab_size, d_model, mode="lookup")

    input_ids = torch.randint(0, vocab_size, (2, 10))
    output = embedding(input_ids)

    assert output.shape == (2, 10, d_model)


def test_structured_braille_embedding_shape():
    """Test structured_braille embedding output shape."""
    vocab_size = 256
    d_model = 128
    embedding = SemanticEmbedding(vocab_size, d_model, mode="structured_braille")

    input_ids = torch.randint(0, vocab_size, (2, 10))
    output = embedding(input_ids)

    assert output.shape == (2, 10, d_model)


def test_structured_braille_single_token():
    """Test structured_braille embedding for a single token."""
    vocab_size = 256
    d_model = 32
    embedding = SemanticEmbedding(vocab_size, d_model, mode="structured_braille")

    # Test token 0 (no dots active)
    input_ids = torch.tensor([[0]])
    output = embedding(input_ids)
    assert output.shape == (1, 1, d_model)

    # Test token 255 (all dots active)
    input_ids = torch.tensor([[255]])
    output = embedding(input_ids)
    assert output.shape == (1, 1, d_model)


def test_embedding_mode_validation():
    """Test that invalid mode raises error."""
    with pytest.raises(ValueError, match="Unknown mode"):
        SemanticEmbedding(256, 128, mode="invalid")
