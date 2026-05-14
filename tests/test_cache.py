"""
Tests for KV cache.
"""

import pytest
import torch

from braille_runtime.cache import SemanticKVCache


def test_cache_append_get():
    """Test cache append and get operations."""
    cache = SemanticKVCache(n_layers=2)

    batch_size = 1
    n_heads = 4
    head_dim = 32
    seq_len = 10

    keys = torch.randn(batch_size, n_heads, seq_len, head_dim)
    values = torch.randn(batch_size, n_heads, seq_len, head_dim)

    cache.append(0, keys, values)

    retrieved_keys, retrieved_values = cache.get(0)
    assert retrieved_keys is not None
    assert retrieved_values is not None
    assert retrieved_keys.shape == keys.shape
    assert retrieved_values.shape == values.shape


def test_cache_length():
    """Test cache length tracking."""
    cache = SemanticKVCache(n_layers=2)

    assert cache.length(0) == 0

    batch_size = 1
    n_heads = 4
    head_dim = 32
    seq_len = 10

    keys = torch.randn(batch_size, n_heads, seq_len, head_dim)
    values = torch.randn(batch_size, n_heads, seq_len, head_dim)

    cache.append(0, keys, values)
    assert cache.length(0) == seq_len

    # Append more
    keys2 = torch.randn(batch_size, n_heads, seq_len, head_dim)
    values2 = torch.randn(batch_size, n_heads, seq_len, head_dim)
    cache.append(0, keys2, values2)
    assert cache.length(0) == seq_len * 2


def test_cache_clear():
    """Test cache clear operation."""
    cache = SemanticKVCache(n_layers=2)

    batch_size = 1
    n_heads = 4
    head_dim = 32
    seq_len = 10

    keys = torch.randn(batch_size, n_heads, seq_len, head_dim)
    values = torch.randn(batch_size, n_heads, seq_len, head_dim)

    cache.append(0, keys, values)
    assert cache.length(0) == seq_len

    cache.clear()
    assert cache.length(0) == 0


def test_cache_metadata():
    """Test cache metadata storage."""
    cache = SemanticKVCache(n_layers=2)

    batch_size = 1
    n_heads = 4
    head_dim = 32
    seq_len = 2

    keys = torch.randn(batch_size, n_heads, seq_len, head_dim)
    values = torch.randn(batch_size, n_heads, seq_len, head_dim)

    metadata = [
        {"token_id": 10, "position": 0, "mode": "braille_cell", "semantic_tags": []},
        {"token_id": 20, "position": 1, "mode": "braille_cell", "semantic_tags": []},
    ]

    cache.append(0, keys, values, metadata)

    summary = cache.summary()
    assert len(summary["metadata"][0]) == 2
    assert summary["metadata"][0][0]["token_id"] == 10


def test_cache_summary():
    """Test cache summary."""
    cache = SemanticKVCache(n_layers=2)

    batch_size = 1
    n_heads = 4
    head_dim = 32
    seq_len = 10

    keys = torch.randn(batch_size, n_heads, seq_len, head_dim)
    values = torch.randn(batch_size, n_heads, seq_len, head_dim)

    cache.append(0, keys, values)

    summary = cache.summary()
    assert summary["n_layers"] == 2
    assert summary["layer_lengths"] == [10, 0]
    assert summary["total_tokens"] == 10
    assert "memory_bytes" in summary


def test_cache_layer_index_bounds():
    """Test that invalid layer index raises error."""
    cache = SemanticKVCache(n_layers=2)

    with pytest.raises(IndexError):
        cache.length(2)

    with pytest.raises(IndexError):
        cache.get(2)
