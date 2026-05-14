"""
Tests for tokenizer.
"""

import json
import tempfile

import pytest

from braille_runtime.tokenizer import SemanticTokenizer


def test_byte_tokenizer_roundtrip():
    """Test byte tokenizer encode/decode roundtrip."""
    tokenizer = SemanticTokenizer(mode="byte")
    text = "hello world"
    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)
    assert decoded == text


def test_braille_tokenizer_roundtrip():
    """Test braille_cell tokenizer encode/decode roundtrip."""
    tokenizer = SemanticTokenizer(mode="braille_cell")
    # Use Braille characters
    text = "⠀⠁⠂⠃⠄⠅⠆⠇⠈"
    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)
    assert decoded == text


def test_symbol_tokenizer_basic():
    """Test symbol mode with JSON vocab."""
    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        "hello": 4,
        "world": 5,
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(vocab, f)
        vocab_path = f.name

    tokenizer = SemanticTokenizer(mode="symbol", vocab_path=vocab_path)

    # Test encoding
    encoded = tokenizer.encode("hello world", add_bos=True, add_eos=True)
    assert encoded == [1, 4, 5, 2]

    # Test decoding
    decoded = tokenizer.decode(encoded, skip_special=True)
    assert decoded == "hello world"

    # Test unknown token
    encoded = tokenizer.encode("hello unknown")
    assert 3 in encoded  # <unk> token


def test_symbol_tokenizer_validation():
    """Test that symbol mode validates required special tokens."""
    vocab = {
        "hello": 4,
        "world": 5,
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(vocab, f)
        vocab_path = f.name

    with pytest.raises(ValueError, match="Missing required special tokens"):
        SemanticTokenizer(mode="symbol", vocab_path=vocab_path)


def test_vocab_size():
    """Test vocab_size property."""
    byte_tokenizer = SemanticTokenizer(mode="byte")
    assert byte_tokenizer.vocab_size == 256

    braille_tokenizer = SemanticTokenizer(mode="braille_cell")
    assert braille_tokenizer.vocab_size == 256

    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        "hello": 4,
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(vocab, f)
        vocab_path = f.name

    symbol_tokenizer = SemanticTokenizer(mode="symbol", vocab_path=vocab_path)
    assert symbol_tokenizer.vocab_size == 5
