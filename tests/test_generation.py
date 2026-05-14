"""
Tests for generation.
"""

import torch

from braille_runtime.generate import generate
from braille_runtime.model import ModelConfig, SemanticTransformer
from braille_runtime.tokenizer import SemanticTokenizer


def test_generation_basic():
    """Test basic generation."""
    config = ModelConfig(vocab_size=256, d_model=64, n_layers=1, n_heads=2, d_ff=256)
    model = SemanticTransformer(config)
    tokenizer = SemanticTokenizer(mode="byte")

    prompt = "hello"
    output = generate(model, tokenizer, prompt, max_new_tokens=10, temperature=0.8, device="cpu")

    assert isinstance(output, str)
    assert len(output) > len(prompt)


def test_generation_greedy():
    """Test greedy generation (temperature=0)."""
    config = ModelConfig(vocab_size=256, d_model=64, n_layers=1, n_heads=2, d_ff=256)
    model = SemanticTransformer(config)
    tokenizer = SemanticTokenizer(mode="byte")

    prompt = "hello"
    output1 = generate(model, tokenizer, prompt, max_new_tokens=5, temperature=0, device="cpu")
    output2 = generate(model, tokenizer, prompt, max_new_tokens=5, temperature=0, device="cpu")

    # Greedy should be deterministic
    assert output1 == output2


def test_generation_with_cache():
    """Test generation with cache."""
    config = ModelConfig(vocab_size=256, d_model=64, n_layers=1, n_heads=2, d_ff=256)
    model = SemanticTransformer(config)
    tokenizer = SemanticTokenizer(mode="byte")

    prompt = "hello"
    output = generate(
        model, tokenizer, prompt, max_new_tokens=10, temperature=0.8, use_cache=True, device="cpu"
    )

    assert isinstance(output, str)


def test_cached_uncached_equivalence():
    """Test that cached and uncached generation produce similar logits for prefix."""
    config = ModelConfig(vocab_size=256, d_model=64, n_layers=1, n_heads=2, d_ff=256)
    model = SemanticTransformer(config)
    tokenizer = SemanticTokenizer(mode="byte")

    prompt = "hello world"
    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)

    # Uncached forward
    logits_uncached, _ = model(input_ids, use_cache=False)

    # Cached forward
    logits_cached, cache = model(input_ids, use_cache=True)

    # Should be very close
    max_diff = (logits_cached - logits_uncached).abs().max().item()
    assert max_diff < 1e-5
