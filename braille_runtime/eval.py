"""
Evaluation harness for model performance metrics.

Implements:
- perplexity
- tokens/sec
- cache memory usage estimate
- generation determinism under greedy decoding
- cache/no-cache equivalence test
"""

import time
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

if TYPE_CHECKING:
    from .model import SemanticTransformer
    from .tokenizer import SemanticTokenizer


def compute_perplexity(
    model: "SemanticTransformer", dataloader: DataLoader, device: str = "cpu"
) -> float:
    """
    Compute perplexity on dataset.

    Args:
        model: Model to evaluate
        dataloader: DataLoader for evaluation data
        device: Device to run on

    Returns:
        Perplexity score
    """
    model.eval()
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0
    total_tokens = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            target_ids = batch["target_ids"].to(device)

            logits, _ = model(input_ids, use_cache=False)

            batch_size, seq_len, vocab_size = logits.shape
            logits = logits.view(-1, vocab_size)
            target_ids = target_ids.view(-1)

            loss = criterion(logits, target_ids)
            total_loss += loss.item()
            total_tokens += target_ids.numel()

    avg_loss = total_loss / total_tokens
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    return perplexity


def compute_tokens_per_sec(
    model: "SemanticTransformer", dataloader: DataLoader, device: str = "cpu"
) -> float:
    """
    Compute tokens per second.

    Args:
        model: Model to evaluate
        dataloader: DataLoader for evaluation data
        device: Device to run on

    Returns:
        Tokens per second
    """
    model.eval()
    model = model.to(device)

    total_tokens = 0
    start_time = time.time()

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            total_tokens += input_ids.numel()
            _, _ = model(input_ids, use_cache=False)

    elapsed = time.time() - start_time
    return total_tokens / elapsed


def test_cache_equivalence(
    model: "SemanticTransformer", tokenizer: "SemanticTokenizer", prompt: str, device: str = "cpu"
) -> dict:
    """
    Test that cached and uncached generation produce equivalent logits.

    Args:
        model: Model to test
        tokenizer: Tokenizer
        prompt: Test prompt
        device: Device to run on

    Returns:
        Dictionary with test results
    """
    model.eval()
    model = model.to(device)

    input_ids = tokenizer.encode(prompt)
    if not input_ids:
        return {"error": "Empty prompt"}

    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

    # Uncached forward pass
    logits_uncached, _ = model(input_tensor, use_cache=False)

    # Cached forward pass
    logits_cached, cache = model(input_tensor, use_cache=True)

    # Compare logits
    max_diff = (logits_cached - logits_uncached).abs().max().item()
    mean_diff = (logits_cached - logits_uncached).abs().mean().item()

    return {
        "max_logit_diff": max_diff,
        "mean_logit_diff": mean_diff,
        "equivalent": max_diff < 1e-5,
        "cache_summary": cache.summary() if cache else None,
    }


def test_generation_determinism(
    model: "SemanticTransformer",
    tokenizer: "SemanticTokenizer",
    prompt: str,
    device: str = "cpu",
) -> dict:
    """
    Test that greedy generation is deterministic.

    Args:
        model: Model to test
        tokenizer: Tokenizer
        prompt: Test prompt
        device: Device to run on

    Returns:
        Dictionary with test results
    """
    from .generate import generate

    # Generate twice with temperature=0 (greedy)
    gen1 = generate(model, tokenizer, prompt, max_new_tokens=20, temperature=0, device=device)
    gen2 = generate(model, tokenizer, prompt, max_new_tokens=20, temperature=0, device=device)

    return {
        "generation_1": gen1,
        "generation_2": gen2,
        "deterministic": gen1 == gen2,
    }


def evaluate(
    model: "SemanticTransformer",
    tokenizer: "SemanticTokenizer",
    dataloader: DataLoader,
    device: str = "cpu",
) -> dict:
    """
    Run full evaluation suite.

    Args:
        model: Model to evaluate
        tokenizer: Tokenizer
        dataloader: DataLoader for evaluation data
        device: Device to run on

    Returns:
        Dictionary with all evaluation metrics
    """
    results = {}

    # Perplexity
    print("Computing perplexity...")
    results["perplexity"] = compute_perplexity(model, dataloader, device)

    # Tokens per second
    print("Computing tokens per second...")
    results["tokens_per_sec"] = compute_tokens_per_sec(model, dataloader, device)

    # Cache equivalence test
    print("Testing cache equivalence...")
    sample_prompt = "hello world"
    results["cache_equivalence"] = test_cache_equivalence(model, tokenizer, sample_prompt, device)

    # Generation determinism test
    print("Testing generation determinism...")
    results["generation_determinism"] = test_generation_determinism(
        model, tokenizer, sample_prompt, device
    )

    return results
