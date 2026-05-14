"""
Extended evaluation for daemon training.

Adds cache equivalence testing and generation samples to the basic evaluation.
"""

import time
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

if TYPE_CHECKING:
    from .model import SemanticTransformer
    from .tokenizer import SemanticTokenizer


def evaluate_with_cache(
    model: "SemanticTransformer",
    dataloader: DataLoader,
    device: str = "cpu",
) -> dict:
    """
    Evaluate model with cache memory tracking.

    Args:
        model: Model to evaluate
        dataloader: Evaluation dataloader
        device: Device to run on

    Returns:
        Dictionary with evaluation metrics including cache info
    """
    model.eval()
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0
    total_tokens = 0
    cache_memory_bytes = 0

    start_time = time.time()

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            target_ids = batch["target_ids"].to(device)

            # Evaluate with cache
            logits, cache = model(input_ids, use_cache=True)

            batch_size, seq_len, vocab_size = logits.shape
            logits = logits.view(-1, vocab_size)
            target_ids = target_ids.view(-1)

            loss = criterion(logits, target_ids)
            total_loss += loss.item()
            total_tokens += target_ids.numel()

            # Track cache memory
            if cache is not None:
                summary = cache.summary()
                cache_memory_bytes = summary.get("memory_bytes", 0)

    elapsed = time.time() - start_time
    avg_loss = total_loss / total_tokens
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    tokens_per_sec = total_tokens / elapsed

    return {
        "loss": avg_loss,
        "perplexity": perplexity,
        "tokens_per_sec": tokens_per_sec,
        "cache_memory_bytes": cache_memory_bytes,
        "cache_memory_mb": cache_memory_bytes / (1024 * 1024) if cache_memory_bytes > 0 else 0,
    }


def test_cache_equivalence_detailed(
    model: "SemanticTransformer",
    tokenizer: "SemanticTokenizer",
    test_prompts: list[str],
    device: str = "cpu",
) -> dict:
    """
    Test cache equivalence on multiple prompts.

    Args:
        model: Model to test
        tokenizer: Tokenizer
        test_prompts: List of test prompts
        device: Device to run on

    Returns:
        Dictionary with equivalence test results
    """
    model.eval()
    model = model.to(device)

    results = {
        "prompts_tested": len(test_prompts),
        "passed": 0,
        "failed": 0,
        "max_diffs": [],
        "mean_diffs": [],
    }

    for prompt in test_prompts:
        input_ids = tokenizer.encode(prompt)
        if not input_ids:
            continue

        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

        # Uncached forward
        logits_uncached, _ = model(input_tensor, use_cache=False)

        # Cached forward
        logits_cached, _ = model(input_tensor, use_cache=True)

        # Compare
        max_diff = (logits_cached - logits_uncached).abs().max().item()
        mean_diff = (logits_cached - logits_uncached).abs().mean().item()

        results["max_diffs"].append(max_diff)
        results["mean_diffs"].append(mean_diff)

        if max_diff < 1e-5:
            results["passed"] += 1
        else:
            results["failed"] += 1

    results["overall_max_diff"] = max(results["max_diffs"]) if results["max_diffs"] else 0
    results["overall_mean_diff"] = sum(results["mean_diffs"]) / len(results["mean_diffs"]) if results["mean_diffs"] else 0
    results["all_equivalent"] = results["failed"] == 0

    return results


def generate_samples(
    model: "SemanticTransformer",
    tokenizer: "SemanticTokenizer",
    prompts: list[str],
    max_new_tokens: int = 50,
    temperature: float = 0.8,
    device: str = "cpu",
) -> list[dict]:
    """
    Generate samples for evaluation.

    Args:
        model: Model to use
        tokenizer: Tokenizer
        prompts: List of prompts
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        device: Device to run on

    Returns:
        List of generation results
    """
    from .generate import generate

    model.eval()
    model = model.to(device)

    results = []
    for prompt in prompts:
        output = generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            use_cache=True,
            device=device,
        )

        results.append({
            "prompt": prompt,
            "output": output,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
        })

    return results
