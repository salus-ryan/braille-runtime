"""
Training loop for next-token prediction.
"""

import time
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

if TYPE_CHECKING:
    from .model import SemanticTransformer


def train(
    model: "SemanticTransformer",
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str = "cpu",
    steps: int = 1000,
    print_every: int = 100,
    checkpoint_path: str | None = None,
) -> dict:
    """
    Train model on next-token prediction.

    Args:
        model: The transformer model
        dataloader: DataLoader for training data
        optimizer: Optimizer
        device: Device to train on
        steps: Number of training steps
        print_every: Print loss every N steps
        checkpoint_path: Path to save checkpoint

    Returns:
        Training metrics
    """
    model.train()
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    step_count = 0
    total_loss = 0

    start_time = time.time()

    while step_count < steps:
        for batch in dataloader:
            if step_count >= steps:
                break

            # Move batch to device
            input_ids = batch["input_ids"].to(device)
            target_ids = batch["target_ids"].to(device)

            # Forward pass
            logits, _ = model(input_ids, use_cache=False)

            # Reshape for loss calculation
            batch_size, seq_len, vocab_size = logits.shape
            logits = logits.view(-1, vocab_size)
            target_ids = target_ids.view(-1)

            # Calculate loss
            loss = criterion(logits, target_ids)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            step_count += 1

            # Print progress
            if step_count % print_every == 0:
                avg_loss = total_loss / print_every
                elapsed = time.time() - start_time
                tokens_per_sec = (step_count * input_ids.shape[0] * input_ids.shape[1]) / elapsed
                print(
                    f"Step {step_count}/{steps} | Loss: {avg_loss:.4f} | Tokens/sec: {tokens_per_sec:.0f}"
                )
                total_loss = 0

            # Save checkpoint
            if checkpoint_path is not None and step_count % print_every == 0:
                from .checkpoint import save_checkpoint
                from .tokenizer import SemanticTokenizer

                # Get tokenizer from dataloader if available
                tokenizer = getattr(dataloader.dataset, "tokenizer", None)
                if tokenizer is None:
                    # Create a default tokenizer
                    tokenizer = SemanticTokenizer(mode="byte")

                save_checkpoint(
                    checkpoint_path,
                    model,
                    tokenizer,
                    metadata={"step": step_count, "loss": avg_loss if step_count % print_every == 0 else loss.item()},
                )

    # Final checkpoint
    if checkpoint_path is not None:
        from .checkpoint import save_checkpoint
        from .tokenizer import SemanticTokenizer

        tokenizer = getattr(dataloader.dataset, "tokenizer", None)
        if tokenizer is None:
            tokenizer = SemanticTokenizer(mode="byte")

        save_checkpoint(checkpoint_path, model, tokenizer, metadata={"step": step_count, "loss": loss.item()})

    elapsed = time.time() - start_time
    return {
        "steps": step_count,
        "final_loss": loss.item(),
        "elapsed_time": elapsed,
    }
