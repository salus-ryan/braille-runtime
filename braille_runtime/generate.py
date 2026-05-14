"""
Autoregressive generation loop.

Implements manual generation with:
- temperature sampling
- top-k sampling
- greedy decoding when temperature is 0
"""

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .model import SemanticTransformer
    from .tokenizer import SemanticTokenizer


@torch.no_grad()
def generate(
    model: "SemanticTransformer",
    tokenizer: "SemanticTokenizer",
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int | None = 50,
    use_cache: bool = True,
    device: str = "cpu",
) -> str:
    """
    Generate text autoregressively.

    Args:
        model: The transformer model
        tokenizer: Tokenizer for encoding/decoding
        prompt: Input prompt
        max_new_tokens: Maximum number of new tokens to generate
        temperature: Sampling temperature (0 for greedy)
        top_k: Top-k sampling (None to disable)
        use_cache: Whether to use KV cache
        device: Device to run on

    Returns:
        Generated text
    """
    model.eval()
    model = model.to(device)

    # Encode prompt
    input_ids = tokenizer.encode(prompt)
    if not input_ids:
        return ""

    # Convert to tensor
    input_ids = torch.tensor([input_ids], dtype=torch.long, device=device)

    # Initial forward pass
    logits, cache = model(input_ids, use_cache=use_cache)

    # Generate tokens
    generated_ids = []

    for _ in range(max_new_tokens):
        # Get logits for last token
        last_logits = logits[0, -1, :]

        # Apply temperature
        if temperature > 0:
            last_logits = last_logits / temperature
        else:
            # Greedy decoding
            next_token = torch.argmax(last_logits).item()
            generated_ids.append(next_token)

            # Prepare next input
            input_ids = torch.tensor([[next_token]], dtype=torch.long, device=device)
            logits, cache = model(input_ids, cache=cache, use_cache=use_cache)

            # Check for EOS if in symbol mode
            if tokenizer.mode == "symbol" and next_token == tokenizer.special_tokens["<eos>"]:
                break

            continue

        # Apply top-k if specified
        if top_k is not None:
            top_k = min(top_k, last_logits.shape[0])
            values, indices = torch.topk(last_logits, top_k)
            last_logits = torch.full_like(last_logits, float("-inf"))
            last_logits.scatter_(0, indices, values)

        # Sample from distribution
        probs = torch.softmax(last_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1).item()
        generated_ids.append(next_token)

        # Prepare next input
        input_ids = torch.tensor([[next_token]], dtype=torch.long, device=device)
        logits, cache = model(input_ids, cache=cache, use_cache=use_cache)

        # Check for EOS if in symbol mode
        if tokenizer.mode == "symbol" and next_token == tokenizer.special_tokens["<eos>"]:
            break

    # Decode generated tokens
    generated_text = tokenizer.decode(generated_ids, skip_special=True)

    # Combine prompt and generation
    return prompt + generated_text
