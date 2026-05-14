"""
FastAPI server for braille-runtime generation API.
"""

import time
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .checkpoint import load_checkpoint
from .generate import generate
from .model import SemanticTransformer
from .tokenizer import SemanticTokenizer

app = FastAPI(title="braille-runtime API", version="1.0.0")

# Global model and tokenizer
model: Optional[SemanticTransformer] = None
tokenizer: Optional[SemanticTokenizer] = None
device = "cpu"


class GenerationRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 50
    temperature: float = 0.8
    top_k: int = 50
    repetition_penalty: float = 0.0
    output_format: str = "decoded_utf8"  # "raw_braille" or "decoded_utf8"


class GenerationResponse(BaseModel):
    output: str
    output_format: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    inference_time_sec: float
    tokens_per_sec: float


class DebugGenerationRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 50
    temperature: float = 0.8
    top_k: int = 50


class DebugGenerationResponse(BaseModel):
    output: str
    token_ids: list[int]
    raw_braille: list[str]
    decoded_utf8: str
    logits_stats: dict
    cache_summary: dict
    sampling_config: dict
    repetition_metrics: dict
    input_tokens: int
    output_tokens: int
    total_tokens: int
    inference_time_sec: float
    tokens_per_sec: float


class DecodeTokensRequest(BaseModel):
    token_ids: list[int]


class DecodeTokensResponse(BaseModel):
    decoded: str
    token_count: int


class OverfitTestRequest(BaseModel):
    corpus_path: str
    epochs: int = 10
    batch_size: int = 16
    seq_len: int = 64
    learning_rate: float = 1e-3


class OverfitTestResponse(BaseModel):
    status: str
    final_train_loss: float
    memorization_accuracy: float
    epochs_completed: int


@app.on_event("startup")
async def load_model():
    """Load model on startup."""
    global model, tokenizer, device

    checkpoint_path = "checkpoints/toy_trained.pt"
    model, tokenizer, _ = load_checkpoint(checkpoint_path, device=device)
    print(f"Model loaded from {checkpoint_path}")
    print(f"Device: {device}")
    print(f"Config: {model.config}")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "braille-runtime API",
        "version": "1.0.0",
        "endpoints": {
            "generate": "/generate",
            "generate_debug": "/generate_debug",
            "decode_tokens": "/decode_tokens",
            "overfit_test": "/overfit_test",
            "health": "/health",
        },
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "tokenizer_loaded": tokenizer is not None,
    }


@app.post("/generate", response_model=GenerationResponse)
async def generate_text(request: GenerationRequest):
    """
    Generate text from prompt.

    Args:
        request: Generation request with prompt and parameters

    Returns:
        Generation response with output and metrics
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Tokenize input
    input_tokens = tokenizer.encode(request.prompt)
    input_token_count = len(input_tokens)

    # Generate with timing
    start_time = time.time()
    output = generate(
        model,
        tokenizer,
        request.prompt,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
        top_k=request.top_k,
        use_cache=False,
        device=device,
    )
    end_time = time.time()

    # Handle output format
    if request.output_format == "decoded_utf8" and tokenizer.mode == "braille_cell":
        # Convert Braille to UTF-8 by treating as raw bytes
        # For now, return as-is since we need byte tokenizer for proper UTF-8
        pass  # Will be handled by using byte tokenizer in separate runs

    # Tokenize output
    output_tokens = tokenizer.encode(output)
    output_token_count = len(output_tokens) - input_token_count  # Only count new tokens

    # Calculate metrics
    inference_time = end_time - start_time
    total_tokens = input_token_count + output_token_count
    tokens_per_sec = output_token_count / inference_time if inference_time > 0 else 0

    return GenerationResponse(
        output=output,
        output_format=request.output_format,
        input_tokens=input_token_count,
        output_tokens=output_token_count,
        total_tokens=total_tokens,
        inference_time_sec=inference_time,
        tokens_per_sec=tokens_per_sec,
    )


def calculate_repetition_metrics(token_ids: list[int], n: int = 2) -> dict:
    """Calculate repetition metrics for generated tokens."""
    if len(token_ids) < n:
        return {
            "repeated_ngram_rate": 0.0,
            "unique_token_ratio": 1.0,
            "unique_tokens": len(set(token_ids)),
            "total_tokens": len(token_ids),
        }

    # Calculate n-gram repetitions
    ngrams = [tuple(token_ids[i:i+n]) for i in range(len(token_ids) - n + 1)]
    unique_ngrams = set(ngrams)
    repeated_ngrams = len(ngrams) - len(unique_ngrams)
    repeated_ngram_rate = repeated_ngrams / len(ngrams) if ngrams else 0.0

    # Unique token ratio
    unique_tokens = len(set(token_ids))
    unique_token_ratio = unique_tokens / len(token_ids)

    return {
        "repeated_ngram_rate": repeated_ngram_rate,
        "unique_token_ratio": unique_token_ratio,
        "unique_tokens": unique_tokens,
        "total_tokens": len(token_ids),
    }


@app.post("/generate_debug", response_model=DebugGenerationResponse)
async def generate_debug(request: DebugGenerationRequest):
    """
    Generate text with detailed debug information.

    Args:
        request: Generation request with prompt and parameters

    Returns:
        Debug generation response with token_ids, raw_braille, decoded_utf8, logits stats, cache summary, sampling config, repetition metrics
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Tokenize input
    input_tokens = tokenizer.encode(request.prompt)
    input_token_count = len(input_tokens)

    # Generate with cache for debug info
    start_time = time.time()
    output = generate(
        model,
        tokenizer,
        request.prompt,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
        top_k=request.top_k,
        use_cache=True,
        device=device,
    )
    end_time = time.time()

    # Get all token IDs
    all_tokens = tokenizer.encode(output)

    # Get raw Braille characters for each token
    raw_braille = []
    for token_id in all_tokens:
        if tokenizer.mode == "braille_cell":
            # Convert token ID to Braille character
            if 0 <= token_id <= 255:
                raw_braille.append(chr(0x2800 + token_id))
            else:
                raw_braille.append(f"[{token_id}]")
        else:
            raw_braille.append(f"[{token_id}]")

    # Decode to UTF-8
    decoded_utf8 = tokenizer.decode(all_tokens)

    # Calculate logits stats (need to run forward pass)
    input_tensor = torch.tensor([input_tokens], dtype=torch.long, device=device)
    with torch.no_grad():
        logits, cache = model(input_tensor, use_cache=True)
        logits_np = logits[0, -1, :].cpu().numpy()
        logits_stats = {
            "mean": float(logits_np.mean()),
            "std": float(logits_np.std()),
            "min": float(logits_np.min()),
            "max": float(logits_np.max()),
            "argmax": int(logits_np.argmax()),
        }

    # Cache summary
    cache_summary = cache.summary() if cache else {"cache": "disabled"}

    # Sampling config
    sampling_config = {
        "temperature": request.temperature,
        "top_k": request.top_k,
        "max_new_tokens": request.max_new_tokens,
    }

    # Repetition metrics
    repetition_metrics = calculate_repetition_metrics(all_tokens, n=2)

    # Calculate metrics
    inference_time = end_time - start_time
    output_token_count = len(all_tokens) - input_token_count
    total_tokens = input_token_count + output_token_count
    tokens_per_sec = output_token_count / inference_time if inference_time > 0 else 0

    return DebugGenerationResponse(
        output=output,
        token_ids=all_tokens,
        raw_braille=raw_braille,
        decoded_utf8=decoded_utf8,
        logits_stats=logits_stats,
        cache_summary=cache_summary,
        sampling_config=sampling_config,
        repetition_metrics=repetition_metrics,
        input_tokens=input_token_count,
        output_tokens=output_token_count,
        total_tokens=total_tokens,
        inference_time_sec=inference_time,
        tokens_per_sec=tokens_per_sec,
    )


@app.post("/decode_tokens", response_model=DecodeTokensResponse)
async def decode_tokens(request: DecodeTokensRequest):
    """
    Decode token IDs to text.

    Args:
        request: Token IDs to decode

    Returns:
        Decoded text and token count
    """
    if tokenizer is None:
        raise HTTPException(status_code=503, detail="Tokenizer not loaded")

    decoded = tokenizer.decode(request.token_ids)
    return DecodeTokensResponse(decoded=decoded, token_count=len(request.token_ids))


@app.post("/overfit_test", response_model=OverfitTestResponse)
async def overfit_test(request: OverfitTestRequest):
    """
    Run overfit test on tiny corpus.

    Args:
        request: Overfit test configuration

    Returns:
        Overfit test results with final loss and memorization accuracy
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Load corpus
    with open(request.corpus_path, "r") as f:
        corpus_text = f.read()

    # Tokenize corpus
    corpus_tokens = tokenizer.encode(corpus_text)
    corpus_tensor = torch.tensor(corpus_tokens, dtype=torch.long, device=device)

    # Simple overfit training
    optimizer = torch.optim.AdamW(model.parameters(), lr=request.learning_rate)

    for epoch in range(request.epochs):
        model.train()
        total_loss = 0
        total_batches = 0

        # Train on corpus in chunks
        for i in range(0, len(corpus_tensor) - request.seq_len, request.seq_len):
            chunk = corpus_tensor[i:i + request.seq_len + 1]
            if len(chunk) < request.seq_len + 1:
                break

            input_ids = chunk[:-1].unsqueeze(0)
            target_ids = chunk[1:].unsqueeze(0)

            optimizer.zero_grad()
            logits, _ = model(input_ids, use_cache=False)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.shape[-1]),
                target_ids.view(-1),
            )
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_batches += 1

        avg_loss = total_loss / total_batches if total_batches > 0 else float("inf")

    # Test memorization
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0

        for i in range(0, len(corpus_tensor) - request.seq_len, request.seq_len):
            chunk = corpus_tensor[i:i + request.seq_len + 1]
            if len(chunk) < request.seq_len + 1:
                break

            input_ids = chunk[:-1].unsqueeze(0)
            target_ids = chunk[1:]

            logits, _ = model(input_ids, use_cache=False)
            predicted = logits.argmax(dim=-1)

            correct += (predicted[0] == target_ids).sum().item()
            total += target_ids.numel()

    accuracy = correct / total if total > 0 else 0

    return OverfitTestResponse(
        status="completed",
        final_train_loss=avg_loss,
        memorization_accuracy=accuracy,
        epochs_completed=request.epochs,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
