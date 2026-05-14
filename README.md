# braille-runtime

A semantic model runtime with explicit tokenization, embeddings, and inspectable KV cache.

**This is not an Ollama clone.** We build a semantic runtime where the meaning of tokens, embeddings, cache entries, and generation state are explicit and inspectable.

PyTorch is used only as the tensor/autograd substrate. The runtime owns tokenization, embeddings, model architecture, KV cache, generation, checkpoints, and evaluation.

## Key Features

- **Custom tokenizer** with three modes: `byte`, `braille_cell`, and `symbol`
- **Structured Braille embeddings** that decompose 8-dot Braille cells into interpretable components (token lookup, dot embeddings, row embeddings, column embeddings, popcount embeddings)
- **Tiny causal transformer** with RMSNorm, multi-head attention, and optional RoPE
- **Explicit KV cache** with per-token metadata that can later be extended with semantic tags, compliance state, identity state, consent state, compression traces, or graph metadata
- **Manual generation loop** with temperature and top-k sampling
- **Transparent checkpoint format** with config, model state, tokenizer state, and metadata
- **Evaluation harness** for perplexity, tokens/sec, cache equivalence, and generation determinism

## Braille Cells as Native Symbols

Unicode Braille characters U+2800–U+28FF represent all 256 possible 8-dot Braille cells. The runtime treats each Braille cell as a native 8-bit symbol, enabling structured embeddings that capture the geometry of Braille patterns.

### Structured Braille Embeddings

In `structured_braille` mode, each token embedding is computed as the sum of:

1. **Token lookup embedding** - Learned embedding for the token ID
2. **Dot embeddings** - Sum of embeddings for each active dot position (8 dots total)
3. **Row embeddings** - Sum of embeddings for each row containing active dots (4 rows)
4. **Column embeddings** - Sum of embeddings for each column containing active dots (2 columns)
5. **Popcount embedding** - Embedding for the number of active dots (0-8)

Dot feature order follows standard 8-dot Braille numbering:
- bit 0 → dot 1 (top-left)
- bit 1 → dot 2 (upper-middle-left)
- bit 2 → dot 3 (lower-middle-left)
- bit 3 → dot 4 (top-right)
- bit 4 → dot 5 (upper-middle-right)
- bit 5 → dot 6 (lower-middle-right)
- bit 6 → dot 7 (bottom-left)
- bit 7 → dot 8 (bottom-right)

This decomposition makes the embedding space interpretable and enables semantic analysis of Braille patterns.

## Installation

```bash
pip install -e .
```

## Quickstart

```bash
# Train a tiny model on the toy corpus
python -m braille_runtime.cli train \
  --corpus examples/toy_corpus.txt \
  --mode braille_cell \
  --steps 200 \
  --batch-size 16 \
  --seq-len 128 \
  --d-model 128 \
  --layers 2 \
  --heads 4 \
  --out checkpoints/toy.pt

# Generate text from the checkpoint
python -m braille_runtime.cli generate \
  --checkpoint checkpoints/toy.pt \
  --prompt "hello" \
  --max-new-tokens 80

# Evaluate the model
python -m braille_runtime.cli eval \
  --checkpoint checkpoints/toy.pt \
  --corpus examples/toy_corpus.txt

# Run tests
pytest
```

## CLI Commands

### Train

```bash
python -m braille_runtime.cli train \
  --corpus PATH \
  --mode {byte,braille_cell,symbol} \
  --steps INT \
  --batch-size INT \
  --seq-len INT \
  --d-model INT \
  --layers INT \
  --heads INT \
  --d-ff INT \
  --print-every INT \
  --out PATH
```

### Generate

```bash
python -m braille_runtime.cli generate \
  --checkpoint PATH \
  --prompt STRING \
  --max-new-tokens INT \
  --temperature FLOAT \
  --top-k INT
```

### Evaluate

```bash
python -m braille_runtime.cli eval \
  --checkpoint PATH \
  --corpus PATH \
  --seq-len INT \
  --batch-size INT
```

## Project Structure

```
braille-runtime/
  braille_runtime/
    __init__.py
    tokenizer.py       # Custom tokenizer (byte, braille_cell, symbol)
    embeddings.py      # Structured Braille embeddings
    model.py          # Tiny causal transformer
    cache.py          # Explicit KV cache with metadata
    generate.py       # Autoregressive generation loop
    train.py          # Training loop
    checkpoint.py     # Checkpoint save/load
    dataset.py        # Corpus loading and chunking
    eval.py           # Evaluation harness
    cli.py            # Command-line interface
  tests/
    test_tokenizer.py
    test_embeddings.py
    test_cache.py
    test_model_forward.py
    test_generation.py
    test_checkpoint.py
  examples/
    toy_corpus.txt
```

## Implementation Constraints

- Keep the code simple and readable
- Prefer correctness over speed
- No Hugging Face Transformers
- No Ollama
- No llama.cpp
- No vLLM
- No external tokenizer package
- No custom CUDA kernels
- Do not over-engineer
- Every major class has docstrings
- First version runs on CPU
- CUDA support is opportunistic, not required
- The whole project is understandable by one person

## Definition of Done

- [x] Can install the package locally
- [x] Can train a tiny model on `examples/toy_corpus.txt`
- [x] Can generate text/Braille from a checkpoint
- [x] Can inspect the KV cache summary during generation
- [x] Tests pass
- [x] The implementation is small enough to rewrite from memory after reading it

## License

MIT
