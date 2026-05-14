Build a from-scratch semantic model runtime MVP named `braille-runtime`.

Goal: create a small, understandable, vertically integrated local AI stack where we own the tokenizer, embedding layer, model architecture, KV cache mechanism, generation loop, training loop, checkpoint format, and evaluation harness. Use PyTorch for tensor math/autograd, but do not use Hugging Face Transformers, Ollama, llama.cpp, vLLM, or any external generation runtime.

Core principle: we are not building an Ollama clone. We are building a semantic runtime where the meaning of tokens, embeddings, cache entries, and generation state are explicit and inspectable.

Repository structure:

```text
braille-runtime/
  README.md
  requirements.txt
  pyproject.toml
  braille_runtime/
    __init__.py
    tokenizer.py
    embeddings.py
    model.py
    cache.py
    train.py
    generate.py
    checkpoint.py
    dataset.py
    eval.py
    cli.py
  tests/
    test_tokenizer.py
    test_embeddings.py
    test_cache.py
    test_model_forward.py
    test_generation.py
  examples/
    toy_corpus.txt
    train_toy.py
    generate_toy.py
```

Use Python 3.11+ and PyTorch.

Implement the following.

1. Tokenizer

Create a custom tokenizer that supports three modes:

```text
byte
braille_cell
symbol
```

`byte` mode:

* Encodes UTF-8 bytes as integers 0–255.
* Decodes integers 0–255 back to text when valid.

`braille_cell` mode:

* Treats Unicode Braille characters U+2800–U+28FF as native 8-bit symbols.
* Converts each Braille character to an integer 0–255 by subtracting U+2800.
* Converts integers 0–255 back to Braille characters by adding U+2800.

`symbol` mode:

* Allows a small custom vocabulary loaded from JSON.
* Include special tokens:

  * `<pad>`
  * `<bos>`
  * `<eos>`
  * `<unk>`

Expose:

```python
class SemanticTokenizer:
    def __init__(self, mode: str = "braille_cell", vocab_path: str | None = None): ...
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]: ...
    def decode(self, ids: list[int], skip_special: bool = True) -> str: ...
    @property
    def vocab_size(self) -> int: ...
```

2. Structured Braille embeddings

Implement a custom embedding layer that can operate in two modes:

```text
lookup
structured_braille
```

`lookup`:

* Standard `nn.Embedding(vocab_size, d_model)`.

`structured_braille`:

* For each token id 0–255, derive 8 binary dot features.
* Dot feature order should be deterministic and documented.
* Build an embedding from:

  * learned token lookup
  * learned dot embeddings
  * learned row embeddings
  * learned column embeddings
  * learned popcount embedding
* Combine these into a `d_model` vector.

Expose:

```python
class SemanticEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, mode: str = "structured_braille"): ...
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor: ...
```

3. Tiny causal transformer

Implement a minimal causal decoder-only transformer with:

```text
RMSNorm
multi-head causal self-attention
rotary position embeddings optional but default off
MLP block
residual connections
final lm_head
```

Config:

```python
@dataclass
class ModelConfig:
    vocab_size: int = 256
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 512
    max_seq_len: int = 512
    dropout: float = 0.0
    embedding_mode: str = "structured_braille"
    use_rope: bool = False
```

Expose:

```python
class SemanticTransformer(nn.Module):
    def __init__(self, config: ModelConfig): ...
    def forward(
        self,
        input_ids: torch.Tensor,
        cache: "SemanticKVCache | None" = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, "SemanticKVCache | None"]:
        ...
```

The output logits shape must be:

```text
(batch, seq_len, vocab_size)
```

4. Custom KV cache

Implement a KV cache that is explicit and inspectable.

Each layer stores:

```text
keys:   (batch, heads, time, head_dim)
values: (batch, heads, time, head_dim)
metadata per token position
```

Metadata should minimally include:

```python
{
  "token_id": int,
  "position": int,
  "mode": str,
  "semantic_tags": list[str],
}
```

Expose:

```python
class SemanticKVCache:
    def __init__(self, n_layers: int): ...
    def append(self, layer_idx: int, keys: torch.Tensor, values: torch.Tensor, metadata: list[dict] | None = None): ...
    def get(self, layer_idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]: ...
    def clear(self): ...
    def length(self, layer_idx: int = 0) -> int: ...
    def summary(self) -> dict: ...
```

Important:

* The cache must work for autoregressive generation.
* Generation with cache and generation without cache should produce numerically close logits for the same prefix.
* Add tests for this.

5. Generation loop

Implement manual autoregressive generation.

Expose:

```python
@torch.no_grad()
def generate(
    model: SemanticTransformer,
    tokenizer: SemanticTokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int | None = 50,
    use_cache: bool = True,
    device: str = "cpu",
) -> str:
    ...
```

Sampling:

* temperature
* top-k
* greedy when temperature is 0 or near 0

Do not call any external generation library.

6. Training loop

Implement a simple next-token prediction training loop.

Requirements:

* Load plain text corpus.
* Tokenize.
* Chunk into fixed-length sequences.
* Train causal LM objective.
* Save checkpoints.
* Print loss every N steps.
* Support CPU and CUDA if available.

Expose CLI:

```bash
python -m braille_runtime.cli train \
  --corpus examples/toy_corpus.txt \
  --mode braille_cell \
  --steps 500 \
  --batch-size 16 \
  --seq-len 128 \
  --d-model 128 \
  --layers 2 \
  --heads 4 \
  --out checkpoints/toy.pt
```

7. Checkpoint format

Use a simple transparent checkpoint format:

```python
{
  "config": asdict(config),
  "model_state_dict": model.state_dict(),
  "tokenizer_mode": tokenizer.mode,
  "vocab": optional_vocab,
  "metadata": {
    "created_at": "...",
    "runtime": "braille-runtime",
    "version": "0.1.0"
  }
}
```

Expose:

```python
def save_checkpoint(path: str, model: SemanticTransformer, tokenizer: SemanticTokenizer, metadata: dict | None = None): ...
def load_checkpoint(path: str, device: str = "cpu") -> tuple[SemanticTransformer, SemanticTokenizer, dict]: ...
```

8. Evaluation harness

Implement simple evaluations:

```text
perplexity
tokens/sec
cache memory usage estimate
generation determinism under greedy decoding
cache/no-cache equivalence test
```

CLI:

```bash
python -m braille_runtime.cli eval \
  --checkpoint checkpoints/toy.pt \
  --corpus examples/toy_corpus.txt
```

9. Tests

Add pytest tests for:

* byte tokenizer roundtrip
* braille tokenizer roundtrip
* structured embedding output shape
* model forward output shape
* KV cache append/get/length
* cached vs uncached generation equivalence on logits for a short sequence
* checkpoint save/load
* CLI smoke tests where feasible

10. README

Write a concise README explaining:

* This is a semantic runtime, not an Ollama clone.
* PyTorch is used only as the tensor/autograd substrate.
* The runtime owns tokenization, embeddings, model architecture, KV cache, generation, checkpoints, and evaluation.
* Braille cells are treated as native 8-bit symbols.
* The KV cache is explicitly inspectable and can later be extended with semantic tags, compliance state, identity state, consent state, compression traces, or graph metadata.

Include quickstart:

```bash
pip install -e .
python -m braille_runtime.cli train --corpus examples/toy_corpus.txt --steps 200 --out checkpoints/toy.pt
python -m braille_runtime.cli generate --checkpoint checkpoints/toy.pt --prompt "hello" --max-new-tokens 80
python -m braille_runtime.cli eval --checkpoint checkpoints/toy.pt --corpus examples/toy_corpus.txt
pytest
```

Implementation constraints:

* Keep the code simple and readable.
* Prefer correctness over speed.
* No Hugging Face Transformers.
* No Ollama.
* No llama.cpp.
* No vLLM.
* No external tokenizer package.
* Do not implement custom CUDA kernels.
* Do not over-engineer.
* Every major class should have docstrings.
* The first version should run on CPU.
* CUDA support should be opportunistic, not required.
* The whole project should be understandable by one person.

Definition of done:

* I can install the package locally.
* I can train a tiny model on `examples/toy_corpus.txt`.
* I can generate text/Braille from a checkpoint.
* I can inspect the KV cache summary during generation.
* Tests pass.
* The implementation is small enough to rewrite from memory after reading it.
