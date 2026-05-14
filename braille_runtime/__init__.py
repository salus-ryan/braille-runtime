"""
braille-runtime: A semantic model runtime with explicit tokenization, embeddings, and inspectable KV cache.

This is not an Ollama clone. We build a semantic runtime where the meaning of tokens,
embeddings, cache entries, and generation state are explicit and inspectable.
"""

__version__ = "0.1.0"

from .tokenizer import SemanticTokenizer
from .embeddings import SemanticEmbedding
from .model import SemanticTransformer, ModelConfig
from .cache import SemanticKVCache
from .generate import generate
from .train import train
from .checkpoint import save_checkpoint, load_checkpoint

__all__ = [
    "SemanticTokenizer",
    "SemanticEmbedding",
    "SemanticTransformer",
    "ModelConfig",
    "SemanticKVCache",
    "generate",
    "train",
    "save_checkpoint",
    "load_checkpoint",
]
