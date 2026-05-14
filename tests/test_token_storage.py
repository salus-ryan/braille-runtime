"""
Tests for memory-mapped token stream storage.
"""

import tempfile

import numpy as np

from braille_runtime.corpus import CorpusManifest, CorpusFile
from braille_runtime.token_storage import TokenStream, prepare_token_stream, MemmapDataset
from braille_runtime.tokenizer import SemanticTokenizer


def test_token_stream_creation():
    """Test token stream creation and loading."""
    # Create dummy data
    tokens = np.array([1, 2, 3, 4, 5], dtype=np.uint32)

    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f1:
        np.save(f1.name, tokens)
        data_path = f1.name

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f2:
        f2.write('{"corpus_id": "test", "version": "abc123", "tokenizer_mode": "byte", "total_tokens": 5, "vocab_size": 256, "dtype": "uint32", "shape": [5], "created_at": ""}')
        metadata_path = f2.name

    stream = TokenStream(data_path, metadata_path)
    loaded = stream.load()

    assert np.array_equal(loaded, tokens)
    assert stream.metadata.total_tokens == 5

    stream.close()


def test_memmap_dataset():
    """Test memory-mapped dataset."""
    tokens = np.array(list(range(100)), dtype=np.uint32)

    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f1:
        np.save(f1.name, tokens)
        data_path = f1.name

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f2:
        f2.write('{"corpus_id": "test", "version": "abc123", "tokenizer_mode": "byte", "total_tokens": 100, "vocab_size": 256, "dtype": "uint32", "shape": [100], "created_at": ""}')
        metadata_path = f2.name

    stream = TokenStream(data_path, metadata_path)
    dataset = MemmapDataset(stream, seq_len=10, stride=5)

    assert len(dataset) > 0

    first = dataset[0]
    assert "input_ids" in first
    assert "target_ids" in first
    assert len(first["input_ids"]) == 10

    stream.close()


def test_prepare_token_stream():
    """Test token stream preparation from corpus."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("hello world\n")
        f.flush()
        file_path = f.name

    manifest = CorpusManifest(
        corpus_id="test",
        version="abc123",
        created_at="",
        files=[CorpusFile(path=file_path, sha256="", size_bytes=12, modified_time="")],
        total_size_bytes=12,
        normalization_config={"lowercase": False, "normalize_whitespace": True, "strip_control_chars": True},
    )

    tokenizer = SemanticTokenizer(mode="byte")

    with tempfile.TemporaryDirectory() as tmpdir:
        stream = prepare_token_stream(manifest, tokenizer, tmpdir, split="train", split_ratio=0.9)

        assert stream.metadata.total_tokens > 0
        assert stream.metadata.tokenizer_mode == "byte"

        stream.close()
