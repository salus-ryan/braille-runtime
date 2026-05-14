"""
Tests for corpus registration and manifest system.
"""

import tempfile

from braille_runtime.corpus import CorpusRegistry, normalize_text


def test_corpus_registration():
    """Test corpus registration with SHA-256 versioning."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("hello world\n")
        f.flush()
        file_path = f.name

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        registry_path = f.name

    registry = CorpusRegistry(registry_path)
    manifest = registry.register_corpus(
        corpus_id="test_corpus",
        file_paths=[file_path],
        normalization_config={"lowercase": False, "normalize_whitespace": True, "strip_control_chars": True},
    )

    assert manifest.corpus_id == "test_corpus"
    assert len(manifest.files) == 1
    assert manifest.total_size_bytes > 0
    assert manifest.version is not None

    # Test retrieval
    retrieved = registry.get_manifest("test_corpus")
    assert retrieved is not None
    assert retrieved.corpus_id == manifest.corpus_id
    assert retrieved.version == manifest.version


def test_text_normalization_determinism():
    """Test that text normalization is deterministic."""
    text = "  hello   world  \n  test  "
    config = {"lowercase": False, "normalize_whitespace": True, "strip_control_chars": True}

    normalized1 = normalize_text(text, config)
    normalized2 = normalize_text(text, config)

    assert normalized1 == normalized2


def test_text_normalization_whitespace():
    """Test whitespace normalization."""
    text = "hello   world\n  test"
    config = {"lowercase": False, "normalize_whitespace": True, "strip_control_chars": True}

    normalized = normalize_text(text, config)

    assert "  " not in normalized  # No double spaces
    assert "\n" in normalized  # Newlines preserved


def test_corpus_versioning():
    """Test that different file contents produce different versions."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f1:
        f1.write("hello world\n")
        f1.flush()
        file1 = f1.name

    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f2:
        f2.write("hello universe\n")
        f2.flush()
        file2 = f2.name

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        registry_path = f.name

    registry = CorpusRegistry(registry_path)

    manifest1 = registry.register_corpus("test", [file1])
    manifest2 = registry.register_corpus("test", [file2])

    assert manifest1.version != manifest2.version
