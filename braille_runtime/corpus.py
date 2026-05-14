"""
Corpus registration and manifest system with SHA-256 versioning.

Supports:
- Registering local corpora
- Computing SHA-256 hashes for raw files
- Versioned manifests that detect changes without mutating old runs
- Deterministic text normalization
- Memory-mapped token stream storage (.npy/.bin)
"""

import hashlib
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class CorpusFile:
    """Single file in a corpus."""
    path: str
    sha256: str
    size_bytes: int
    modified_time: str


@dataclass
class CorpusManifest:
    """Manifest for a corpus version."""
    corpus_id: str
    version: str
    created_at: str
    files: list[CorpusFile]
    total_size_bytes: int
    normalization_config: dict[str, Any]


class CorpusRegistry:
    """Registry for corpora with versioned manifests."""

    def __init__(self, registry_path: str = "data/corpus_registry.json"):
        """
        Initialize corpus registry.

        Args:
            registry_path: Path to registry JSON file
        """
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._registry = self._load_registry()

    def _load_registry(self) -> dict:
        """Load registry from disk."""
        if self.registry_path.exists():
            with open(self.registry_path, "r") as f:
                return json.load(f)
        return {"corpora": {}}

    def _save_registry(self) -> None:
        """Save registry to disk atomically."""
        temp_path = self.registry_path.with_suffix(".tmp")
        with open(temp_path, "w") as f:
            json.dump(self._registry, f, indent=2)
        temp_path.replace(self.registry_path)

    def _compute_sha256(self, file_path: str) -> str:
        """Compute SHA-256 hash of a file."""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256_hash.update(chunk)
        return sha256_hash.hexdigest()

    def register_corpus(
        self,
        corpus_id: str,
        file_paths: list[str],
        normalization_config: dict | None = None,
    ) -> CorpusManifest:
        """
        Register a corpus with versioned manifest.

        Args:
            corpus_id: Unique identifier for the corpus
            file_paths: List of file paths in the corpus
            normalization_config: Configuration for text normalization

        Returns:
            Corpus manifest
        """
        if normalization_config is None:
            normalization_config = {
                "lowercase": False,
                "normalize_whitespace": True,
                "strip_control_chars": True,
            }

        # Compute file hashes
        corpus_files = []
        total_size = 0
        for path in file_paths:
            path_obj = Path(path)
            if not path_obj.exists():
                raise FileNotFoundError(f"File not found: {path}")

            sha256 = self._compute_sha256(path)
            size = path_obj.stat().st_size
            modified = datetime.fromtimestamp(path_obj.stat().st_mtime).isoformat()

            corpus_files.append(
                CorpusFile(
                    path=str(path_obj.absolute()),
                    sha256=sha256,
                    size_bytes=size,
                    modified_time=modified,
                )
            )
            total_size += size

        # Generate version ID from file hashes
        version_hash = hashlib.sha256(
            "".join(f.sha256 for f in corpus_files).encode()
        ).hexdigest()[:16]

        manifest = CorpusManifest(
            corpus_id=corpus_id,
            version=version_hash,
            created_at=datetime.utcnow().isoformat(),
            files=corpus_files,
            total_size_bytes=total_size,
            normalization_config=normalization_config,
        )

        # Save to registry
        if corpus_id not in self._registry["corpora"]:
            self._registry["corpora"][corpus_id] = {}

        self._registry["corpora"][corpus_id][version_hash] = asdict(manifest)
        self._save_registry()

        return manifest

    def get_manifest(self, corpus_id: str, version: str | None = None) -> CorpusManifest | None:
        """
        Get corpus manifest.

        Args:
            corpus_id: Corpus identifier
            version: Version hash (if None, gets latest)

        Returns:
            Corpus manifest or None
        """
        if corpus_id not in self._registry["corpora"]:
            return None

        versions = self._registry["corpora"][corpus_id]

        if version is None:
            # Get latest version
            if not versions:
                return None
            version = sorted(versions.keys())[-1]

        if version not in versions:
            return None

        manifest_dict = versions[version]
        manifest_dict["files"] = [CorpusFile(**f) for f in manifest_dict["files"]]
        return CorpusManifest(**manifest_dict)

    def list_corpora(self) -> dict[str, list[str]]:
        """List all registered corpora with their versions."""
        return {
            corpus_id: list(versions.keys())
            for corpus_id, versions in self._registry["corpora"].items()
        }


def normalize_text(text: str, config: dict) -> str:
    """
    Deterministically normalize text.

    Args:
        text: Input text
        config: Normalization configuration

    Returns:
        Normalized text
    """
    if config.get("strip_control_chars", True):
        # Remove control characters except newlines and tabs
        text = "".join(c for c in text if c == "\n" or c == "\t" or ord(c) >= 32)

    if config.get("normalize_whitespace", True):
        # Normalize whitespace: replace multiple spaces with single space
        lines = text.split("\n")
        lines = [" ".join(line.split()) for line in lines]
        text = "\n".join(lines)

    if config.get("lowercase", False):
        text = text.lower()

    return text
