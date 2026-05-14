"""
Explicit and inspectable KV cache for semantic generation.

Each layer stores:
- keys: (batch, heads, time, head_dim)
- values: (batch, heads, time, head_dim)
- metadata per token position

Metadata includes:
- token_id: int
- position: int
- mode: str
- semantic_tags: list[str]
"""

from typing import Any

import torch


class SemanticKVCache:
    """Explicit KV cache with per-token metadata."""

    def __init__(self, n_layers: int):
        """
        Initialize KV cache.

        Args:
            n_layers: Number of transformer layers
        """
        self.n_layers = n_layers
        self.keys: list[torch.Tensor | None] = [None] * n_layers
        self.values: list[torch.Tensor | None] = [None] * n_layers
        self.metadata: list[list[dict]] = [[] for _ in range(n_layers)]

    def append(
        self,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        metadata: list[dict] | None = None,
    ) -> None:
        """
        Append keys and values to cache for a layer.

        Args:
            layer_idx: Layer index
            keys: Keys tensor of shape (batch, heads, time, head_dim)
            values: Values tensor of shape (batch, heads, time, head_dim)
            metadata: List of metadata dicts, one per token position
        """
        if layer_idx < 0 or layer_idx >= self.n_layers:
            raise IndexError(f"layer_idx {layer_idx} out of range for {self.n_layers} layers")

        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = keys
            self.values[layer_idx] = values
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], keys], dim=2)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], values], dim=2)

        if metadata is not None:
            self.metadata[layer_idx].extend(metadata)

    def get(self, layer_idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """
        Get keys and values for a layer.

        Args:
            layer_idx: Layer index

        Returns:
            Tuple of (keys, values) or (None, None) if layer is empty
        """
        if layer_idx < 0 or layer_idx >= self.n_layers:
            raise IndexError(f"layer_idx {layer_idx} out of range for {self.n_layers} layers")

        return self.keys[layer_idx], self.values[layer_idx]

    def clear(self) -> None:
        """Clear all cached data."""
        self.keys = [None] * self.n_layers
        self.values = [None] * self.n_layers
        self.metadata = [[] for _ in range(self.n_layers)]

    def length(self, layer_idx: int = 0) -> int:
        """
        Get current cache length for a layer.

        Args:
            layer_idx: Layer index

        Returns:
            Number of cached tokens
        """
        if layer_idx < 0 or layer_idx >= self.n_layers:
            raise IndexError(f"layer_idx {layer_idx} out of range for {self.n_layers} layers")

        if self.keys[layer_idx] is None:
            return 0
        return self.keys[layer_idx].shape[2]

    def summary(self) -> dict[str, Any]:
        """
        Get cache summary.

        Returns:
            Dictionary with cache statistics and metadata
        """
        summary = {
            "n_layers": self.n_layers,
            "layer_lengths": [self.length(i) for i in range(self.n_layers)],
            "total_tokens": sum(self.length(i) for i in range(self.n_layers)),
            "metadata": self.metadata,
        }

        # Add memory estimate if tensors exist
        if any(k is not None for k in self.keys):
            key_memory = sum(k.numel() * k.element_size() for k in self.keys if k is not None)
            value_memory = sum(v.numel() * v.element_size() for v in self.values if v is not None)
            summary["memory_bytes"] = key_memory + value_memory
            summary["memory_mb"] = (key_memory + value_memory) / (1024 * 1024)

        return summary
