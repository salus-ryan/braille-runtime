"""
Tiny causal decoder-only transformer.

Components:
- RMSNorm
- Multi-head causal self-attention
- Rotary position embeddings (optional, default off)
- MLP block
- Residual connections
- Final lm_head
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from .cache import SemanticKVCache


@dataclass
class ModelConfig:
    """Configuration for SemanticTransformer."""

    vocab_size: int = 256
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 512
    max_seq_len: int = 512
    dropout: float = 0.0
    embedding_mode: str = "structured_braille"
    use_rope: bool = False


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMS normalization."""
        norm = x.pow(2).mean(dim=-1, keepdim=True).sqrt() + self.eps
        return x / norm * self.weight


class RotaryPositionalEmbedding(nn.Module):
    """Rotary position embeddings (RoPE)."""

    def __init__(self, d_model: int, max_seq_len: int = 512):
        super().__init__()
        self.d_model = d_model

        # Create inverse frequency tensor
        inv_freq = 1.0 / (10000 ** (torch.arange(0, d_model, 2).float() / d_model))
        self.register_buffer("inv_freq", inv_freq)

        # Create position tensor
        position = torch.arange(max_seq_len).float()
        self.register_buffer("position", position)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Get rotary embeddings for sequence length."""
        inv_freq = self.inv_freq
        position = self.position[:seq_len]

        # Compute freqs
        freqs = torch.outer(position, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the dimensions for RoPE."""
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key."""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class MultiHeadAttention(nn.Module):
    """Multi-head causal self-attention."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        assert self.head_dim * self.n_heads == self.d_model

        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        self.dropout = nn.Dropout(config.dropout)

        if config.use_rope:
            self.rope = RotaryPositionalEmbedding(self.head_dim, config.max_seq_len)
        else:
            self.rope = None

    def forward(
        self,
        x: torch.Tensor,
        cache: "SemanticKVCache | None" = None,
        layer_idx: int = 0,
        position: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input of shape (batch, seq_len, d_model)
            cache: KV cache
            layer_idx: Layer index for cache
            position: Starting position for this forward pass

        Returns:
            output: (batch, seq_len, d_model)
            keys: (batch, n_heads, seq_len, head_dim)
            values: (batch, n_heads, seq_len, head_dim)
        """
        batch_size, seq_len, _ = x.shape

        # Project to Q, K, V
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE if enabled
        if self.rope is not None:
            cos_sin = self.rope(position + seq_len, x.device)
            cos, sin = cos_sin.chunk(2, dim=-1)
            cos, sin = cos[position : position + seq_len], sin[position : position + seq_len]
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # Concatenate with cache if provided
        if cache is not None:
            cache_k, cache_v = cache.get(layer_idx)
            if cache_k is not None:
                k = torch.cat([cache_k, k], dim=2)
                v = torch.cat([cache_v, v], dim=2)

        # Causal attention mask
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Apply causal mask
        if cache is None:
            attn.masked_fill_(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        else:
            # Only mask new tokens
            cache_len = cache.length(layer_idx)
            causal_mask_new = torch.triu(
                torch.ones(seq_len, cache_len + seq_len, device=x.device), diagonal=cache_len + 1
            ).bool()
            attn.masked_fill_(causal_mask_new.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        out = self.out_proj(out)

        return out, k, v


class MLP(nn.Module):
    """Feed-forward MLP block."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, config.d_ff)
        self.fc2 = nn.Linear(config.d_ff, config.d_model)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer decoder block."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn = MultiHeadAttention(config)
        self.mlp = MLP(config)
        self.norm1 = RMSNorm(config.d_model)
        self.norm2 = RMSNorm(config.d_model)

    def forward(
        self,
        x: torch.Tensor,
        cache: "SemanticKVCache | None" = None,
        layer_idx: int = 0,
        position: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Returns:
            output: (batch, seq_len, d_model)
            keys: (batch, n_heads, total_seq_len, head_dim)
            values: (batch, n_heads, total_seq_len, head_dim)
        """
        # Pre-norm attention
        norm_x = self.norm1(x)
        attn_out, keys, values = self.attn(norm_x, cache, layer_idx, position)
        x = x + attn_out

        # Pre-norm MLP
        norm_x = self.norm2(x)
        mlp_out = self.mlp(norm_x)
        x = x + mlp_out

        return x, keys, values


class SemanticTransformer(nn.Module):
    """Tiny causal decoder-only transformer."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        from .embeddings import SemanticEmbedding

        self.embeddings = SemanticEmbedding(config.vocab_size, config.d_model, config.embedding_mode)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: "SemanticKVCache | None" = None,  # type: ignore[name-defined]
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, "SemanticKVCache | None"]:  # type: ignore[name-defined]
        """
        Forward pass.

        Args:
            input_ids: Token IDs of shape (batch, seq_len)
            cache: KV cache for generation
            use_cache: Whether to use/update cache

        Returns:
            logits: (batch, seq_len, vocab_size)
            cache: Updated KV cache (if use_cache=True)
        """
        batch_size, seq_len = input_ids.shape

        # Get embeddings
        x = self.embeddings(input_ids)
        x = self.dropout(x)

        # If using cache, determine starting position
        if cache is not None and use_cache:
            position = cache.length(0)
        else:
            position = 0
            cache = None

        # Create new cache if needed
        if use_cache and cache is None:
            from .cache import SemanticKVCache

            cache = SemanticKVCache(self.config.n_layers)

        # Pass through transformer layers
        for layer_idx, layer in enumerate(self.layers):
            x, keys, values = layer(x, cache, layer_idx, position)

            # Update cache if using
            if use_cache and cache is not None:
                # Generate metadata for each token position
                metadata = []
                for i in range(seq_len):
                    token_id = input_ids[0, i].item() if batch_size == 1 else input_ids[0, i].item()
                    metadata.append(
                        {
                            "token_id": int(token_id),
                            "position": int(position + i),
                            "mode": self.config.embedding_mode,
                            "semantic_tags": [],
                        }
                    )
                cache.append(layer_idx, keys, values, metadata)

        # Final norm and projection
        x = self.norm(x)
        logits = self.lm_head(x)

        return logits, cache
