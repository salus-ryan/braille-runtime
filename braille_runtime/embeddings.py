"""
Structured Braille embeddings with two modes: lookup and structured_braille.

structured_braille mode decomposes 8-dot Braille cells into:
- token lookup embedding
- 8 dot embeddings (one per possible dot position)
- 4 row embeddings (one per row)
- 2 column embeddings (one per column)
- 9 popcount embeddings (one per possible number of active dots 0-8)

All components are combined by addition to produce the final d_model vector.

Dot feature order (standard 8-dot Braille numbering):
  bit 0 -> dot 1 (top-left)
  bit 1 -> dot 2 (upper-middle-left)
  bit 2 -> dot 3 (lower-middle-left)
  bit 3 -> dot 4 (top-right)
  bit 4 -> dot 5 (upper-middle-right)
  bit 5 -> dot 6 (lower-middle-right)
  bit 6 -> dot 7 (bottom-left)
  bit 7 -> dot 8 (bottom-right)

Rows:
  row 0: dots 1, 4
  row 1: dots 2, 5
  row 2: dots 3, 6
  row 3: dots 7, 8

Columns:
  col 0: dots 1, 2, 3, 7
  col 1: dots 4, 5, 6, 8
"""

import torch
import torch.nn as nn


class SemanticEmbedding(nn.Module):
    """Embedding layer supporting lookup and structured_braille modes."""

    def __init__(self, vocab_size: int, d_model: int, mode: str = "structured_braille"):
        """
        Initialize embedding layer.

        Args:
            vocab_size: Size of vocabulary
            d_model: Dimension of embeddings
            mode: One of "lookup" or "structured_braille"
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.mode = mode

        if mode == "lookup":
            self.token_lookup = nn.Embedding(vocab_size, d_model)

        elif mode == "structured_braille":
            self.token_lookup = nn.Embedding(vocab_size, d_model)
            # 8 dot embeddings (one per dot position)
            self.dot_embeddings = nn.Embedding(8, d_model)
            # 4 row embeddings
            self.row_embeddings = nn.Embedding(4, d_model)
            # 2 column embeddings
            self.col_embeddings = nn.Embedding(2, d_model)
            # 9 popcount embeddings (0-8 active dots)
            self.popcount_embeddings = nn.Embedding(9, d_model)
            # Optional LayerNorm for final embedding
            self.layer_norm = nn.LayerNorm(d_model)

        else:
            raise ValueError(f"Unknown mode: {mode}")

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            input_ids: Token IDs of shape (batch, seq_len) or (seq_len,)

        Returns:
            Embeddings of shape (batch, seq_len, d_model) or (seq_len, d_model)
        """
        if self.mode == "lookup":
            return self.token_lookup(input_ids)

        elif self.mode == "structured_braille":
            # Get token lookup embeddings
            token_emb = self.token_lookup(input_ids)

            # Get dot features for each token
            # For each token_id in 0-255, extract 8 binary dot features
            batch_shape = input_ids.shape
            input_ids_flat = input_ids.view(-1)

            # Extract dot features: dot_i_active = (token_id >> bit_index) & 1
            dot_features = []
            for bit_idx in range(8):
                dot_active = (input_ids_flat >> bit_idx) & 1
                dot_features.append(dot_active)

            dot_features = torch.stack(dot_features, dim=1)  # (N, 8)

            # Sum active dot embeddings
            dot_emb = self.dot_embeddings.weight  # (8, d_model)
            # Multiply each dot embedding by its activation and sum
            dot_contributions = torch.matmul(
                dot_features.float(), dot_emb
            )  # (N, d_model)

            # Row embeddings
            # row 0: dots 1, 4 (bits 0, 3)
            # row 1: dots 2, 5 (bits 1, 4)
            # row 2: dots 3, 6 (bits 2, 5)
            # row 3: dots 7, 8 (bits 6, 7)
            row_active = torch.zeros((input_ids_flat.shape[0], 4), device=input_ids.device)
            row_active[:, 0] = (dot_features[:, 0] | dot_features[:, 3]).float()
            row_active[:, 1] = (dot_features[:, 1] | dot_features[:, 4]).float()
            row_active[:, 2] = (dot_features[:, 2] | dot_features[:, 5]).float()
            row_active[:, 3] = (dot_features[:, 6] | dot_features[:, 7]).float()

            row_emb = self.row_embeddings.weight  # (4, d_model)
            row_contributions = torch.matmul(row_active, row_emb)  # (N, d_model)

            # Column embeddings
            # col 0: dots 1, 2, 3, 7 (bits 0, 1, 2, 6)
            # col 1: dots 4, 5, 6, 8 (bits 3, 4, 5, 7)
            col_active = torch.zeros((input_ids_flat.shape[0], 2), device=input_ids.device)
            col_active[:, 0] = (
                dot_features[:, 0] | dot_features[:, 1] | dot_features[:, 2] | dot_features[:, 6]
            ).float()
            col_active[:, 1] = (
                dot_features[:, 3] | dot_features[:, 4] | dot_features[:, 5] | dot_features[:, 7]
            ).float()

            col_emb = self.col_embeddings.weight  # (2, d_model)
            col_contributions = torch.matmul(col_active, col_emb)  # (N, d_model)

            # Popcount (number of active dots)
            popcount = dot_features.sum(dim=1).long()  # (N,), values 0-8
            popcount_emb = self.popcount_embeddings(popcount)  # (N, d_model)

            # Combine all components by addition
            final_emb = (
                token_emb.view(-1, self.d_model)
                + dot_contributions
                + row_contributions
                + col_contributions
                + popcount_emb
            )

            # Apply LayerNorm
            final_emb = self.layer_norm(final_emb)

            # Reshape back to original batch shape
            return final_emb.view(*batch_shape, self.d_model)

        else:
            raise ValueError(f"Unknown mode: {self.mode}")
