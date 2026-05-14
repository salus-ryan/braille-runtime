"""
Semantic tokenizer with three modes: byte, braille_cell, and symbol.

- byte: UTF-8 bytes as integers 0-255
- braille_cell: Unicode Braille U+2800-U+28FF as integers 0-255
- symbol: Custom vocabulary from JSON with special tokens
"""

import json


class SemanticTokenizer:
    """Tokenizer supporting byte, braille_cell, and symbol modes."""

    BRAILLE_START = 0x2800  # U+2800

    def __init__(self, mode: str = "braille_cell", vocab_path: str | None = None, use_special_tokens: bool = False):
        """
        Initialize tokenizer.

        Args:
            mode: One of "byte", "braille_cell", or "symbol"
            vocab_path: Path to JSON vocab file (required for symbol mode)
            use_special_tokens: If True, reserve special tokens (BOS, EOS, PAD) for byte/braille_cell modes
        """
        self.mode = mode
        self.use_special_tokens = use_special_tokens

        if mode == "byte":
            if use_special_tokens:
                self.vocab_size = 259  # 256 bytes + BOS + EOS + PAD
                self.special_tokens = {
                    "<pad>": 256,
                    "<bos>": 257,
                    "<eos>": 258,
                }
            else:
                self.vocab_size = 256
                self.special_tokens = {}
            self.vocab = None

        elif mode == "braille_cell":
            if use_special_tokens:
                self.vocab_size = 259  # 256 bytes + BOS + EOS + PAD
                self.special_tokens = {
                    "<pad>": 256,
                    "<bos>": 257,
                    "<eos>": 258,
                }
            else:
                self.vocab_size = 256
                self.special_tokens = {}
            self.vocab = None

        elif mode == "symbol":
            if vocab_path is None:
                raise ValueError("vocab_path required for symbol mode")
            with open(vocab_path, "r", encoding="utf-8") as f:
                self.vocab = json.load(f)

            # Validate required special tokens
            required = {"<pad>", "<bos>", "<eos>", "<unk>"}
            if not required.issubset(set(self.vocab.keys())):
                missing = required - set(self.vocab.keys())
                raise ValueError(f"Missing required special tokens: {missing}")

            # Build reverse vocab
            self.id_to_token = {v: k for k, v in self.vocab.items()}
            self.vocab_size = len(self.vocab)
            self.special_tokens = {
                "<pad>": self.vocab["<pad>"],
                "<bos>": self.vocab["<bos>"],
                "<eos>": self.vocab["<eos>"],
                "<unk>": self.vocab["<unk>"],
            }

        else:
            raise ValueError(f"Unknown mode: {mode}")

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """
        Encode text to token IDs.

        Args:
            text: Input text
            add_bos: Add beginning-of-sequence token
            add_eos: Add end-of-sequence token

        Returns:
            List of token IDs
        """
        if self.mode == "byte":
            if add_bos or add_eos and not self.use_special_tokens:
                raise NotImplementedError("BOS/EOS not supported without use_special_tokens=True")
            ids = [b for b in text.encode("utf-8")]
            if add_bos and self.use_special_tokens:
                ids = [self.special_tokens["<bos>"]] + ids
            if add_eos and self.use_special_tokens:
                ids = ids + [self.special_tokens["<eos>"]]
            return ids

        elif self.mode == "braille_cell":
            if add_bos or add_eos and not self.use_special_tokens:
                raise NotImplementedError("BOS/EOS not supported without use_special_tokens=True")
            # braille_cell mode treats token IDs as raw bytes from UTF-8 encoding
            ids = [b for b in text.encode("utf-8")]
            if add_bos and self.use_special_tokens:
                ids = [self.special_tokens["<bos>"]] + ids
            if add_eos and self.use_special_tokens:
                ids = ids + [self.special_tokens["<eos>"]]
            return ids

        elif self.mode == "symbol":
            tokens = text.split()
            ids = []
            for token in tokens:
                if token in self.vocab:
                    ids.append(self.vocab[token])
                else:
                    ids.append(self.special_tokens["<unk>"])

            if add_bos:
                ids.insert(0, self.special_tokens["<bos>"])
            if add_eos:
                ids.append(self.special_tokens["<eos>"])

            return ids

        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """
        Decode token IDs to text.

        Args:
            ids: List of token IDs
            skip_special: Skip special tokens during decoding

        Returns:
            Decoded text
        """
        if self.mode == "byte":
            # Filter out special tokens if skip_special is True
            if skip_special and self.use_special_tokens:
                ids = [id_ for id_ in ids if id_ < 256]
            try:
                return bytes(ids).decode("utf-8")
            except UnicodeDecodeError:
                # Return partial decode for invalid sequences
                return bytes(ids).decode("utf-8", errors="replace")

        elif self.mode == "braille_cell":
            # Filter out special tokens if skip_special is True
            if skip_special and self.use_special_tokens:
                ids = [id_ for id_ in ids if id_ < 256]
            # braille_cell mode treats token IDs as raw bytes, decoded as UTF-8
            try:
                return bytes(ids).decode("utf-8")
            except UnicodeDecodeError:
                return bytes(ids).decode("utf-8", errors="replace")

        elif self.mode == "symbol":
            tokens = []
            for id_ in ids:
                if id_ in self.id_to_token:
                    token = self.id_to_token[id_]
                    if skip_special and token in self.special_tokens:
                        continue
                    tokens.append(token)
            return " ".join(tokens)

        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    @property
    def vocab_size(self) -> int:
        """Return vocabulary size."""
        return self._vocab_size

    @vocab_size.setter
    def vocab_size(self, value: int):
        self._vocab_size = value
