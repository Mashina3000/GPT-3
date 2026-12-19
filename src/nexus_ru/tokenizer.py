"""A small byte-level BPE tokenizer implemented without pretrained vocabularies."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


class ByteBPETokenizer:
    """BPE over UTF-8 bytes; every possible input byte is always representable.

    This deliberately simple implementation makes the tokenizer easy to inspect.
    Its training and encoding loops are not optimized for web-scale corpora.
    """

    FORMAT = "nexus-byte-bpe-v1"

    def __init__(self, merges: list[tuple[int, int]] | None = None) -> None:
        self.merges = list(merges or [])
        self._rebuild_pieces()

    def _rebuild_pieces(self) -> None:
        self.pieces: list[bytes] = [bytes([i]) for i in range(256)]
        for left, right in self.merges:
            if left >= len(self.pieces) or right >= len(self.pieces):
                raise ValueError("Invalid BPE merge: token reference is out of range")
            self.pieces.append(self.pieces[left] + self.pieces[right])

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int = 2048,
        min_frequency: int = 2,
    ) -> "ByteBPETokenizer":
        if not 256 <= vocab_size <= 65535:
            raise ValueError("vocab_size must be between 256 and 65535")
        if min_frequency < 2:
            raise ValueError("min_frequency must be at least 2")

        tokens = list(text.encode("utf-8"))
        merges: list[tuple[int, int]] = []
        while 256 + len(merges) < vocab_size and len(tokens) > 1:
            counts = Counter(zip(tokens, tokens[1:]))
            if not counts:
                break
            pair, frequency = counts.most_common(1)[0]
            if frequency < min_frequency:
                break

            new_id = 256 + len(merges)
            merged: list[int] = []
            index = 0
            while index < len(tokens):
                if index + 1 < len(tokens) and (tokens[index], tokens[index + 1]) == pair:
                    merged.append(new_id)
                    index += 2
                else:
                    merged.append(tokens[index])
                    index += 1
            tokens = merged
            merges.append((int(pair[0]), int(pair[1])))

        return cls(merges)

    def encode(self, text: str) -> list[int]:
        tokens = list(text.encode("utf-8"))
        for merge_index, pair in enumerate(self.merges):
            new_id = 256 + merge_index
            merged: list[int] = []
            index = 0
            while index < len(tokens):
                if index + 1 < len(tokens) and (tokens[index], tokens[index + 1]) == pair:
                    merged.append(new_id)
                    index += 2
                else:
                    merged.append(tokens[index])
                    index += 1
            tokens = merged
        return tokens

    def decode(self, token_ids: list[int]) -> str:
        raw = bytearray()
        for token_id in token_ids:
            token_id = int(token_id)
            if not 0 <= token_id < self.vocab_size:
                raise ValueError(f"Token ID {token_id} is outside vocabulary")
            raw.extend(self.pieces[token_id])
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": self.FORMAT,
            "merges": [[left, right] for left, right in self.merges],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != cls.FORMAT:
            raise ValueError("Unsupported tokenizer format")
        return cls([tuple(map(int, pair)) for pair in payload["merges"]])


class FastByteBPETokenizer:
    """Fast Rust-backed byte-level BPE tokenizer for multi-GB corpora.

    The tokenizer is trained from the project's own text files; no pretrained
    vocabulary or model weights are loaded.
    """

    def __init__(self, backend) -> None:
        self.backend = backend

    @property
    def vocab_size(self) -> int:
        return int(self.backend.get_vocab_size())

    @classmethod
    def train_files(
        cls,
        files: list[str | Path],
        *,
        vocab_size: int = 8192,
        min_frequency: int = 2,
    ) -> "FastByteBPETokenizer":
        try:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        except ImportError as exc:
            raise RuntimeError(
                "Fast BPE needs the 'tokenizers' package. Install it with: "
                "pip install tokenizers"
            ) from exc

        if not files:
            raise ValueError("At least one training text file is required")
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")

        byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend = Tokenizer(models.BPE(unk_token=None))
        backend.pre_tokenizer = byte_level
        backend.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=[],
            show_progress=True,
        )
        backend.train(files=[str(Path(p)) for p in files], trainer=trainer)
        return cls(backend)

    @classmethod
    def load(cls, path: str | Path) -> "FastByteBPETokenizer":
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "This tokenizer was saved by the fast BPE backend. "
                "Install it with: pip install tokenizers"
            ) from exc
        return cls(Tokenizer.from_file(str(path)))

    def encode(self, text: str) -> list[int]:
        return self.backend.encode(text).ids

    def decode(self, token_ids: list[int]) -> str:
        return self.backend.decode([int(i) for i in token_ids])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.backend.save(str(path), pretty=True)


def load_tokenizer(path: str | Path):
    """Load either the educational Python BPE or fast Rust BPE format."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") == ByteBPETokenizer.FORMAT:
        return ByteBPETokenizer.load(path)
    return FastByteBPETokenizer.load(path)
