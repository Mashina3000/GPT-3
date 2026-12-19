"""Build an efficient byte-level BPE tokenizer and mmap-friendly token streams."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path

import numpy as np

from nexus_ru.tokenizer import ByteBPETokenizer, FastByteBPETokenizer


def collect_files(source: Path) -> list[Path]:
    if not source.exists():
        raise FileNotFoundError(f"Input path does not exist: {source}")
    files = [source] if source.is_file() else sorted(source.rglob("*.txt"))
    return [p for p in files if p.is_file() and p.suffix.lower() == ".txt"]


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deduplicate(files: list[Path]) -> list[Path]:
    seen: set[str] = set()
    unique: list[Path] = []
    for path in files:
        key = digest_file(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def split_single_file(path: Path, temporary_dir: Path, fraction: float) -> tuple[list[Path], list[Path]]:
    """Split a single newline-delimited corpus without loading it into RAM."""
    with path.open("r", encoding="utf-8-sig") as source:
        line_count = sum(1 for _ in source)
    if line_count < 2:
        raise ValueError(
            "A single-file corpus must contain at least two lines. "
            "For a large one-line corpus, shard it into documents first."
        )
    val_start = max(1, min(line_count - 1, int(line_count * (1.0 - fraction))))
    train_path = temporary_dir / "train_split.txt"
    val_path = temporary_dir / "val_split.txt"
    with path.open("r", encoding="utf-8-sig") as source, train_path.open(
        "w", encoding="utf-8"
    ) as train_out, val_path.open("w", encoding="utf-8") as val_out:
        for line_index, line in enumerate(source):
            (train_out if line_index < val_start else val_out).write(line)
    return [train_path], [val_path]


def split_files(files: list[Path], fraction: float, seed: int, temporary_dir: Path):
    if not files:
        raise ValueError("No .txt corpus files found")
    if len(files) == 1:
        return split_single_file(files[0], temporary_dir, fraction)
    ordered = list(files)
    random.Random(seed).shuffle(ordered)
    val_count = max(1, round(len(ordered) * fraction))
    val_count = min(val_count, len(ordered) - 1)
    return ordered[val_count:], ordered[:val_count]


def iter_text_chunks(path: Path, target_chars: int = 1_000_000):
    parts: list[str] = []
    size = 0
    with path.open("r", encoding="utf-8-sig", errors="strict") as source:
        for line in source:
            parts.append(line)
            size += len(line)
            if size >= target_chars:
                yield "".join(parts)
                parts.clear()
                size = 0
    if parts:
        yield "".join(parts)


def write_token_stream(files: list[Path], tokenizer, output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("wb") as destination:
        for path in files:
            for text in iter_text_chunks(path):
                tokens = tokenizer.encode(text)
                if tokens:
                    array = np.asarray(tokens, dtype="<u2")
                    array.tofile(destination)
                    count += int(array.size)
    if count == 0:
        raise ValueError(f"No tokens were produced for {output}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw"))
    parser.add_argument("--train-input", type=Path, default=None)
    parser.add_argument("--val-input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=("auto", "fast", "simple"), default="auto")
    args = parser.parse_args()

    if not 0.01 <= args.validation_fraction <= 0.4:
        parser.error("--validation-fraction must be between 0.01 and 0.4")
    if args.train_input is not None and args.val_input is None:
        parser.error("--train-input requires --val-input")

    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nexus-split-") as temp_name:
        temporary_dir = Path(temp_name)
        if args.train_input is not None:
            train_files = deduplicate(collect_files(args.train_input))
            val_files = deduplicate(collect_files(args.val_input))
            if not train_files or not val_files:
                raise ValueError("Both train-input and val-input must contain .txt files")
        else:
            all_files = deduplicate(collect_files(args.input))
            train_files, val_files = split_files(
                all_files, args.validation_fraction, args.seed, temporary_dir
            )

        backend = args.backend
        if backend == "auto":
            try:
                import tokenizers  # noqa: F401
                backend = "fast"
            except ImportError:
                total_bytes = sum(p.stat().st_size for p in train_files)
                if total_bytes > 20 * 1024 * 1024:
                    raise RuntimeError(
                        "The corpus is larger than 20 MB. Install the fast BPE engine: "
                        "pip install tokenizers, then rerun with --backend fast."
                    )
                backend = "simple"

        if backend == "fast":
            tokenizer = FastByteBPETokenizer.train_files(
                train_files,
                vocab_size=args.vocab_size,
                min_frequency=args.min_frequency,
            )
        else:
            texts = ["\n".join(iter_text_chunks(path)) for path in train_files]
            tokenizer = ByteBPETokenizer.train(
                "\n".join(texts),
                vocab_size=args.vocab_size,
                min_frequency=args.min_frequency,
            )

        tokenizer.save(args.output / "tokenizer.json")
        train_count = write_token_stream(train_files, tokenizer, args.output / "train.bin")
        val_count = write_token_stream(val_files, tokenizer, args.output / "val.bin")

    metadata = {
        "tokenizer_format": "tokenizers-bytelevel-bpe" if backend == "fast" else ByteBPETokenizer.FORMAT,
        "tokenizer_backend": backend,
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": train_count,
        "validation_tokens": val_count,
        "train_files": [p.name for p in train_files],
        "validation_files": [p.name for p in val_files],
        "storage_dtype": "little-endian uint16",
        "seed": args.seed,
    }
    (args.output / "dataset.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Tokenizer backend: {backend}; vocabulary: {tokenizer.vocab_size:,}")
    print(f"Training tokens: {train_count:,}; validation tokens: {val_count:,}")
    print(f"Saved prepared corpus to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
