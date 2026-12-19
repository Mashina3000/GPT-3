"""Tokenize dialogue JSONL into fixed-size assistant-loss-only training windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nexus_ru.tokenizer import load_tokenizer


def pack_split(source: Path, tokenizer, destination: Path, block_size: int, stride: int) -> int:
    ids_path = destination.with_name(destination.stem + "_ids.bin")
    mask_path = destination.with_name(destination.stem + "_mask.bin")
    count = 0
    sequence_length = block_size + 1
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("r", encoding="utf-8") as stream, ids_path.open("wb") as ids_out, mask_path.open("wb") as mask_out:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            tokens: list[int] = []
            loss_mask: list[int] = []
            for message in record["messages"]:
                role = message["role"]
                header = tokenizer.encode(f"\n### {role}:\n")
                content = tokenizer.encode(message["content"])
                ending = tokenizer.encode("\n")
                tokens.extend(header)
                loss_mask.extend([0] * len(header))
                tokens.extend(content)
                loss_mask.extend([1 if role == "assistant" else 0] * len(content))
                tokens.extend(ending)
                loss_mask.extend([1 if role == "assistant" else 0] * len(ending))
            separator = tokenizer.encode("\n")
            tokens.extend(separator)
            loss_mask.extend([0] * len(separator))

            if len(tokens) < 2:
                continue
            starts = list(range(0, max(1, len(tokens) - 1), stride))
            for start in starts:
                row = tokens[start : start + sequence_length]
                row_mask = loss_mask[start : start + sequence_length]
                if len(row) < 2 or not any(row_mask[1:]):
                    continue
                pad = sequence_length - len(row)
                if pad > 0:
                    row.extend([0] * pad)
                    row_mask.extend([0] * pad)
                np.asarray(row, dtype="<u2").tofile(ids_out)
                np.asarray(row_mask, dtype="u1").tofile(mask_out)
                count += 1
    if count == 0:
        raise ValueError(f"No assistant-target windows were produced from {source}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/dialogue/clean"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/processed/tokenizer.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/dialogue/processed"))
    parser.add_argument("--block-size", type=int, default=1024)
    args = parser.parse_args()
    if args.block_size < 8:
        parser.error("block-size must be at least 8")
    tokenizer = load_tokenizer(args.tokenizer)
    stride = max(1, args.block_size // 2)
    results = {}
    for split in ("train", "val"):
        source = args.input_dir / f"{split}.jsonl"
        if not source.is_file():
            raise FileNotFoundError(source)
        count = pack_split(
            source,
            tokenizer,
            args.output_dir / f"{split}.unused",
            args.block_size,
            stride,
        )
        results[split] = count
    metadata = {
        "block_size": args.block_size,
        "sequence_length": args.block_size + 1,
        "vocab_size": tokenizer.vocab_size,
        "train_windows": results["train"],
        "validation_windows": results["val"],
        "loss_mask": "assistant message tokens only",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "dataset.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Packed SFT windows: train={results['train']:,}, val={results['val']:,}")
    print(f"Saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
