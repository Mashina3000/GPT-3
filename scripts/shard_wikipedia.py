"""Split a large <|endoftext|>-separated Wikipedia text file into train/val shards."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

DELIMITER = b"<|endoftext|>"


def iter_documents(path: Path, chunk_size: int = 8 * 1024 * 1024):
    buffer = b""
    with path.open("rb") as source:
        while True:
            chunk = source.read(chunk_size)
            if not chunk:
                break
            buffer += chunk
            while True:
                boundary = buffer.find(DELIMITER)
                if boundary < 0:
                    break
                document = buffer[:boundary].strip()
                if document:
                    yield document
                buffer = buffer[boundary + len(DELIMITER):]
        if buffer.strip():
            yield buffer.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/ruwiki_full.txt"))
    parser.add_argument("--output", type=Path, default=Path("data/raw/wiki_shards"))
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--shards", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if not 0.01 <= args.validation_fraction <= 0.2 or args.shards < 1:
        parser.error("Use validation fraction 0.01..0.20 and at least one shard")

    train_dir = args.output / "train"
    val_dir = args.output / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    handles = {}
    counts = {"train_docs": 0, "val_docs": 0, "train_bytes": 0, "val_bytes": 0}
    try:
        for index, document in enumerate(iter_documents(args.input)):
            # Guarantee both splits even for tiny smoke-test corpora.
            if index == 0:
                is_val = False
            elif index == 1:
                is_val = True
            else:
                is_val = rng.random() < args.validation_fraction
            split = "val" if is_val else "train"
            shard = rng.randrange(max(1, args.shards // 4)) if is_val else rng.randrange(args.shards)
            key = (split, shard)
            if key not in handles:
                folder = val_dir if is_val else train_dir
                handles[key] = (folder / f"part-{shard:03d}.txt").open("ab")
            payload = document + b"\n<|endoftext|>\n\n"
            handles[key].write(payload)
            counts[f"{split}_docs"] += 1
            counts[f"{split}_bytes"] += len(payload)
    finally:
        for handle in handles.values():
            handle.close()

    if not counts["train_docs"] or not counts["val_docs"]:
        raise RuntimeError("Sharding produced an empty split; check the input delimiter")
    print(f"Documents: train={counts['train_docs']:,}, val={counts['val_docs']:,}")
    print(f"Bytes: train={counts['train_bytes']:,}, val={counts['val_bytes']:,}")
    print(f"Shards saved under {args.output.resolve()}")


if __name__ == "__main__":
    main()
