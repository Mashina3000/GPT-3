"""Validate, deduplicate and split instruction/dialogue JSONL data."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

ALLOWED_ROLES = {"system", "user", "assistant"}


def validate_messages(record: dict) -> list[dict] | None:
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    clean = []
    previous_role = None
    for message in messages:
        if not isinstance(message, dict):
            return None
        role = message.get("role")
        content = message.get("content")
        if role not in ALLOWED_ROLES or not isinstance(content, str) or not content.strip():
            return None
        if role == previous_role and role != "system":
            return None
        clean.append({"role": role, "content": content.strip()})
        previous_role = role
    if not any(message["role"] == "assistant" for message in clean):
        return None
    return clean


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/dialogue/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/dialogue/clean"))
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0.01 <= args.validation_fraction <= 0.3:
        parser.error("validation fraction must be between 0.01 and 0.3")
    files = [args.input] if args.input.is_file() else sorted(args.input.rglob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No JSONL dialogue files found in {args.input}")

    records = []
    seen = set()
    rejected = 0
    duplicates = 0
    for path in files:
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    rejected += 1
                    continue
                language = str(raw.get("language", "ru")).lower()
                if language not in {"ru", "ru-ru", "russian"}:
                    rejected += 1
                    continue
                messages = validate_messages(raw)
                if messages is None:
                    rejected += 1
                    continue
                canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True)
                digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
                if digest in seen:
                    duplicates += 1
                    continue
                seen.add(digest)
                records.append({"messages": messages, "language": language, "source": raw.get("source", path.name)})

    if len(records) < 2:
        raise ValueError("At least two valid unique dialogues are required for train/validation")
    random.Random(args.seed).shuffle(records)
    val_count = max(1, round(len(records) * args.validation_fraction))
    validation = records[:val_count]
    training = records[val_count:]
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, subset in (("train.jsonl", training), ("val.jsonl", validation)):
        with (args.output / filename).open("w", encoding="utf-8") as destination:
            for item in subset:
                destination.write(json.dumps(item, ensure_ascii=False) + "\n")
    metadata = {
        "train_dialogues": len(training),
        "validation_dialogues": len(validation),
        "rejected_records": rejected,
        "duplicate_records": duplicates,
        "seed": args.seed,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Dialogues: train={len(training):,}, validation={len(validation):,}; rejected={rejected:,}")
    print(f"Saved clean splits to {args.output.resolve()}")


if __name__ == "__main__":
    main()
