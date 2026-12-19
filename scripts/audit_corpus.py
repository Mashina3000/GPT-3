"""Create a lightweight quality/provenance report for UTF-8 text corpora."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

WORD_RE = re.compile(r"\b[\w-]+\b", re.UNICODE)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_file(path: Path) -> dict:
    chars = words = cyrillic = replacement = blank_lines = line_count = 0
    sample_line_hashes: set[str] = set()
    repeated_sample_lines = 0
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line_count += 1
            chars += len(line)
            words += len(WORD_RE.findall(line))
            cyrillic += sum("\u0400" <= char <= "\u052f" for char in line)
            replacement += line.count("\ufffd")
            stripped = line.strip()
            if not stripped:
                blank_lines += 1
            elif len(sample_line_hashes) < 200_000:
                key = hashlib.sha1(stripped.encode("utf-8")).hexdigest()
                if key in sample_line_hashes:
                    repeated_sample_lines += 1
                sample_line_hashes.add(key)
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "characters": chars,
        "words": words,
        "cyrillic_ratio": round(cyrillic / max(chars, 1), 4),
        "replacement_characters": replacement,
        "lines": line_count,
        "blank_lines": blank_lines,
        "repeated_nonempty_lines_in_first_200k": repeated_sample_lines,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/corpus_audit.json"))
    args = parser.parse_args()
    files = [args.input] if args.input.is_file() else sorted(args.input.rglob("*.txt"))
    files = [path for path in files if path.is_file()]
    if not files:
        raise FileNotFoundError(f"No .txt files found in {args.input}")
    seen_hashes: set[str] = set()
    reports = []
    for path in files:
        report = audit_file(path)
        report["duplicate_file"] = report["sha256"] in seen_hashes
        seen_hashes.add(report["sha256"])
        reports.append(report)
    result = {
        "file_count": len(reports),
        "duplicate_file_count": sum(item["duplicate_file"] for item in reports),
        "total_bytes": sum(item["bytes"] for item in reports),
        "total_words": sum(item["words"] for item in reports),
        "files": reports,
        "note": "Automated statistics do not replace license, privacy, factual-quality or content review.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Audited {len(reports)} files; {result['total_words']:,} words")
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
