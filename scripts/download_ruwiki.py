"""Download a size-limited Russian Wikipedia text corpus safely."""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/atBuba/ruwiki-dataset/resolve/main/ruwiki_full.txt?download=true"
DELIMITER = b"<|endoftext|>"


def last_complete_document_end(path: Path, chunk_size: int = 1024 * 1024) -> int:
    """Return the byte offset just after the last complete document delimiter."""
    overlap = b""
    last_end = 0
    absolute = 0
    with path.open("rb") as source:
        while chunk := source.read(chunk_size):
            data = overlap + chunk
            search_from = 0
            while True:
                index = data.find(DELIMITER, search_from)
                if index < 0:
                    break
                last_end = absolute - len(overlap) + index + len(DELIMITER)
                search_from = index + len(DELIMITER)
            absolute += len(chunk)
            overlap = data[-(len(DELIMITER) - 1):]
    return last_end


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/ruwiki_full.txt"))
    parser.add_argument("--confirm-large-download", action="store_true")
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=None,
        help="Hard upper limit in bytes; truncation keeps only complete <|endoftext|>-terminated documents.",
    )
    args = parser.parse_args()
    if not args.confirm_large_download:
        parser.error(
            "This corpus download is several GB. Review data/SOURCES.md and rerun "
            "with --confirm-large-download when you have enough storage."
        )
    if args.max_bytes is not None and args.max_bytes < 1024 * 1024:
        parser.error("--max-bytes must be at least 1 MiB")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "NEXUS-RU/0.4 dataset-preparation"})
    temporary = args.output.with_suffix(args.output.suffix + ".part")
    downloaded = 0
    truncated = False
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as destination:
            while True:
                remaining = None if args.max_bytes is None else args.max_bytes - downloaded
                if remaining is not None and remaining <= 0:
                    truncated = True
                    break
                chunk = response.read(1024 * 1024 if remaining is None else min(1024 * 1024, remaining))
                if not chunk:
                    break
                destination.write(chunk)
                downloaded += len(chunk)
            destination.flush()

        if truncated:
            safe_end = last_complete_document_end(temporary)
            if safe_end == 0:
                raise RuntimeError(
                    "The size limit was reached before a complete document delimiter. "
                    "Increase --max-bytes and retry."
                )
            with temporary.open("r+b") as destination:
                destination.truncate(safe_end)
            downloaded = safe_end

        if downloaded == 0:
            raise RuntimeError("The server returned an empty corpus.")
        temporary.replace(args.output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    print(f"Downloaded {downloaded:,} bytes ({downloaded / (1024**3):.2f} GiB) to {args.output.resolve()}")
    if truncated:
        print("The size cap was reached; the file ends at the last complete document.")
    print("Keep this data outside Git; see data/SOURCES.md for license obligations.")


if __name__ == "__main__":
    main()
