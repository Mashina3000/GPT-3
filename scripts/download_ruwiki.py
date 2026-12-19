"""Download a bounded, document-aligned prefix of the Russian Wikipedia corpus."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/atBuba/ruwiki-dataset/resolve/main/ruwiki_full.txt?download=true"
DELIMITER = b"<|endoftext|>"
GIB = 1024 ** 3


def download_limited(url: str, destination: Path, max_bytes: int) -> tuple[int, bool]:
    """Stream at most max_bytes and, if capped, trim to the last full document."""
    request = urllib.request.Request(
        url, headers={"User-Agent": "NEXUS-RU/0.4 bounded-dataset-download"}
    )
    temporary = destination.with_suffix(destination.suffix + ".part")
    total = 0
    last_boundary = 0
    tail = b""
    capped = False
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as out:
            while total < max_bytes:
                chunk = response.read(min(1024 * 1024, max_bytes - total))
                if not chunk:
                    break
                scan = tail + chunk
                offset = total - len(tail)
                pos = 0
                while True:
                    found = scan.find(DELIMITER, pos)
                    if found < 0:
                        break
                    last_boundary = offset + found + len(DELIMITER)
                    pos = found + len(DELIMITER)
                out.write(chunk)
                total += len(chunk)
                tail = scan[-(len(DELIMITER) - 1):]
            else:
                capped = True

        if capped:
            if last_boundary <= 0:
                raise RuntimeError(
                    "The download limit was reached before a complete document delimiter. "
                    "Increase --max-gib or use a different corpus."
                )
            with temporary.open("r+b") as out:
                out.truncate(last_boundary)
        if temporary.stat().st_size == 0:
            raise RuntimeError("The corpus download was empty.")
        temporary.replace(destination)
        return destination.stat().st_size, capped
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/ruwiki_sample.txt"))
    parser.add_argument("--max-gib", type=float, default=6.0,
                        help="Hard download limit in GiB; default: 6")
    parser.add_argument("--confirm-download", action="store_true")
    args = parser.parse_args()

    if not args.confirm_download:
        parser.error("Review data/SOURCES.md, then rerun with --confirm-download.")
    if not 0.25 <= args.max_gib <= 8.0:
        parser.error("--max-gib must be between 0.25 and 8.0")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    size, capped = download_limited(URL, args.output, int(args.max_gib * GIB))
    print(f"Saved {size / GIB:.2f} GiB to {args.output.resolve()}")
    print("Download stopped at the configured limit." if capped else "Source download completed.")
    print("Only complete <|endoftext|>-terminated documents are retained.")
    print("Keep this corpus outside Git; see data/SOURCES.md for license obligations.")


if __name__ == "__main__":
    main()
