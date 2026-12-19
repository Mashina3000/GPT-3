"""Download the community-prepared Russian Wikipedia text corpus."""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/atBuba/ruwiki-dataset/resolve/main/ruwiki_full.txt?download=true"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/ruwiki_full.txt"))
    parser.add_argument("--confirm-large-download", action="store_true")
    args = parser.parse_args()
    if not args.confirm_large_download:
        parser.error(
            "This corpus download is several GB. Review data/SOURCES.md and rerun "
            "with --confirm-large-download when you have enough storage."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "NEXUS-RU/0.3 dataset-preparation"})
    temporary = args.output.with_suffix(args.output.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as destination:
            shutil.copyfileobj(response, destination, length=1024 * 1024)
        temporary.replace(args.output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Downloaded corpus to {args.output.resolve()}")
    print("Keep this data outside Git; see data/SOURCES.md for license obligations.")


if __name__ == "__main__":
    main()
