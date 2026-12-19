"""Download OASST1 and export vetted Russian conversation branches to JSONL."""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import urllib.request
from collections import defaultdict
from pathlib import Path

URL = (
    "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/"
    "2023-04-12_oasst_ready.messages.jsonl.gz?download=true"
)


def download(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    request = urllib.request.Request(URL, headers={"User-Agent": "NEXUS-RU/0.3 dataset-import"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        temp.replace(path)
    except Exception:
        temp.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/dialogue/oasst1.messages.jsonl.gz"))
    parser.add_argument("--output", type=Path, default=Path("data/dialogue/raw/oasst1_ru.jsonl"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--include-synthetic", action="store_true")
    args = parser.parse_args()

    if args.download or not args.source.exists():
        print("Downloading OASST1 public conversation export...")
        download(args.source)

    messages: dict[str, dict] = {}
    children: dict[str, list[str]] = defaultdict(list)
    roots: list[str] = []
    with gzip.open(args.source, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            item = json.loads(line)
            message_id = item.get("message_id")
            if not message_id:
                continue
            messages[message_id] = item

    for message_id, item in messages.items():
        parent_id = item.get("parent_id")
        if parent_id and parent_id in messages:
            children[parent_id].append(message_id)
        else:
            roots.append(message_id)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[tuple[str, str], ...]] = set()
    written = 0
    with args.output.open("w", encoding="utf-8") as destination:
        stack: list[tuple[str, list[dict], set[str]]] = [
            (root, [], set()) for root in reversed(roots)
        ]
        while stack:
            current_id, path, ancestors = stack.pop()
            if current_id in ancestors:
                continue
            item = messages[current_id]
            next_path = path + [item]
            next_ancestors = ancestors | {current_id}
            descendants = children.get(current_id, [])
            if descendants:
                for child_id in reversed(descendants):
                    stack.append((child_id, next_path, next_ancestors))
                continue

            if len(next_path) < 2 or next_path[-1].get("role") != "assistant":
                continue
            converted = []
            valid = True
            for node in next_path:
                if node.get("lang") != "ru" or node.get("deleted", False):
                    valid = False
                    break
                if node.get("synthetic", False) and not args.include_synthetic:
                    valid = False
                    break
                role = node.get("role")
                if role == "prompter":
                    role = "user"
                elif role != "assistant":
                    valid = False
                    break
                if role == "assistant" and node.get("review_result") is False:
                    valid = False
                    break
                content = str(node.get("text", "")).strip()
                if not content:
                    valid = False
                    break
                if converted and converted[-1]["role"] == role:
                    valid = False
                    break
                converted.append({"role": role, "content": content})

            if not valid or converted[-1]["role"] != "assistant":
                continue
            key = tuple((m["role"], m["content"]) for m in converted)
            if key in seen:
                continue
            seen.add(key)
            destination.write(json.dumps({"messages": converted, "language": "ru", "source": "OASST1"}, ensure_ascii=False) + "\n")
            written += 1

    print(f"Exported {written:,} Russian conversation branches to {args.output}")
    print("Review the source license and data/README.md before using the data.")


if __name__ == "__main__":
    main()
