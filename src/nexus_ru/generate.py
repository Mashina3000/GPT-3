"""Generate text with a trained NEXUS-RU checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from nexus_ru.model import GPTLanguageModel, ModelConfig
from nexus_ru.tokenizer import load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/processed/tokenizer.json"))
    parser.add_argument("--prompt", type=str, default="Привет!")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    tokenizer = load_tokenizer(args.tokenizer)
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot find a CUDA device.")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = ModelConfig(**checkpoint["model_config"])
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match checkpoint. Use its matching tokenizer.json.")

    model = GPTLanguageModel(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    prompt = args.prompt or "\n"
    input_ids = tokenizer.encode(prompt)
    if not input_ids:
        input_ids = tokenizer.encode("\n")
    context = torch.tensor([input_ids], dtype=torch.long, device=device)
    output = model.generate(
        context,
        args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        top_p=args.top_p,
    )
    print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
