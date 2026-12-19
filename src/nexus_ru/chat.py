"""Interactive Russian chat with an instruction-tuned NEXUS-RU checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from nexus_ru.model import GPTLanguageModel, ModelConfig
from nexus_ru.tokenizer import load_tokenizer


DEFAULT_SYSTEM_PROMPT = (
    "Ты NEXUS-RU — дружелюбный русскоязычный собеседник. "
    "Поддерживай естественный диалог, отвечай понятно и обычно в 1–4 предложениях. "
    "Учитывай предыдущие реплики. Не выдумывай факты и не притворяйся, что знаешь то, "
    "чего не знаешь. Сейчас твоя задача — обычное общение и простые объяснения, "
    "а не написание программного кода. Если просят написать код, вежливо скажи, "
    "что пока специализируешься на разговоре и простых ответах."
)


def build_prompt_ids(tokenizer, history: list[tuple[str, str]], system_text: str,
                     block_size: int, max_new_tokens: int) -> list[int]:
    """Build a chat prompt, dropping whole old turns before truncating the latest user message."""
    if block_size < 8:
        raise ValueError("block_size must be at least 8")
    max_new_tokens = max(1, min(max_new_tokens, block_size // 2))
    prompt_budget = max(1, block_size - max_new_tokens)

    def encode_history() -> list[int]:
        prompt = f"### system:\n{system_text}\n"
        for role, content in history:
            prompt += f"### {role}:\n{content}\n"
        prompt += "### assistant:\n"
        return tokenizer.encode(prompt)

    prompt_ids = encode_history()
    while len(prompt_ids) > prompt_budget and len(history) > 1:
        # A normal history is user/assistant/user/assistant/.../user. Drop complete
        # previous exchanges so the current message is never orphaned.
        if len(history) >= 3 and history[0][0] == "user" and history[1][0] == "assistant":
            del history[:2]
        else:
            del history[0]
        prompt_ids = encode_history()

    if len(prompt_ids) <= prompt_budget:
        return prompt_ids

    # The current user message alone is too long. Preserve the system instruction
    # and role markers, and keep the tail of the user's message within the window.
    latest_user = next((content for role, content in reversed(history) if role == "user"), "")
    prefix = tokenizer.encode(f"### system:\n{system_text}\n### user:\n")
    suffix = tokenizer.encode("\n### assistant:\n")
    available = max(0, prompt_budget - len(prefix) - len(suffix))
    user_ids = tokenizer.encode(latest_user)
    if available:
        user_ids = user_ids[-available:]
    else:
        user_ids = []
    result = prefix + user_ids + suffix
    return result[-prompt_budget:]


def clean_answer(text: str) -> str:
    """Remove accidental role markers emitted by a model without an EOS token."""
    for marker in ("\n### user:", "\n### system:", "\n### assistant:"):
        if marker in text:
            text = text.split(marker, 1)[0]
    return text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints-sft/best.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/processed/tokenizer.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--system-prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}. Complete pretraining and SFT first."
        )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    tokenizer = load_tokenizer(args.tokenizer)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = ModelConfig(**checkpoint["model_config"])
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Tokenizer does not match checkpoint")
    model = GPTLanguageModel(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    history: list[tuple[str, str]] = []
    print("NEXUS-RU: Привет! Давай поговорим. /reset — очистить историю, /exit — выйти.")
    while True:
        try:
            user_text = input("Ты: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nNEXUS-RU: Пока!")
            break
        if not user_text:
            continue
        command = user_text.lower()
        if command in {"/exit", "/quit"}:
            print("NEXUS-RU: До встречи!")
            break
        if command == "/reset":
            history.clear()
            print("NEXUS-RU: Хорошо, начнём с чистого листа.\n")
            continue

        history.append(("user", user_text))
        prompt_ids = build_prompt_ids(
            tokenizer, history, args.system_prompt, config.block_size, args.max_new_tokens
        )
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        generation_length = min(args.max_new_tokens, max(1, config.block_size - input_ids.size(1)))
        with torch.inference_mode():
            output = model.generate(
                input_ids,
                generation_length,
                temperature=args.temperature,
                top_k=args.top_k if args.top_k > 0 else None,
                top_p=0.9,
            )
        answer = clean_answer(tokenizer.decode(output[0, input_ids.size(1):].tolist()))
        if not answer:
            answer = "Я пока не смог сформировать ответ. Попробуй сказать немного иначе."
        history.append(("assistant", answer))
        print(f"NEXUS-RU: {answer}\n")


if __name__ == "__main__":
    main()
