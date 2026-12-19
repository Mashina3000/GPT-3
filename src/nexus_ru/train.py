"""Train NEXUS-RU from random initialization or resume a saved checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from nexus_ru.model import GPTLanguageModel, ModelConfig


def load_tokens(path: Path) -> torch.Tensor:
    if not path.is_file():
        raise FileNotFoundError(
            f"Token file not found: {path}. Run scripts/prepare_data.py first."
        )
    byte_size = path.stat().st_size
    if byte_size % 2 != 0:
        raise ValueError(f"Token file has an invalid uint16 byte length: {path}")
    token_count = byte_size // 2
    if token_count < 2:
        raise ValueError(f"Not enough tokens in {path}")
    # Memory-map the file instead of loading the entire corpus into RAM.
    return torch.from_file(
        str(path), shared=False, size=token_count, dtype=torch.uint16
    )


def get_batch(source: torch.Tensor, block_size: int, batch_size: int, device: torch.device):
    windows = source.unfold(0, block_size + 1, 1)
    indices = torch.randint(0, windows.size(0), (batch_size,))
    batch = windows[indices]
    x = batch[:, :-1].to(device=device, dtype=torch.long, non_blocking=True)
    y = batch[:, 1:].to(device=device, dtype=torch.long, non_blocking=True)
    return x, y


def estimate_loss(
    model: GPTLanguageModel,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    *,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    results: dict[str, float] = {}
    with torch.inference_mode():
        for name, source in (("train", train_tokens), ("val", val_tokens)):
            losses = []
            for _ in range(eval_iters):
                x, y = get_batch(source, block_size, batch_size, device)
                _, loss = model(x, y)
                assert loss is not None
                losses.append(float(loss.item()))
            results[name] = sum(losses) / len(losses)
    model.train()
    return results


def make_scheduler(optimizer, *, warmup_steps: int, max_steps: int, min_lr_ratio: float):
    def multiplier(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def save_checkpoint(
    path: Path,
    *,
    model: GPTLanguageModel,
    optimizer,
    scheduler,
    step: int,
    best_val: float,
    config: ModelConfig,
    training_config: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "best_val": best_val,
            "model_config": config.to_dict(),
            "training_config": training_config,
        },
        temporary,
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    if not args.config.is_file():
        raise FileNotFoundError(f"Config not found: {args.config}")
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    training = settings["training"]
    tokenizer_meta = json.loads((args.data_dir / "dataset.json").read_text(encoding="utf-8"))

    model_values = dict(settings["model"])
    model_values["vocab_size"] = int(tokenizer_meta["vocab_size"])
    model_config = ModelConfig(**model_values)
    model_config.validate()

    seed = int(training.get("seed", 1337))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot find a CUDA device.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    train_tokens = load_tokens(args.data_dir / "train.bin")
    val_tokens = load_tokens(args.data_dir / "val.bin")
    block_size = model_config.block_size
    if train_tokens.numel() <= block_size or val_tokens.numel() <= block_size:
        raise ValueError(
            f"Both splits must contain more than {block_size} tokens. "
            "Add more text or lower block_size in the config."
        )

    batch_size = int(training["batch_size"])
    accumulation = int(training.get("gradient_accumulation_steps", 1))
    if batch_size < 1 or accumulation < 1:
        raise ValueError("batch_size and gradient_accumulation_steps must be positive")
    configured_epochs = training.get("epochs")
    if configured_epochs is not None:
        epochs = int(configured_epochs)
        if epochs < 1:
            raise ValueError("epochs must be positive")
        tokens_per_step = block_size * batch_size * accumulation
        steps_per_epoch = max(1, math.ceil(train_tokens.numel() / tokens_per_step))
        max_steps = steps_per_epoch * epochs
        print(
            f"Epoch-equivalent budget: {epochs} x {steps_per_epoch:,} steps "
            f"(random windows sampled with replacement)"
        )
    else:
        max_steps = int(training["max_steps"])
    if max_steps < 1:
        raise ValueError("max_steps must be positive")

    model = GPTLanguageModel(model_config).to(device)
    model.gradient_checkpointing = bool(training.get("gradient_checkpointing", False))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        betas=(0.9, 0.95),
        weight_decay=float(training.get("weight_decay", 0.1)),
    )
    base_lr = float(training["learning_rate"])
    min_lr = float(training.get("min_learning_rate", base_lr * 0.1))
    scheduler = make_scheduler(
        optimizer,
        warmup_steps=int(training.get("warmup_steps", 0)),
        max_steps=max_steps,
        min_lr_ratio=min_lr / base_lr,
    )

    start_step = 0
    best_val = float("inf")
    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        if checkpoint.get("model_config") != model_config.to_dict():
            raise ValueError("Checkpoint model config does not match current config/dataset tokenizer")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint.get("step", 0))
        best_val = float(checkpoint.get("best_val", float("inf")))
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        else:
            for _ in range(start_step):
                scheduler.step()
        print(f"Resumed checkpoint at step {start_step}")

    output_dir = Path(training.get("output_dir", "checkpoints"))
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_interval = int(training.get("eval_interval", 100))
    eval_iters = int(training.get("eval_iters", 10))
    grad_clip = float(training.get("grad_clip", 1.0))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_context = (
        lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else nullcontext()
    )

    print(f"Device: {device}; parameters: {parameter_count:,}; vocab: {model_config.vocab_size}")
    print(f"Context: {block_size}; layers: {model_config.n_layer}; heads: {model_config.n_head}; width: {model_config.n_embd}")
    if start_step >= max_steps:
        print("Checkpoint has already reached max_steps; increase max_steps in the config to continue.")
        return

    model.train()
    started = time.monotonic()
    for step in range(start_step + 1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for _ in range(accumulation):
            x, y = get_batch(train_tokens, block_size, batch_size, device)
            with amp_context():
                _, loss = model(x, y)
                assert loss is not None
                scaled_loss = loss / accumulation
            scaled_loss.backward()
            running_loss += float(loss.detach().item()) / accumulation

        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % eval_interval == 0 or step == max_steps:
            metrics = estimate_loss(
                model,
                train_tokens,
                val_tokens,
                block_size=block_size,
                batch_size=batch_size,
                eval_iters=eval_iters,
                device=device,
            )
            elapsed = time.monotonic() - started
            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"step {step:>6}/{max_steps} | "
                f"batch loss {running_loss:.4f} | train {metrics['train']:.4f} | "
                f"val {metrics['val']:.4f} | lr {current_lr:.2e} | {elapsed:.1f}s"
            )
            is_best = metrics["val"] < best_val
            if is_best:
                best_val = metrics["val"]
            save_checkpoint(
                output_dir / "latest.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step,
                best_val=best_val,
                config=model_config,
                training_config=training,
            )
            if is_best:
                save_checkpoint(
                    output_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    best_val=best_val,
                    config=model_config,
                    training_config=training,
                )

    print(f"Training finished. Best validation loss: {best_val:.4f}")
    print(f"Checkpoints: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
