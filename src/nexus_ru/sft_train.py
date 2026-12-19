"""Instruction-tune a pretrained-from-scratch NEXUS-RU checkpoint on dialogue data."""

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


def load_rows(ids_path: Path, mask_path: Path, sequence_length: int):
    if not ids_path.is_file() or not mask_path.is_file():
        raise FileNotFoundError(f"Missing SFT data files for {ids_path.stem}")
    id_count = ids_path.stat().st_size // 2
    mask_count = mask_path.stat().st_size
    if id_count % sequence_length or mask_count % sequence_length:
        raise ValueError("SFT data files have an invalid row length")
    rows = id_count // sequence_length
    if rows == 0 or mask_count // sequence_length != rows:
        raise ValueError("SFT IDs and loss-mask row counts do not match")
    ids = torch.from_file(str(ids_path), shared=False, size=id_count, dtype=torch.uint16).view(rows, sequence_length)
    masks = torch.from_file(str(mask_path), shared=False, size=mask_count, dtype=torch.uint8).view(rows, sequence_length)
    return ids, masks


def get_sft_batch(ids, masks, batch_size: int, device: torch.device):
    indices = torch.randint(0, ids.size(0), (batch_size,))
    batch = ids[indices]
    target_mask = masks[indices, 1:].to(device=device, dtype=torch.bool, non_blocking=True)
    x = batch[:, :-1].to(device=device, dtype=torch.long, non_blocking=True)
    y = batch[:, 1:].to(device=device, dtype=torch.long, non_blocking=True)
    y.masked_fill_(~target_mask, -100)
    return x, y


def make_scheduler(optimizer, warmup_steps: int, max_steps: int, min_lr_ratio: float):
    def multiplier(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(max((step - warmup_steps) / max(1, max_steps - warmup_steps), 0.0), 1.0)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def evaluate(model, ids, masks, *, batch_size, eval_iters, device):
    model.eval()
    values = []
    with torch.inference_mode():
        for _ in range(eval_iters):
            x, y = get_sft_batch(ids, masks, batch_size, device)
            _, loss = model(x, y)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("SFT evaluation loss is not finite")
            values.append(float(loss.item()))
    model.train()
    return sum(values) / len(values)


def save_checkpoint(path, *, model, optimizer, scheduler, step, best_val, model_config, training):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "best_val": best_val,
            "model_config": model_config.to_dict(),
            "training_config": training,
            "stage": "instruction-tuning",
        },
        temporary,
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Your own pretraining checkpoint")
    parser.add_argument("--resume", type=Path, default=None, help="Resume a previous SFT checkpoint")
    parser.add_argument("--config", type=Path, default=Path("configs/gpu_16gb.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/dialogue/processed"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.checkpoint is None and args.resume is None:
        parser.error("Provide --checkpoint for first SFT run or --resume to continue SFT")
    source_checkpoint = args.resume or args.checkpoint
    if not source_checkpoint.is_file():
        raise FileNotFoundError(source_checkpoint)
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    training = settings["training"]
    seed = int(training.get("seed", 1337))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    meta = json.loads((args.data_dir / "dataset.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(source_checkpoint, map_location="cpu")
    model_config = ModelConfig(**checkpoint["model_config"])
    model_config.validate()
    if int(meta["vocab_size"]) != model_config.vocab_size:
        raise ValueError("Dialogue tokenizer vocabulary must match the pretraining checkpoint")
    if int(meta["block_size"]) != model_config.block_size:
        raise ValueError("SFT block_size must match the pretraining checkpoint context length")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    sequence_length = model_config.block_size + 1
    train_ids, train_masks = load_rows(
        args.data_dir / "train_ids.bin", args.data_dir / "train_mask.bin", sequence_length
    )
    val_ids, val_masks = load_rows(
        args.data_dir / "val_ids.bin", args.data_dir / "val_mask.bin", sequence_length
    )

    model = GPTLanguageModel(model_config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.gradient_checkpointing = bool(training.get("gradient_checkpointing", False))
    batch_size = int(training.get("batch_size", 2))
    accumulation = int(training.get("gradient_accumulation_steps", 8))
    if batch_size < 1 or accumulation < 1:
        raise ValueError("batch_size and gradient_accumulation_steps must be positive")
    configured_epochs = training.get("epochs")
    if configured_epochs is not None:
        epochs = int(configured_epochs)
        if epochs < 1:
            raise ValueError("epochs must be positive")
        steps_per_epoch = max(1, math.ceil(train_ids.size(0) / (batch_size * accumulation)))
        max_steps = steps_per_epoch * epochs
        print(
            f"Epoch-equivalent SFT budget: {epochs} x {steps_per_epoch:,} steps "
            f"(dialogue windows sampled with replacement)"
        )
    else:
        max_steps = int(training.get("max_steps", 2000))
    eval_interval = int(training.get("eval_interval", 100))
    eval_iters = int(training.get("eval_iters", 10))
    if min(max_steps, eval_interval, eval_iters) < 1:
        raise ValueError("Training steps and evaluation intervals must be positive")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("learning_rate", 5e-5)),
        betas=(0.9, 0.95),
        weight_decay=float(training.get("weight_decay", 0.05)),
    )
    base_lr = float(training.get("learning_rate", 5e-5))
    min_lr = float(training.get("min_learning_rate", base_lr * 0.1))
    scheduler = make_scheduler(
        optimizer,
        int(training.get("warmup_steps", 100)),
        max_steps,
        min_lr / base_lr,
    )
    start_step = 0
    best_val = float("inf")
    if args.resume is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start_step = int(checkpoint.get("step", 0))
        best_val = float(checkpoint.get("best_val", float("inf")))
        print(f"Resumed SFT checkpoint at step {start_step}")

    output_dir = Path(training.get("output_dir", "checkpoints-sft"))
    output_dir.mkdir(parents=True, exist_ok=True)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_context = (
        lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else nullcontext()
    )

    print(f"Device: {device}; context: {model_config.block_size}; parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"SFT windows: train={train_ids.size(0):,}; validation={val_ids.size(0):,}")
    print("Loss is applied only to assistant answer tokens.")
    model.train()
    started = time.monotonic()
    if start_step >= max_steps:
        print("SFT checkpoint already reached max_steps; increase max_steps to continue.")
        return
    for step in range(start_step + 1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        for _ in range(accumulation):
            x, y = get_sft_batch(train_ids, train_masks, batch_size, device)
            with amp_context():
                _, loss = model(x, y)
                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError("SFT loss is not finite; inspect packed dialogue examples")
                (loss / accumulation).backward()
            batch_loss += float(loss.detach().item()) / accumulation

        torch.nn.utils.clip_grad_norm_(model.parameters(), float(training.get("grad_clip", 1.0)))
        optimizer.step()
        scheduler.step()

        if step == 1 or step % eval_interval == 0 or step == max_steps:
            val_loss = evaluate(
                model, val_ids, val_masks,
                batch_size=batch_size, eval_iters=eval_iters, device=device,
            )
            print(
                f"SFT step {step:>6}/{max_steps} | batch {batch_loss:.4f} | "
                f"val {val_loss:.4f} | lr {optimizer.param_groups[0]['lr']:.2e} | "
                f"{time.monotonic() - started:.1f}s"
            )
            improved = val_loss < best_val
            if improved:
                best_val = val_loss
            save_checkpoint(
                output_dir / "latest.pt", model=model, optimizer=optimizer,
                scheduler=scheduler, step=step, best_val=best_val,
                model_config=model_config, training=training,
            )
            if improved:
                save_checkpoint(
                    output_dir / "best.pt", model=model, optimizer=optimizer,
                    scheduler=scheduler, step=step, best_val=best_val,
                    model_config=model_config, training=training,
                )
    print(f"Instruction tuning complete. Best validation loss: {best_val:.4f}")


if __name__ == "__main__":
    main()
