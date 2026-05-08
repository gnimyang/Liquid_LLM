from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from liquid_lm.config import TrainConfig
from liquid_lm.data import get_batch, make_splits
from liquid_lm.model import LiquidLanguageModel
from liquid_lm.tokenizer import SimpleTokenizer


def load_config(path: str) -> TrainConfig:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return TrainConfig(**payload)


def choose_device(config_device: str) -> torch.device:
    if config_device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(config_device)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def estimate_loss(
    model: LiquidLanguageModel,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    config: TrainConfig,
    device: torch.device,
    eval_iters: int = 20,
) -> dict[str, float]:
    model.eval()
    losses: dict[str, float] = {}
    for split_name, token_ids in [("train", train_ids), ("val", val_ids)]:
        split_losses = []
        for _ in range(eval_iters):
            xb, yb = get_batch(token_ids, config.block_size, config.eval_batch_size, device)
            _, loss = model(xb, yb)
            split_losses.append(float(loss.item()))
        losses[split_name] = sum(split_losses) / len(split_losses)
    model.train()
    return losses


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the state-evolving liquid language model.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--train_text", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    device = choose_device(config.device)
    set_seed(config.seed)

    tokenizer = SimpleTokenizer.from_file(args.vocab)
    text = Path(args.train_text).read_text(encoding="utf-8")
    token_ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    splits = make_splits(token_ids, train_split=config.train_split)

    model = LiquidLanguageModel(
        vocab_size=tokenizer.vocab_size,
        block_size=config.block_size,
        d_model=config.d_model,
        num_heads=config.num_heads,
        num_blocks=config.num_blocks,
        refinement_steps=config.refinement_steps,
        ffn_hidden=config.ffn_hidden,
        dropout=config.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    def lr_for_step(step: int) -> float:
        if step < config.warmup_steps:
            return config.learning_rate * float(step + 1) / float(max(config.warmup_steps, 1))
        progress = (step - config.warmup_steps) / float(max(config.max_steps - config.warmup_steps, 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
        return config.learning_rate * cosine

    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    (output_dir / "train_config.json").write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")

    best_val = float("inf")
    for step in range(config.max_steps):
        lr = lr_for_step(step)
        for group in optimizer.param_groups:
            group["lr"] = lr

        xb, yb = get_batch(splits.train_ids, config.block_size, config.batch_size, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        if step % config.log_interval == 0:
            print(f"step={step} loss={loss.item():.4f} lr={lr:.6f}")

        if step % config.eval_interval == 0 or step == config.max_steps - 1:
            losses = estimate_loss(model, splits.train_ids, splits.val_ids, config, device)
            record = {
                "step": step,
                "train_loss": losses["train"],
                "val_loss": losses["val"],
                "lr": lr,
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"eval step={step} train_loss={losses['train']:.4f} "
                f"val_loss={losses['val']:.4f}"
            )

            state = {
                "model_state": model.state_dict(),
                "config": config.to_dict(),
                "vocab_size": tokenizer.vocab_size,
            }
            torch.save(state, checkpoint_dir / "last.pt")
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save(state, checkpoint_dir / "best.pt")


if __name__ == "__main__":
    main()
