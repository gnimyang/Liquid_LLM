from __future__ import annotations

import random
from dataclasses import dataclass

import torch


@dataclass
class DatasetSplit:
    train_ids: torch.Tensor
    val_ids: torch.Tensor


def make_splits(token_ids: list[int], train_split: float = 0.9) -> DatasetSplit:
    cutoff = max(2, int(len(token_ids) * train_split))
    train_ids = torch.tensor(token_ids[:cutoff], dtype=torch.long)
    val_ids = torch.tensor(token_ids[cutoff:], dtype=torch.long)
    if len(val_ids) < 2:
        val_ids = train_ids.clone()
    return DatasetSplit(train_ids=train_ids, val_ids=val_ids)


def get_batch(
    token_ids: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(token_ids) < block_size + 2:
        repeats = ((block_size + 2) // max(len(token_ids), 1)) + 1
        token_ids = token_ids.repeat(repeats)
    max_start = len(token_ids) - block_size - 1
    if max_start <= 0:
        raise ValueError("Corpus is too short for the requested block_size.")
    starts = [random.randint(0, max_start) for _ in range(batch_size)]
    x = torch.stack([token_ids[i : i + block_size] for i in starts])
    y = torch.stack([token_ids[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)
