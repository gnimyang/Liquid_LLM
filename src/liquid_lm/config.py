from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class TrainConfig:
    seed: int = 42
    device: str = "auto"
    tokenizer_type: str = "word"
    block_size: int = 128
    batch_size: int = 16
    eval_batch_size: int = 16
    max_steps: int = 2000
    eval_interval: int = 100
    log_interval: int = 20
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    warmup_steps: int = 100
    train_split: float = 0.9
    d_model: int = 256
    num_heads: int = 8
    num_blocks: int = 2
    refinement_steps: int = 4
    ffn_hidden: int = 768
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)
