from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LiquidState:
    state: torch.Tensor


class LiquidLinear(nn.Module):
    """
    CfC-style state-evolving operator used to replace static linear projections.

    This follows the practical liquid-network direction from the reference code:
    we avoid explicit numerical integration and instead use a closed-form,
    input-conditioned interpolation update for the operator state.
    """

    def __init__(self, in_dim: int, out_dim: int, state_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.state_dim = state_dim

        self.base = nn.Linear(in_dim, out_dim)
        self.backbone = nn.Sequential(
            nn.Linear(in_dim + state_dim, state_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(state_dim * 2, state_dim),
            nn.SiLU(),
        )

        self.ff1 = nn.Linear(state_dim, state_dim)
        self.ff2 = nn.Linear(state_dim, state_dim)
        self.time_a = nn.Linear(state_dim, state_dim)
        self.time_b = nn.Linear(state_dim, state_dim)

        self.state_to_scale = nn.Sequential(nn.Linear(state_dim, out_dim), nn.Tanh())
        self.state_to_shift = nn.Linear(state_dim, out_dim)
        self.state_to_out = nn.Linear(state_dim, out_dim)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> LiquidState:
        return LiquidState(state=torch.zeros(batch_size, self.state_dim, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor, liquid_state: LiquidState | None) -> tuple[torch.Tensor, LiquidState]:
        batch_size = x.size(0)
        pooled = x.mean(dim=1)
        if liquid_state is None:
            liquid_state = self.init_state(batch_size, x.device, x.dtype)

        dynamics_input = torch.cat([pooled, liquid_state.state], dim=-1)
        h = self.backbone(dynamics_input)
        ff1 = torch.tanh(self.ff1(h))
        ff2 = torch.tanh(self.ff2(h))
        t_a = self.time_a(h)
        t_b = self.time_b(h)
        t_interp = torch.sigmoid(-t_a + t_b)
        next_state = ff1 * (1.0 - t_interp) + t_interp * ff2

        base_out = self.base(x)
        liquid_out = self.state_to_out(next_state).unsqueeze(1)
        scale = 1.0 + 0.25 * self.state_to_scale(next_state).unsqueeze(1)
        shift = self.state_to_shift(next_state).unsqueeze(1)
        out = (base_out + liquid_out) * scale + shift
        return out, LiquidState(state=next_state)


class LiquidCausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float, state_dim: int) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = LiquidLinear(d_model, d_model, state_dim=state_dim, dropout=dropout)
        self.k_proj = LiquidLinear(d_model, d_model, state_dim=state_dim, dropout=dropout)
        self.v_proj = LiquidLinear(d_model, d_model, state_dim=state_dim, dropout=dropout)
        self.out_proj = LiquidLinear(d_model, d_model, state_dim=state_dim, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def _reshape_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, steps, _ = x.shape
        x = x.view(batch_size, steps, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        states: dict[str, LiquidState] | None = None,
    ) -> tuple[torch.Tensor, dict[str, LiquidState]]:
        states = {} if states is None else states
        q, q_state = self.q_proj(x, states.get("q"))
        k, k_state = self.k_proj(x, states.get("k"))
        v, v_state = self.v_proj(x, states.get("v"))

        q = self._reshape_heads(q)
        k = self._reshape_heads(k)
        v = self._reshape_heads(v)

        attn_scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        seq_len = x.size(1)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        attn_scores = attn_scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(attn_scores, dim=-1)
        attn = self.dropout(attn)

        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(x.size(0), x.size(1), self.d_model)
        out, out_state = self.out_proj(context, states.get("out"))
        next_states = {"q": q_state, "k": k_state, "v": v_state, "out": out_state}
        return out, next_states


class LiquidFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float, state_dim: int) -> None:
        super().__init__()
        self.fc1 = LiquidLinear(d_model, hidden_dim, state_dim=state_dim, dropout=dropout)
        self.fc2 = LiquidLinear(hidden_dim, d_model, state_dim=state_dim, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        states: dict[str, LiquidState] | None = None,
    ) -> tuple[torch.Tensor, dict[str, LiquidState]]:
        states = {} if states is None else states
        h, fc1_state = self.fc1(x, states.get("fc1"))
        h = F.gelu(h)
        h = self.dropout(h)
        y, fc2_state = self.fc2(h, states.get("fc2"))
        return y, {"fc1": fc1_state, "fc2": fc2_state}


class StateEvolvingBlock(nn.Module):
    """
    A compact block that trades deeper static stacking for repeated
    temporal refinement with liquid operators.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        hidden_dim: int,
        refinement_steps: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.refinement_steps = refinement_steps
        self.attn = LiquidCausalSelfAttention(d_model, num_heads, dropout, state_dim=d_model)
        self.ffn = LiquidFFN(d_model, hidden_dim, dropout, state_dim=d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mix_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        state = x
        attn_states: dict[str, LiquidState] | None = None
        ffn_states: dict[str, LiquidState] | None = None
        for _ in range(self.refinement_steps):
            attn_in = self.norm1(state)
            attn_out, attn_states = self.attn(attn_in, attn_states)
            gate1 = self.mix_gate(torch.cat([state, attn_out], dim=-1))
            state = state + gate1 * attn_out

            ffn_in = self.norm2(state)
            ffn_out, ffn_states = self.ffn(ffn_in, ffn_states)
            gate2 = self.mix_gate(torch.cat([state, ffn_out], dim=-1))
            state = state + gate2 * ffn_out
        return state


class LiquidLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        d_model: int,
        num_heads: int,
        num_blocks: int,
        refinement_steps: int,
        ffn_hidden: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                StateEvolvingBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    hidden_dim=ffn_hidden,
                    refinement_steps=refinement_steps,
                    dropout=dropout,
                )
                for _ in range(num_blocks)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, steps = idx.shape
        if steps > self.block_size:
            raise ValueError(f"Sequence length {steps} exceeds block_size {self.block_size}")
        positions = torch.arange(steps, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(positions)[None, :, :]
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None and top_k > 0:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)
        return idx
