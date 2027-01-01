"""GRPO, DAPO token-level, and Dr.GRPO unbiased mathematical objectives and trainer state."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

LossNormMode = Literal["dapo_token", "dr_grpo"]


@dataclass
class TrainerState:
    """Serializable training cursor enabling preemption-safe resume."""

    epoch: int = 0
    next_sample_idx: int = 0
    total_steps: int = 0
    skipped_zero_var: int = 0
    best_dev_em: float = -1.0
    last_ckpt_dir: str = ""

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        tmp.replace(target)

    @classmethod
    def load(cls, path: str | Path) -> TrainerState | None:
        p = Path(path)
        if not p.exists():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(**data)


def compute_group_advantages_np(
    rewards: npt.NDArray[np.float32],
    eps: float = 1e-6,
    normalize_std: bool = True,
) -> tuple[npt.NDArray[np.float32], bool]:
    """Return group advantages and a boolean flag indicating non-zero variance.

    When `normalize_std=True` (standard GRPO / DAPO), divides by group std.
    When `normalize_std=False` (Dr.GRPO, Liu et al., 2025), uses mean-centered `(R - mean(R))`
    without difficulty-dependent std scaling while still filtering zero-variance groups.
    """
    if rewards.size < 2:
        return np.zeros_like(rewards, dtype=np.float32), False
    std = float(np.std(rewards, ddof=1))
    if std < eps:
        return np.zeros_like(rewards, dtype=np.float32), False
    mean = float(np.mean(rewards))
    if normalize_std:
        adv = ((rewards - mean) / (std + eps)).astype(np.float32)
    else:
        adv = (rewards - mean).astype(np.float32)
    return adv, True


def compute_grpo_loss_denominator(
    total_group_tokens: float,
    loss_norm: LossNormMode = "dapo_token",
    group_size: int = 8,
    max_tokens_budget: int = 512,
) -> float:
    """Return token-loss denominator for DAPO (`sum |o_i|`) or Dr.GRPO (`G * L_max`)."""
    if loss_norm == "dr_grpo":
        return float(max(1, group_size * max_tokens_budget))
    return float(max(1.0, total_group_tokens))


def compute_accum_group_scale(num_valid_groups: int) -> float:
    """Return 1/K loss scaling factor across K accumulated non-zero-variance prompt groups."""
    return 1.0 / float(max(1, num_valid_groups))


def compute_grpo_clipped_loss_np(
    cur_lp: npt.NDArray[np.float32],
    old_lp: npt.NDArray[np.float32],
    ref_lp: npt.NDArray[np.float32],
    mask: npt.NDArray[np.float32],
    advantage: float,
    total_group_tokens: float,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_beta: float = 0.015,
) -> float:
    """Reference NumPy implementation of asymmetric Clip-Higher GRPO + non-negative Schulman KL."""
    log_ratio = np.clip(cur_lp - old_lp, -20.0, 20.0)
    ratio = np.exp(log_ratio)
    clipped_ratio = np.clip(ratio, 1.0 - eps_low, 1.0 + eps_high)
    surr = np.minimum(ratio * advantage, clipped_ratio * advantage)
    ref_diff = np.clip(ref_lp - cur_lp, -20.0, 20.0)
    kl = np.exp(ref_diff) - (ref_lp - cur_lp) - 1.0
    token_loss = (-surr + kl_beta * kl) * mask
    return float(np.sum(token_loss) / max(1.0, total_group_tokens))


def compute_token_logprobs(logits: Any, target_ids: Any) -> Any:
    """Compute per-token log-probabilities via fused cross_entropy without materializing [B, T, V] log_softmax."""
    import torch.nn.functional as F

    bsz, seq_len, vocab = logits.shape
    nll = F.cross_entropy(
        logits.reshape(bsz * seq_len, vocab),
        target_ids.reshape(bsz * seq_len),
        reduction="none",
    )
    return -nll.reshape(bsz, seq_len)


def compute_grpo_token_loss_torch(
    tok_lp: Any,
    old_lp: Any,
    ref_lp: Any,
    mask_t: Any,
    adv_t: Any,
    total_group_tokens: float,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_beta: float = 0.015,
) -> Any:
    """PyTorch asymmetric Clip-Higher objective normalized by `total_group_tokens` (or Dr.GRPO constant).

    Supports both single-trajectory `[1, T]` (`adv_t` scalar) and micro-batched `[B, T]` (`adv_t` `[B, 1]`).
    """
    import torch

    if hasattr(adv_t, "ndim") and adv_t.ndim == 1 and tok_lp.ndim == 2 and adv_t.shape[0] == tok_lp.shape[0]:
        adv_t = adv_t.unsqueeze(1)
    ratio = torch.exp(torch.clamp(tok_lp - old_lp, -20.0, 20.0))
    clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    surr = torch.minimum(ratio * adv_t, clipped_ratio * adv_t)
    kl = torch.exp(torch.clamp(ref_lp - tok_lp, -20.0, 20.0)) - (ref_lp - tok_lp) - 1.0
    return ((-surr + kl_beta * kl) * mask_t).sum() / max(1.0, total_group_tokens)
