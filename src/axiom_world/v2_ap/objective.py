"""Regularized online RL objective primitives for Protocol v2-AP Unit 1.

Provides CPU-testable reference implementations (zero torch import at module load)
plus optional PyTorch tensor losses for GPU training:
- Dynamic zero-variance group filtering (DAPO-inspired)
- Unbiased group-centered advantage estimation without std-division noise (Dr.GRPO)
- Asymmetric clip-higher PPO/GRPO token-mean surrogate (eps_low=0.20, eps_high=0.28)
- Exact non-negative Schulman k3 KL penalty toward frozen parent reference
- Adaptive entropy regularization with floor/ceiling bounds
- Disjoint-verified PlayWorld + Phase-1 SFT replay batch sampler
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from axiom_world.core.errors import AxiomError


@dataclass(frozen=True)
class RolloutGroup:
    """One prompt's group of G sampled completions and verifier outcomes."""

    prompt_id: str
    rewards: tuple[float, ...]
    passed: tuple[bool, ...]
    format_valid: tuple[bool, ...]
    truncated: tuple[bool, ...]
    completion_tokens: tuple[int, ...]
    completions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        n = len(self.rewards)
        if n < 2:
            raise ValueError(f"RolloutGroup requires at least 2 completions, got {n}.")
        if not (
            len(self.passed)
            == len(self.format_valid)
            == len(self.truncated)
            == len(self.completion_tokens)
            == n
        ):
            raise ValueError("All per-completion tuples in RolloutGroup must share equal length.")

    @property
    def reward_mean(self) -> float:
        return sum(self.rewards) / len(self.rewards)

    @property
    def reward_std(self) -> float:
        mean = self.reward_mean
        var = sum((r - mean) ** 2 for r in self.rewards) / len(self.rewards)
        return math.sqrt(max(0.0, var))

    @property
    def binary_zero_variance(self) -> bool:
        """True iff every completion in the group passed or every completion failed."""
        return all(self.passed) or not any(self.passed)


@dataclass(frozen=True)
class FilteredBatchStats:
    """Outcome of dynamic zero-variance group filtering on a batch of groups."""

    valid_groups: tuple[RolloutGroup, ...]
    total_groups: int
    filtered_out: int
    raw_zero_var_frac: float
    binary_zero_var_frac: float


def filter_zero_variance_groups(
    groups: Sequence[RolloutGroup],
    *,
    filter_binary_zero_var: bool = True,
    min_reward_std: float = 1e-6,
) -> FilteredBatchStats:
    """Filter degenerate groups whose completions lack learning contrast.

    Under ``pass_gated`` rewards, an all-fail group can still have small residual
    partial-credit variance (0.1 * score). Setting ``filter_binary_zero_var=True``
    excludes all-fail and all-pass groups so gradient updates focus exclusively
    on groups with genuine pass/fail contrast.
    """
    if not groups:
        return FilteredBatchStats(
            valid_groups=(),
            total_groups=0,
            filtered_out=0,
            raw_zero_var_frac=0.0,
            binary_zero_var_frac=0.0,
        )
    valid: list[RolloutGroup] = []
    zero_std_count = 0
    binary_zero_count = 0
    for grp in groups:
        is_zero_std = grp.reward_std < min_reward_std
        is_binary_zero = grp.binary_zero_variance
        if is_zero_std:
            zero_std_count += 1
        if is_binary_zero:
            binary_zero_count += 1
        drop = is_zero_std or (filter_binary_zero_var and is_binary_zero)
        if not drop:
            valid.append(grp)
    total = len(groups)
    return FilteredBatchStats(
        valid_groups=tuple(valid),
        total_groups=total,
        filtered_out=total - len(valid),
        raw_zero_var_frac=zero_std_count / total,
        binary_zero_var_frac=binary_zero_count / total,
    )


def compute_group_advantages(
    rewards: Sequence[float],
    *,
    mode: str = "centered_unbiased",
    std_floor: float = 1e-4,
) -> list[float]:
    """Compute within-group advantages for one prompt group.

    - ``centered_unbiased`` (default, Dr.GRPO): ``r_i - mean(r)``. Eliminates
      gradient explosion when within-group std is tiny.
    - ``normalized``: ``(r_i - mean(r)) / max(std(r), std_floor)``.
    """
    if len(rewards) < 2:
        raise ValueError("Need at least 2 rewards to compute group advantages.")
    mean = sum(rewards) / len(rewards)
    centered = [float(r) - mean for r in rewards]
    if mode == "centered_unbiased":
        return centered
    if mode == "normalized":
        var = sum(c * c for c in centered) / len(centered)
        denom = max(math.sqrt(max(0.0, var)), std_floor)
        return [c / denom for c in centered]
    raise ValueError(f"Unknown advantage mode {mode!r}; expected 'centered_unbiased' or 'normalized'.")


def schulman_k3_kl_scalar(logp_policy: float, logp_ref: float) -> float:
    """Exact non-negative Schulman k3 KL estimator for one token."""
    diff = max(-20.0, min(20.0, logp_ref - logp_policy))
    return max(0.0, math.exp(diff) - diff - 1.0)


def schulman_k3_kl_mean(logp_policy: Sequence[float], logp_ref: Sequence[float]) -> float:
    """Mean non-negative Schulman k3 KL across valid completion tokens."""
    if len(logp_policy) != len(logp_ref) or not logp_policy:
        raise ValueError("logp_policy and logp_ref must be equal-length non-empty sequences.")
    total = sum(
        schulman_k3_kl_scalar(lp, lr)
        for lp, lr in zip(logp_policy, logp_ref, strict=True)
    )
    return total / len(logp_policy)


def adaptive_entropy_coef(
    rolling_entropy: float,
    *,
    base: float = 0.01,
    max_coef: float = 0.04,
    target_floor: float = 0.06,
    target_ceiling: float = 0.25,
) -> float:
    """Compute adaptive entropy regularization weight to prevent collapse or blow-up."""
    if rolling_entropy >= target_ceiling:
        return 0.0
    if rolling_entropy >= target_floor:
        return base
    # Linearly ramp from `base` at target_floor up to `max_coef` at 0.0 nats/token.
    deficit_ratio = max(0.0, min(1.0, (target_floor - rolling_entropy) / max(target_floor, 1e-6)))
    return base + deficit_ratio * (max_coef - base)


def asymmetric_clipped_surrogate_mean(
    logp_new: Sequence[float],
    logp_old: Sequence[float],
    token_advantages: Sequence[float],
    *,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
) -> float:
    """Token-averaged DAPO-style asymmetric clipped RL loss (to be minimized)."""
    n = len(logp_new)
    if not (n > 0 and len(logp_old) == n and len(token_advantages) == n):
        raise ValueError("logp_new, logp_old, and token_advantages must be equal-length non-empty.")
    total = 0.0
    for ln, lo, adv in zip(logp_new, logp_old, token_advantages, strict=True):
        ratio = math.exp(max(-20.0, min(20.0, ln - lo)))
        clipped = min(max(ratio, 1.0 - eps_low), 1.0 + eps_high)
        obj = min(ratio * adv, clipped * adv)
        total += -obj
    return total / n


def compute_rl_step_loss_torch(
    *,
    logp_new: Any,
    logp_old: Any,
    logp_ref: Any,
    token_entropy: Any,
    advantages: Any,
    completion_mask: Any,
    beta_kl: float = 0.04,
    entropy_coef: float = 0.01,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
) -> tuple[Any, dict[str, float]]:
    """Differentiable PyTorch token-mean RL + k3 KL - entropy loss for GPU training.

    ``logp_new``, ``logp_old``, ``logp_ref``, ``token_entropy``, and
    ``completion_mask`` have shape ``[B, T]``; ``advantages`` has shape ``[B]``
    or ``[B, 1]``.
    """
    import torch

    mask = completion_mask.to(dtype=logp_new.dtype)
    denom = mask.sum().clamp_min(1.0)
    adv = advantages.to(dtype=logp_new.dtype)
    if adv.ndim == 1:
        adv = adv.unsqueeze(-1)

    log_ratio = (logp_new - logp_old).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_loss = -(torch.minimum(surr1, surr2) * mask).sum() / denom

    ref_diff = (logp_ref - logp_new).clamp(-20.0, 20.0)
    kl_k3 = (torch.exp(ref_diff) - ref_diff - 1.0).clamp_min(0.0)
    mean_kl = (kl_k3 * mask).sum() / denom

    mean_entropy = (token_entropy.to(dtype=logp_new.dtype) * mask).sum() / denom
    total_loss = pg_loss + beta_kl * mean_kl - entropy_coef * mean_entropy

    clip_frac = (
        (((ratio < (1.0 - eps_low)) | (ratio > (1.0 + eps_high))).to(dtype=logp_new.dtype) * mask)
        .sum()
        / denom
    )
    metrics = {
        "pg_loss": float(pg_loss.detach().cpu()),
        "kl_to_parent": float(mean_kl.detach().cpu()),
        "policy_entropy": float(mean_entropy.detach().cpu()),
        "clip_fraction": float(clip_frac.detach().cpu()),
        "total_rl_loss": float(total_loss.detach().cpu()),
    }
    return total_loss, metrics


@dataclass(frozen=True)
class ReplayExample:
    """One verified SFT replay record (PlayWorld oracle or Phase-1 math)."""

    record_id: str
    source: str  # "playworld" or "p1_general"
    prompt: str
    response: str


class SupervisedReplayMixer:
    """Interleaves PlayWorld oracle SFT and Phase-1 math SFT with holdout exclusion."""

    def __init__(
        self,
        playworld_examples: Sequence[ReplayExample],
        p1_examples: Sequence[ReplayExample],
        *,
        p1_holdout_ids: set[str] | None = None,
        playworld_fraction: float = 0.70,
        seed: int = 42,
    ) -> None:
        if not playworld_examples:
            raise ValueError("SupervisedReplayMixer requires non-empty playworld_examples.")
        if not 0.0 <= playworld_fraction <= 1.0:
            raise ValueError("playworld_fraction must lie in [0, 1].")
        holdout = set(p1_holdout_ids or ())
        p1_overlap = {ex.record_id for ex in p1_examples} & holdout
        if p1_overlap:
            raise AxiomError(
                f"P1 holdout leakage detected in SFT replay pool: {sorted(p1_overlap)[:5]}"
            )
        self._pw = tuple(playworld_examples)
        self._p1 = tuple(p1_examples)
        self._pw_frac = playworld_fraction
        self._rng = random.Random(seed)

    def sample(self, batch_size: int) -> list[ReplayExample]:
        batch: list[ReplayExample] = []
        for _ in range(batch_size):
            use_pw = (not self._p1) or (self._rng.random() < self._pw_frac)
            pool = self._pw if use_pw else self._p1
            batch.append(self._rng.choice(pool))
        return batch
