"""Paired statistical inference and multiplicity control for Protocol v2-IT.

Implements the exact pre-registered statistical procedures from
``docs/protocols/v2/v2_it_unit1_registration.md`` §6.2:
- Paired bootstrap confidence intervals (10,000 resamples)
- Two-sided paired sign-flip permutation p-values (10,000 iterations)
- Holm-Bonferroni family-wise error rate adjustment across primary contrasts
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

DEFAULT_RESAMPLES = 10_000


@dataclass(frozen=True)
class PairedContrastResult:
    """Paired episode-level comparison between method/stratum A and B."""

    contrast_id: str
    episodes: int
    mean_a: float
    mean_b: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    holm_adjusted_p: float | None = None
    significant_holm: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def paired_sign_flip_pvalue(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    iterations: int = DEFAULT_RESAMPLES,
    seed: int = 42,
) -> float:
    """Two-sided paired sign-flip permutation p-value with +1 continuity correction."""
    if len(values_a) != len(values_b) or not values_a:
        raise ValueError("Paired permutation test requires equal-length non-empty sequences.")
    diffs = [a - b for a, b in zip(values_a, values_b, strict=True)]
    observed = abs(sum(diffs))
    if observed == 0.0:
        return 1.0

    rng = random.Random(seed)
    extreme = 0
    for _ in range(iterations):
        signed_sum = 0.0
        for d in diffs:
            if d != 0.0:
                signed_sum += d if rng.getrandbits(1) else -d
        if abs(signed_sum) >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (iterations + 1)


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return ``(delta, ci_low, ci_high)`` for paired mean(A) - mean(B)."""
    if len(values_a) != len(values_b) or not values_a:
        raise ValueError("Paired bootstrap requires equal-length non-empty sequences.")
    diffs = [a - b for a, b in zip(values_a, values_b, strict=True)]
    n = len(diffs)
    point = sum(diffs) / n
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    low_idx = int((alpha / 2.0) * resamples)
    high_idx = min(resamples - 1, int((1.0 - alpha / 2.0) * resamples))
    return point, means[low_idx], means[high_idx]


def evaluate_paired_contrast(
    contrast_id: str,
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    alpha: float = 0.05,
    seed: int = 42,
) -> PairedContrastResult:
    """Compute paired point delta, 95% bootstrap CI, and sign-flip p-value."""
    delta, ci_low, ci_high = paired_bootstrap_ci(
        values_a, values_b, resamples=resamples, alpha=alpha, seed=seed
    )
    p_val = paired_sign_flip_pvalue(values_a, values_b, iterations=resamples, seed=seed)
    n = len(values_a)
    return PairedContrastResult(
        contrast_id=contrast_id,
        episodes=n,
        mean_a=round(sum(values_a) / n, 6),
        mean_b=round(sum(values_b) / n, 6),
        delta=round(delta, 6),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        p_value=round(p_val, 6),
    )


def apply_holm_bonferroni(
    results: Sequence[PairedContrastResult],
    *,
    alpha: float = 0.05,
) -> list[PairedContrastResult]:
    """Apply step-down Holm-Bonferroni adjustment across a family of contrasts."""
    m = len(results)
    if m == 0:
        return []
    indexed = sorted(enumerate(results), key=lambda pair: pair[1].p_value)
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, item) in enumerate(indexed):
        factor = m - rank
        adj = min(1.0, item.p_value * factor)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = round(running_max, 6)

    return [
        PairedContrastResult(
            contrast_id=item.contrast_id,
            episodes=item.episodes,
            mean_a=item.mean_a,
            mean_b=item.mean_b,
            delta=item.delta,
            ci_low=item.ci_low,
            ci_high=item.ci_high,
            p_value=item.p_value,
            holm_adjusted_p=adjusted[idx],
            significant_holm=adjusted[idx] < alpha,
        )
        for idx, item in enumerate(results)
    ]
