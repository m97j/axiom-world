"""Unified compute-performance Pareto analytics and AP-Q1..AP-Q5 confirmatory stats.

Places v2-AP online-RL endpoints and completed v2-IT Unit 1 decision-time anchors
on common compute axes (one-time training GPU-hours + per-query inference GPU-seconds)
and computes exact break-even query counts N* alongside Holm-Bonferroni confirmatory
hypothesis tests.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from axiom_world.inference_time.ledger import InferenceComputeLedger
from axiom_world.inference_time.stats import (
    PairedContrastResult,
    apply_holm_bonferroni,
    evaluate_paired_contrast,
)


@dataclass(frozen=True)
class ParetoPoint:
    """One (endpoint, search method) operating point on the unified compute ledger."""

    endpoint_id: str
    method: str
    budget: int
    train_gpu_hours: float
    infer_gpu_seconds_per_query: float
    pass_rate_all5: float
    pass_rate_comp_ood: float
    tokens_per_solved: float | None = None
    device: str = ""
    track: str = ""

    def total_gpu_seconds(self, queries: int) -> float:
        return self.train_gpu_hours * 3600.0 + queries * self.infer_gpu_seconds_per_query

    @property
    def label(self) -> str:
        return f"{self.endpoint_id}:{self.method}({self.budget})"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BreakEvenComparison:
    """Exact break-even query count N* between an AP RL strategy and a v2-IT anchor."""

    strategy_a: str
    strategy_b: str
    pass_a: float
    pass_b: float
    delta_pass: float
    train_gpu_hours_a: float
    train_gpu_hours_b: float
    infer_gpu_seconds_a: float
    infer_gpu_seconds_b: float
    regime: str  # "a_strictly_dominates", "b_strictly_dominates", "finite_breakeven", "tradeoff_no_crossover"
    break_even_queries: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_pareto_frontier(
    points: Sequence[ParetoPoint],
    *,
    query_horizon: int,
    metric: str = "pass_rate_all5",
) -> list[ParetoPoint]:
    """Return non-dominated operating points at a fixed deployment query horizon.

    Point A dominates B iff A has ``<= total_gpu_seconds(query_horizon)`` AND
    ``>= metric``, with at least one strict inequality.
    """
    if query_horizon < 0:
        raise ValueError("query_horizon must be >= 0.")
    if metric not in {"pass_rate_all5", "pass_rate_comp_ood"}:
        raise ValueError(f"Unsupported Pareto metric {metric!r}.")

    ordered = sorted(
        points,
        key=lambda p: (p.total_gpu_seconds(query_horizon), -getattr(p, metric)),
    )
    frontier: list[ParetoPoint] = []
    best_acc = -1.0
    for pt in ordered:
        acc = float(getattr(pt, metric))
        if acc > best_acc + 1e-12:
            frontier.append(pt)
            best_acc = acc
    return frontier


def compare_break_even(strategy_a: ParetoPoint, strategy_b: ParetoPoint) -> BreakEvenComparison:
    """Compute break-even query count N* where cumulative compute of A equals B.

    - If A has higher training cost and lower per-query inference cost than B,
      A becomes cheaper in total compute for all ``N > N*``.
    - If B has higher training cost and lower per-query inference cost than A,
      B becomes cheaper in total compute for all ``N > N*``.
    """
    dt_train = strategy_a.train_gpu_hours - strategy_b.train_gpu_hours
    dt_infer = strategy_a.infer_gpu_seconds_per_query - strategy_b.infer_gpu_seconds_per_query
    delta_pass = strategy_a.pass_rate_all5 - strategy_b.pass_rate_all5

    n_star: float | None = None
    if dt_train <= 0.0 and dt_infer <= 0.0 and delta_pass >= 0.0:
        regime = "a_strictly_dominates"
    elif dt_train >= 0.0 and dt_infer >= 0.0 and delta_pass <= 0.0:
        regime = "b_strictly_dominates"
    elif dt_train > 0.0 and dt_infer < 0.0:
        n_star = InferenceComputeLedger.break_even_queries(
            added_inference_gpu_seconds_per_query=-dt_infer,
            training_gpu_hours_delta=dt_train,
        )
        regime = "finite_breakeven_a_wins_large_n"
    elif dt_train < 0.0 and dt_infer > 0.0:
        n_star = InferenceComputeLedger.break_even_queries(
            added_inference_gpu_seconds_per_query=dt_infer,
            training_gpu_hours_delta=-dt_train,
        )
        regime = "finite_breakeven_b_wins_large_n"
    else:
        regime = "accuracy_compute_tradeoff"

    return BreakEvenComparison(
        strategy_a=strategy_a.label,
        strategy_b=strategy_b.label,
        pass_a=round(strategy_a.pass_rate_all5, 6),
        pass_b=round(strategy_b.pass_rate_all5, 6),
        delta_pass=round(delta_pass, 6),
        train_gpu_hours_a=round(strategy_a.train_gpu_hours, 4),
        train_gpu_hours_b=round(strategy_b.train_gpu_hours, 4),
        infer_gpu_seconds_a=round(strategy_a.infer_gpu_seconds_per_query, 4),
        infer_gpu_seconds_b=round(strategy_b.infer_gpu_seconds_per_query, 4),
        regime=regime,
        break_even_queries=round(n_star, 1) if n_star is not None else None,
    )


def run_ap_confirmatory_family(
    *,
    ap1_greedy_all5: Sequence[float],
    b6r_greedy_all5: Sequence[float],
    b4v2_greedy_all5: Sequence[float],
    ap1_greedy_comp_ood: Sequence[float],
    b4v2_greedy_comp_ood: Sequence[float],
    ap1_bon16_all5: Sequence[float],
    b6r_bon16_all5: Sequence[float],
    ap1_p1_holdout: Sequence[float],
    b4v2_p1_holdout: Sequence[float],
    resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> list[PairedContrastResult]:
    """Run the exact 5-contrast AP-Q1..AP-Q5 Holm-Bonferroni confirmatory family."""
    raw = [
        evaluate_paired_contrast(
            "AP-Q1_ap1_vs_b6r_greedy_all5",
            ap1_greedy_all5,
            b6r_greedy_all5,
            resamples=resamples,
            alpha=alpha,
            seed=seed,
        ),
        evaluate_paired_contrast(
            "AP-Q2_ap1_vs_b4v2_greedy_all5",
            ap1_greedy_all5,
            b4v2_greedy_all5,
            resamples=resamples,
            alpha=alpha,
            seed=seed,
        ),
        evaluate_paired_contrast(
            "AP-Q3_ap1_vs_b4v2_greedy_comp_ood",
            ap1_greedy_comp_ood,
            b4v2_greedy_comp_ood,
            resamples=resamples,
            alpha=alpha,
            seed=seed,
        ),
        evaluate_paired_contrast(
            "AP-Q4_ap1_vs_b6r_bon16_all5",
            ap1_bon16_all5,
            b6r_bon16_all5,
            resamples=resamples,
            alpha=alpha,
            seed=seed,
        ),
        evaluate_paired_contrast(
            "AP-Q5_ap1_vs_b4v2_p1_retention",
            ap1_p1_holdout,
            b4v2_p1_holdout,
            resamples=resamples,
            alpha=alpha,
            seed=seed,
        ),
    ]
    return apply_holm_bonferroni(raw, alpha=alpha)


@dataclass(frozen=True)
class SeedAggregateSummary:
    """Recipe-level multi-seed summary (mean, sample SD, sign consistency)."""

    metric_name: str
    seeds: tuple[int, ...]
    per_seed_a: dict[str, float]
    per_seed_b: dict[str, float]
    per_seed_delta: dict[str, float]
    mean_a: float
    sd_a: float
    mean_b: float
    sd_b: float
    mean_delta: float
    sd_delta: float
    positive_seeds: int
    negative_seeds: int
    sign_consistent: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mean_and_sample_sd(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        raise ValueError("Cannot aggregate empty seed sequence.")
    mean = sum(values) / n
    if n == 1:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return mean, math.sqrt(var)


def summarize_multi_seed_deltas(
    metric_name: str,
    per_seed_a: Mapping[int, float],
    per_seed_b: Mapping[int, float],
) -> SeedAggregateSummary:
    """Aggregate paired per-seed outcomes across a multi-seed recipe comparison."""
    seeds = tuple(sorted(per_seed_a))
    if not seeds or set(per_seed_a) != set(per_seed_b):
        raise ValueError("per_seed_a and per_seed_b must share the same non-empty seed keys.")
    vals_a = [float(per_seed_a[s]) for s in seeds]
    vals_b = [float(per_seed_b[s]) for s in seeds]
    deltas = [a - b for a, b in zip(vals_a, vals_b, strict=True)]
    mean_a, sd_a = _mean_and_sample_sd(vals_a)
    mean_b, sd_b = _mean_and_sample_sd(vals_b)
    mean_d, sd_d = _mean_and_sample_sd(deltas)
    pos = sum(1 for d in deltas if d > 1e-12)
    neg = sum(1 for d in deltas if d < -1e-12)
    return SeedAggregateSummary(
        metric_name=metric_name,
        seeds=seeds,
        per_seed_a={str(s): round(float(per_seed_a[s]), 6) for s in seeds},
        per_seed_b={str(s): round(float(per_seed_b[s]), 6) for s in seeds},
        per_seed_delta={str(s): round(float(per_seed_a[s]) - float(per_seed_b[s]), 6) for s in seeds},
        mean_a=round(mean_a, 6),
        sd_a=round(sd_a, 6),
        mean_b=round(mean_b, 6),
        sd_b=round(sd_b, 6),
        mean_delta=round(mean_d, 6),
        sd_delta=round(sd_d, 6),
        positive_seeds=pos,
        negative_seeds=neg,
        sign_consistent=(pos == len(seeds)) or (neg == len(seeds)),
    )


def run_ap1b_fresh_seed_confirmatory_family(
    *,
    ap1_bon4_all5_fresh: Sequence[float],
    b4v2_bon4_all5_fresh: Sequence[float],
    ap1_bon4_comp_ood_fresh: Sequence[float],
    b4v2_bon4_comp_ood_fresh: Sequence[float],
    ap1_bon16_all5_fresh: Sequence[float],
    b4v2_bon16_all5_fresh: Sequence[float],
    b6r_bon16_all5_repeated: Sequence[float],
    ap1_p1_holdout_fresh: Sequence[float],
    b4v2_p1_holdout_fresh: Sequence[float],
    resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> list[PairedContrastResult]:
    """Run the pre-registered 5-contrast Unit 1b primary family strictly on fresh seeds {43, 44}."""
    raw = [
        evaluate_paired_contrast(
            "AP1b-Q1a_ap1_vs_b4v2_bon4_all5_fresh_s43_s44",
            ap1_bon4_all5_fresh,
            b4v2_bon4_all5_fresh,
            resamples=resamples,
            alpha=alpha,
            seed=seed,
        ),
        evaluate_paired_contrast(
            "AP1b-Q1b_ap1_vs_b4v2_bon4_comp_ood_fresh_s43_s44",
            ap1_bon4_comp_ood_fresh,
            b4v2_bon4_comp_ood_fresh,
            resamples=resamples,
            alpha=alpha,
            seed=seed,
        ),
        evaluate_paired_contrast(
            "AP1b-Q1c_ap1_vs_b4v2_bon16_all5_fresh_s43_s44",
            ap1_bon16_all5_fresh,
            b4v2_bon16_all5_fresh,
            resamples=resamples,
            alpha=alpha,
            seed=seed,
        ),
        evaluate_paired_contrast(
            "AP1b-Q2_ap1_vs_b6r_bon16_all5_fresh_s43_s44",
            ap1_bon16_all5_fresh,
            b6r_bon16_all5_repeated,
            resamples=resamples,
            alpha=alpha,
            seed=seed,
        ),
        evaluate_paired_contrast(
            "AP1b-Q3_ap1_vs_b4v2_p1_retention_fresh_s43_s44",
            ap1_p1_holdout_fresh,
            b4v2_p1_holdout_fresh,
            resamples=resamples,
            alpha=alpha,
            seed=seed,
        ),
    ]
    return apply_holm_bonferroni(raw, alpha=alpha)


def run_ap1b_sensitivity_family(
    *,
    relaxed_greedy_all5: Sequence[float],
    b4v2_greedy_all5: Sequence[float],
    ap1_s42_greedy_all5: Sequence[float],
    relaxed_bon16_all5: Sequence[float],
    ap1_s42_bon16_all5: Sequence[float],
    relaxed_p1_holdout: Sequence[float],
    b4v2_p1_holdout: Sequence[float],
    resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> list[PairedContrastResult]:
    """Run the separate 4-contrast Holm-Bonferroni family for the Unit 1b relaxed-KL arm."""
    raw = [
        evaluate_paired_contrast(
            "AP1b-S1_relaxed_vs_b4v2_greedy_all5_s42",
            relaxed_greedy_all5,
            b4v2_greedy_all5,
            resamples=resamples,
            alpha=alpha,
            seed=seed,
        ),
        evaluate_paired_contrast(
            "AP1b-S2_relaxed_vs_ap1_greedy_all5_s42",
            relaxed_greedy_all5,
            ap1_s42_greedy_all5,
            resamples=resamples,
            alpha=alpha,
            seed=seed,
        ),
        evaluate_paired_contrast(
            "AP1b-S3_relaxed_vs_ap1_bon16_all5_s42",
            relaxed_bon16_all5,
            ap1_s42_bon16_all5,
            resamples=resamples,
            alpha=alpha,
            seed=seed,
        ),
        evaluate_paired_contrast(
            "AP1b-S4_relaxed_vs_b4v2_p1_retention_s42",
            relaxed_p1_holdout,
            b4v2_p1_holdout,
            resamples=resamples,
            alpha=alpha,
            seed=seed,
        ),
    ]
    return apply_holm_bonferroni(raw, alpha=alpha)
