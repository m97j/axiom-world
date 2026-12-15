"""Unified inference and training compute accounting and degeneracy analytics.

Tracks per-episode inference resources (prefill tokens, generated tokens,
accelerator time, and deterministic verifier calls) alongside one-time endpoint
training compute so that inference-time scaling can be compared against
post-training on a common compute ledger, including break-even query counts.

Also provides exact analytical formulas for binary-verifier GRPO zero-variance
groups and SMC particle survival / effective sample size.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class EpisodeComputeRecord:
    """Immutable compute and outcome ledger record for one evaluated episode."""

    episode_id: str
    suite: str
    endpoint_id: str
    method: str
    particle_budget: int
    privileged: bool
    passed: bool
    verifier_score: float
    reason_code: str
    prefill_tokens: int
    generated_tokens: int
    accelerator_seconds: float
    verifier_calls: int
    final_ess: float | None = None
    min_ess_fraction: float | None = None
    resample_count: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prefill_tokens + self.generated_tokens


@dataclass(frozen=True)
class TrainingComputeRecord:
    """One-time post-training compute reported separately beside inference cost."""

    endpoint_id: str
    training_gpu_hours: float
    gpu_type: str
    notes: str = ""

    @property
    def training_gpu_seconds(self) -> float:
        return self.training_gpu_hours * 3600.0


@dataclass(frozen=True)
class StratumSummary:
    """Aggregated performance and compute metrics for one fixed-model stratum."""

    endpoint_id: str
    method: str
    particle_budget: int
    suite: str
    privileged: bool
    episodes: int
    passed_count: int
    pass_rate: float
    mean_verifier_score: float
    mean_prefill_tokens: float
    mean_generated_tokens: float
    mean_total_tokens: float
    mean_accelerator_seconds: float
    mean_verifier_calls: float
    total_tokens: int
    total_accelerator_seconds: float
    total_verifier_calls: int
    tokens_per_solved_episode: float | None
    gpu_seconds_per_solved_episode: float | None
    mean_min_ess_fraction: float | None


@dataclass(frozen=True)
class BinaryVerifierDegeneracyMetrics:
    """Exact degeneracy statistics for a binary verifier potential in {0, 1}.

    Let ``p = P_{y ~ q}(pass(y) = 1)`` be the proposal pass probability for a
    fixed prompt. Under binary terminal reward / potential:

    - A GRPO group of size ``G`` has zero reward variance iff all ``G`` samples
      pass or all ``G`` fail: ``p^G + (1 - p)^G``.
    - An independent ``N``-particle terminal SMC / importance-sampling set
      collapses (zero total weight) with probability ``(1 - p)^N`` and survives
      with probability ``1 - (1 - p)^N``.
    - Given ``K ~ Binomial(N, p)`` passing particles with equal weight ``1/K``,
      ``ESS = K`` for ``K >= 1`` and ``0`` for ``K = 0``. Hence unconditional
      ``E[ESS] = N * p`` and conditional ``E[ESS | K >= 1] = N * p / (1 - (1 - p)^N)``.
    """

    pass_prob: float
    group_size: int
    num_particles: int
    grpo_all_fail_prob: float
    grpo_all_pass_prob: float
    grpo_zero_variance_prob: float
    smc_collapse_prob: float
    smc_survival_prob: float
    smc_unconditional_expected_ess: float
    smc_conditional_expected_ess: float
    smc_expected_ess_fraction: float


def compute_binary_verifier_degeneracy(
    pass_prob: float,
    *,
    group_size: int = 8,
    num_particles: int = 16,
) -> BinaryVerifierDegeneracyMetrics:
    """Compute exact GRPO zero-variance and SMC degeneracy probabilities."""
    if not 0.0 <= pass_prob <= 1.0:
        raise ValueError(f"pass_prob must be in [0, 1], got {pass_prob}.")
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2, got {group_size}.")
    if num_particles < 1:
        raise ValueError(f"num_particles must be >= 1, got {num_particles}.")

    fail_prob = 1.0 - pass_prob
    grpo_all_fail = fail_prob**group_size
    grpo_all_pass = pass_prob**group_size
    grpo_zero_var = grpo_all_fail + grpo_all_pass

    smc_collapse = fail_prob**num_particles
    smc_survival = 1.0 - smc_collapse
    unconditional_ess = num_particles * pass_prob
    conditional_ess = unconditional_ess / smc_survival if smc_survival > 0.0 else 0.0

    return BinaryVerifierDegeneracyMetrics(
        pass_prob=pass_prob,
        group_size=group_size,
        num_particles=num_particles,
        grpo_all_fail_prob=grpo_all_fail,
        grpo_all_pass_prob=grpo_all_pass,
        grpo_zero_variance_prob=grpo_zero_var,
        smc_collapse_prob=smc_collapse,
        smc_survival_prob=smc_survival,
        smc_unconditional_expected_ess=unconditional_ess,
        smc_conditional_expected_ess=conditional_ess,
        smc_expected_ess_fraction=pass_prob,
    )


class InferenceComputeLedger:
    """Accumulates per-episode inference records and training compute anchors."""

    def __init__(self) -> None:
        self._records: list[EpisodeComputeRecord] = []
        self._training: dict[str, TrainingComputeRecord] = {}

    def record_episode(self, record: EpisodeComputeRecord) -> None:
        self._records.append(record)

    def register_training_compute(self, record: TrainingComputeRecord) -> None:
        self._training[record.endpoint_id] = record

    @property
    def records(self) -> tuple[EpisodeComputeRecord, ...]:
        return tuple(self._records)

    @property
    def training_records(self) -> dict[str, TrainingComputeRecord]:
        return dict(self._training)

    def summarize(self) -> list[StratumSummary]:
        grouped: dict[tuple[str, str, int, str, bool], list[EpisodeComputeRecord]] = defaultdict(
            list
        )
        for rec in self._records:
            key = (rec.endpoint_id, rec.method, rec.particle_budget, rec.suite, rec.privileged)
            grouped[key].append(rec)

        summaries: list[StratumSummary] = []
        for (endpoint_id, method, budget, suite, privileged), items in sorted(grouped.items()):
            count = len(items)
            passed_count = sum(1 for item in items if item.passed)
            total_prefill = sum(item.prefill_tokens for item in items)
            total_generated = sum(item.generated_tokens for item in items)
            total_tokens = total_prefill + total_generated
            total_seconds = sum(item.accelerator_seconds for item in items)
            total_verifier = sum(item.verifier_calls for item in items)
            ess_values = [item.min_ess_fraction for item in items if item.min_ess_fraction is not None]

            summaries.append(
                StratumSummary(
                    endpoint_id=endpoint_id,
                    method=method,
                    particle_budget=budget,
                    suite=suite,
                    privileged=privileged,
                    episodes=count,
                    passed_count=passed_count,
                    pass_rate=passed_count / count,
                    mean_verifier_score=sum(item.verifier_score for item in items) / count,
                    mean_prefill_tokens=total_prefill / count,
                    mean_generated_tokens=total_generated / count,
                    mean_total_tokens=total_tokens / count,
                    mean_accelerator_seconds=total_seconds / count,
                    mean_verifier_calls=total_verifier / count,
                    total_tokens=total_tokens,
                    total_accelerator_seconds=total_seconds,
                    total_verifier_calls=total_verifier,
                    tokens_per_solved_episode=(
                        total_tokens / passed_count if passed_count > 0 else None
                    ),
                    gpu_seconds_per_solved_episode=(
                        total_seconds / passed_count if passed_count > 0 else None
                    ),
                    mean_min_ess_fraction=(
                        sum(ess_values) / len(ess_values) if ess_values else None
                    ),
                )
            )
        return summaries

    @staticmethod
    def break_even_queries(
        *,
        added_inference_gpu_seconds_per_query: float,
        training_gpu_hours_delta: float,
    ) -> float | None:
        """Compute query count where cumulative added inference equals training delta.

        Returns ``None`` if either delta is non-positive (no finite break-even).
        """
        if added_inference_gpu_seconds_per_query <= 0.0 or training_gpu_hours_delta <= 0.0:
            return None
        return (training_gpu_hours_delta * 3600.0) / added_inference_gpu_seconds_per_query

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "training_compute": {k: asdict(v) for k, v in sorted(self._training.items())},
            "summaries": [asdict(summary) for summary in self.summarize()],
            "episode_count": len(self._records),
        }
