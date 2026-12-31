"""Exact enumerable Bayesian posterior and cost-normalized EIG reference.

Provides zero-approximation mathematical references over finite hypothesis
families ``H_F`` (``docs/roadmap.md`` §13).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from axiom_world.v3_feasibility.mechanisms import (
    DiagnosticEpisode,
    InterventionSpec,
    Observation,
    evaluate_mechanism,
    get_family,
)


def shannon_entropy_bits(probs: dict[Any, float]) -> float:
    """Exact Shannon entropy in bits over a discrete probability map."""
    h = 0.0
    for p in probs.values():
        if p > 0.0:
            h -= p * math.log2(p)
    return max(0.0, h)


def compute_exact_posterior(
    family_id: str,
    public_state: dict[str, Any],
    hidden_params: dict[str, Any],
    observations: tuple[Observation, ...] | list[Observation],
) -> tuple[dict[str, float], bool]:
    """Compute exact Bayesian posterior P*(h | D_t) over nominal family H_F.

    Returns ``(posterior_dict, version_space_empty)``. When all nominal
    hypotheses in ``H_F`` are falsified (e.g., under ``diag_mechanism_shift``),
    returns uniform zeros and ``version_space_empty = True``.
    """
    fam = get_family(family_id)
    consistent: list[str] = []
    for mid in fam.nominal_mechanism_ids:
        ok = True
        for obs in observations:
            pred = evaluate_mechanism(family_id, mid, public_state, hidden_params, obs.args)
            if pred != obs.output:
                ok = False
                break
        if ok:
            consistent.append(mid)
    if not consistent:
        return dict.fromkeys(fam.nominal_mechanism_ids, 0.0), True
    w = 1.0 / len(consistent)
    return {mid: (w if mid in consistent else 0.0) for mid in fam.nominal_mechanism_ids}, False


def compute_posterior_predictive(
    posterior: dict[str, float],
    family_id: str,
    public_state: dict[str, Any],
    hidden_params: dict[str, Any],
    intervention_args: dict[str, Any],
) -> dict[int, float]:
    """Exact predictive distribution p_t(o | a) = sum_h P*(h | D_t) 1[h(a)=o]."""
    dist: dict[int, float] = {}
    for mid, prob in posterior.items():
        if prob <= 0.0:
            continue
        out = evaluate_mechanism(family_id, mid, public_state, hidden_params, intervention_args)
        dist[out] = dist.get(out, 0.0) + prob
    return dist


def compute_eig_bits(
    posterior: dict[str, float],
    family_id: str,
    public_state: dict[str, Any],
    hidden_params: dict[str, Any],
    intervention_args: dict[str, Any],
) -> float:
    """Exact Expected Information Gain EIG(a; D_t) in bits for deterministic h."""
    if sum(posterior.values()) <= 0.0:
        return 0.0
    pred = compute_posterior_predictive(
        posterior, family_id, public_state, hidden_params, intervention_args
    )
    return shannon_entropy_bits(pred)


def compute_cost_normalized_eig(
    posterior: dict[str, float],
    family_id: str,
    public_state: dict[str, Any],
    hidden_params: dict[str, Any],
    intervention: InterventionSpec,
) -> float:
    """Exact cost-normalized Expected Information Gain EIG(a; D_t) / c(a)."""
    cost = max(1, int(intervention.cost))
    return compute_eig_bits(
        posterior, family_id, public_state, hidden_params, intervention.args
    ) / float(cost)


@dataclass(frozen=True)
class StepRegretRecord:
    """Exact step-level EIG and cost-normalized EIG regret against optimal choice."""

    chosen_id: str
    chosen_cost: int
    chosen_eig_bits: float
    chosen_eig_per_cost: float
    optimal_eig_bits: float
    optimal_eig_per_cost: float
    optimal_id: str
    eig_regret_bits: float
    eig_cost_regret: float
    version_space_empty: bool


def compute_step_regret(
    episode: DiagnosticEpisode,
    observations_before_step: tuple[Observation, ...] | list[Observation],
    chosen: InterventionSpec,
) -> StepRegretRecord:
    """Score one experiment choice strictly against the exact enumerable EIG reference."""
    post, empty = compute_exact_posterior(
        episode.family_id,
        episode.public_state,
        episode.hidden_params,
        observations_before_step,
    )
    if empty:
        return StepRegretRecord(
            chosen_id=chosen.intervention_id,
            chosen_cost=int(chosen.cost),
            chosen_eig_bits=0.0,
            chosen_eig_per_cost=0.0,
            optimal_eig_bits=0.0,
            optimal_eig_per_cost=0.0,
            optimal_id=chosen.intervention_id,
            eig_regret_bits=0.0,
            eig_cost_regret=0.0,
            version_space_empty=True,
        )

    best_eig = -1.0
    best_eig_cost = -1.0
    best_id = episode.candidate_interventions[0].intervention_id
    for cand in episode.candidate_interventions:
        e = compute_eig_bits(post, episode.family_id, episode.public_state, episode.hidden_params, cand.args)
        ec = e / float(max(1, int(cand.cost)))
        best_eig = max(best_eig, e)
        if ec > best_eig_cost + 1e-12:
            best_eig_cost = ec
            best_id = cand.intervention_id

    chosen_eig = compute_eig_bits(
        post, episode.family_id, episode.public_state, episode.hidden_params, chosen.args
    )
    chosen_ec = chosen_eig / float(max(1, int(chosen.cost)))
    return StepRegretRecord(
        chosen_id=chosen.intervention_id,
        chosen_cost=int(chosen.cost),
        chosen_eig_bits=round(chosen_eig, 6),
        chosen_eig_per_cost=round(chosen_ec, 6),
        optimal_eig_bits=round(best_eig, 6),
        optimal_eig_per_cost=round(best_eig_cost, 6),
        optimal_id=best_id,
        eig_regret_bits=round(max(0.0, best_eig - chosen_eig), 6),
        eig_cost_regret=round(max(0.0, best_eig_cost - chosen_ec), 6),
        version_space_empty=False,
    )


class ExactBayesianReference:
    """Helper wrapping exact posterior updates and optimal EIG/cost queries."""

    def __init__(self, episode: DiagnosticEpisode) -> None:
        self.episode = episode

    def posterior(self, observations: tuple[Observation, ...] | list[Observation]) -> tuple[dict[str, float], bool]:
        return compute_exact_posterior(
            self.episode.family_id,
            self.episode.public_state,
            self.episode.hidden_params,
            observations,
        )

    def select_best_intervention(
        self, observations: tuple[Observation, ...] | list[Observation]
    ) -> InterventionSpec:
        post, empty = self.posterior(observations)
        if empty:
            return self.episode.candidate_interventions[0]
        best_cand = self.episode.candidate_interventions[0]
        best_score = -1.0
        for cand in self.episode.candidate_interventions:
            score = compute_cost_normalized_eig(
                post,
                self.episode.family_id,
                self.episode.public_state,
                self.episode.hidden_params,
                cand,
            )
            if score > best_score + 1e-12:
                best_score = score
                best_cand = cand
        return best_cand
