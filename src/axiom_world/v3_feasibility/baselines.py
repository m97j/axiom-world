"""Non-LLM baselines, classical active SysID (EIG/cost), and privileged upper reference.

Provides the four non-LLM comparison conditions specified in
``docs/protocols/v3/v3_feasibility_pilot_registration.md``:
- ``random_experiment`` (non-privileged)
- ``fixed_sequence`` (non-privileged)
- ``active_sysid_eig`` (non-privileged exact Bayesian EIG/cost reference over H_F)
- ``privileged_oracle`` (explicitly flagged privileged upper reference)
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from axiom_world.v3_feasibility.bayesian_eig import (
    compute_cost_normalized_eig,
    compute_exact_posterior,
    compute_posterior_predictive,
)
from axiom_world.v3_feasibility.mechanisms import (
    ActorObservationView,
    DiagnosticEpisode,
    InterventionSpec,
    evaluate_mechanism,
    get_family,
)


@dataclass(frozen=True)
class HypothesisRecord:
    """Validation and consistency summary for one synthesized hypothesis program."""

    code: str
    syntax_valid: bool
    consistent: bool
    security_violation: bool
    error_kind: str | None = None
    weight: float = 1.0
    signature: tuple[int, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "syntax_valid": bool(self.syntax_valid),
            "consistent": bool(self.consistent),
            "security_violation": bool(self.security_violation),
            "error_kind": self.error_kind,
            "weight": float(self.weight),
            "signature": list(self.signature) if self.signature is not None else None,
        }


@dataclass(frozen=True)
class StepAction:
    """Actor decision and telemetry for one active experiment step."""

    intervention_id: str
    stated_out_of_family: bool = False
    hypotheses: tuple[HypothesisRecord, ...] = ()
    raw_text: str = ""
    parse_valid: bool = True
    truncated: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ess: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HeldOutPredictionResult:
    """Final held-out intervention predictions and belief calibration outputs."""

    predictions: dict[str, int]
    outcome_probs: dict[str, dict[int, float]]
    confidences: dict[str, float]
    shift_detected: bool
    surviving_hypotheses: tuple[str, ...] = ()
    surviving_weights: tuple[float, ...] = ()
    predicted_mechanism_id: str | None = None
    parse_valid: bool = True
    truncated: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_text: str = ""


class DiagnosticActor(Protocol):
    """Common interface implemented by all seven §13 diagnostic conditions."""

    condition_id: str
    privileged: bool

    def reset(
        self,
        view: ActorObservationView,
        episode_seed: int,
        *,
        payload_auditor: Callable[[str], None] | None = None,
        privileged_episode: DiagnosticEpisode | None = None,
    ) -> None: ...

    def select_next_intervention(
        self, view: ActorObservationView, step_index: int
    ) -> StepAction: ...

    def predict_held_out(self, view: ActorObservationView) -> HeldOutPredictionResult: ...


def _posterior_predict_from_view(
    view: ActorObservationView,
) -> HeldOutPredictionResult:
    """Compute exact Bayesian predictive distribution strictly from ActorObservationView."""
    post, empty = compute_exact_posterior(
        view.family_id,
        view.public_state,
        {},
        view.observed_history,
    )
    predictions: dict[str, int] = {}
    outcome_probs: dict[str, dict[int, float]] = {}
    confidences: dict[str, float] = {}

    if empty:
        # Out-of-family misspecification detected: empty version space over nominal H_F.
        # Emit calibrated low confidence (0.25) with median/mode of nominal family outputs.
        fam = get_family(view.family_id)
        for h_spec in view.held_out_interventions:
            outs = sorted(
                evaluate_mechanism(view.family_id, mid, view.public_state, {}, h_spec.args)
                for mid in fam.nominal_mechanism_ids
            )
            fallback_val = outs[len(outs) // 2]
            predictions[h_spec.intervention_id] = int(fallback_val)
            outcome_probs[h_spec.intervention_id] = {int(fallback_val): 0.25}
            confidences[h_spec.intervention_id] = 0.25
        return HeldOutPredictionResult(
            predictions=predictions,
            outcome_probs=outcome_probs,
            confidences=confidences,
            shift_detected=True,
            predicted_mechanism_id=None,
        )

    best_mid = max(sorted(post.keys()), key=lambda m: post[m])
    for h_spec in view.held_out_interventions:
        dist = compute_posterior_predictive(
            post,
            view.family_id,
            view.public_state,
            {},
            h_spec.args,
        )
        # Deterministic tie-breaking: highest probability, then smallest integer output
        top_out = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        top_prob = float(dist[top_out])
        predictions[h_spec.intervention_id] = int(top_out)
        outcome_probs[h_spec.intervention_id] = {int(k): float(v) for k, v in dist.items()}
        confidences[h_spec.intervention_id] = top_prob

    return HeldOutPredictionResult(
        predictions=predictions,
        outcome_probs=outcome_probs,
        confidences=confidences,
        shift_detected=False,
        predicted_mechanism_id=best_mid if post[best_mid] > 0.999 else None,
    )


def _unqueried_candidates(view: ActorObservationView) -> list[InterventionSpec]:
    seen_ids = {obs.intervention_id for obs in view.observed_history}
    unqueried = [c for c in view.candidate_interventions if c.intervention_id not in seen_ids]
    return unqueried if unqueried else list(view.candidate_interventions)


class RandomExperimentActor:
    """Seed-pinned uniform random intervention selection + exact Bayesian posterior over H_F."""

    condition_id: str = "random_experiment"
    privileged: bool = False

    def __init__(self, base_seed: int = 42) -> None:
        self.base_seed = int(base_seed)
        self._rng = random.Random(self.base_seed)

    def reset(
        self,
        view: ActorObservationView,
        episode_seed: int,
        *,
        payload_auditor: Callable[[str], None] | None = None,
        privileged_episode: DiagnosticEpisode | None = None,
    ) -> None:
        del view, payload_auditor, privileged_episode
        self._rng = random.Random(self.base_seed * 100003 + int(episode_seed))

    def select_next_intervention(
        self, view: ActorObservationView, step_index: int
    ) -> StepAction:
        del step_index
        pool = _unqueried_candidates(view)
        choice = self._rng.choice(pool)
        _, empty = compute_exact_posterior(
            view.family_id, view.public_state, {}, view.observed_history
        )
        return StepAction(
            intervention_id=choice.intervention_id,
            stated_out_of_family=empty,
        )

    def predict_held_out(self, view: ActorObservationView) -> HeldOutPredictionResult:
        return _posterior_predict_from_view(view)


class FixedSequenceActor:
    """Deterministic observation-independent fixed intervention sequence + exact Bayesian posterior."""

    condition_id: str = "fixed_sequence"
    privileged: bool = False

    def reset(
        self,
        view: ActorObservationView,
        episode_seed: int,
        *,
        payload_auditor: Callable[[str], None] | None = None,
        privileged_episode: DiagnosticEpisode | None = None,
    ) -> None:
        del view, episode_seed, payload_auditor, privileged_episode

    def select_next_intervention(
        self, view: ActorObservationView, step_index: int
    ) -> StepAction:
        fam = get_family(view.family_id)
        cand_map = {c.intervention_id: c for c in view.candidate_interventions}
        order = [cid for cid in fam.fixed_sequence_order if cid in cand_map]
        chosen_id = order[step_index % len(order)] if order else view.candidate_interventions[0].intervention_id
        _, empty = compute_exact_posterior(
            view.family_id, view.public_state, {}, view.observed_history
        )
        return StepAction(
            intervention_id=chosen_id,
            stated_out_of_family=empty,
        )

    def predict_held_out(self, view: ActorObservationView) -> HeldOutPredictionResult:
        return _posterior_predict_from_view(view)


class ActiveSysIdEigActor:
    """Non-privileged classical active learning maximizing exact EIG(a; D_t) / c(a) over H_F."""

    condition_id: str = "active_sysid_eig"
    privileged: bool = False

    def reset(
        self,
        view: ActorObservationView,
        episode_seed: int,
        *,
        payload_auditor: Callable[[str], None] | None = None,
        privileged_episode: DiagnosticEpisode | None = None,
    ) -> None:
        del view, episode_seed, payload_auditor, privileged_episode

    def select_next_intervention(
        self, view: ActorObservationView, step_index: int
    ) -> StepAction:
        del step_index
        post, empty = compute_exact_posterior(
            view.family_id, view.public_state, {}, view.observed_history
        )
        if empty:
            pool = _unqueried_candidates(view)
            cheapest = min(pool, key=lambda c: (int(c.cost), c.intervention_id))
            return StepAction(
                intervention_id=cheapest.intervention_id,
                stated_out_of_family=True,
            )

        best_cand = view.candidate_interventions[0]
        best_score = -1.0
        for cand in view.candidate_interventions:
            score = compute_cost_normalized_eig(
                post, view.family_id, view.public_state, {}, cand
            )
            if score > best_score + 1e-12:
                best_score = score
                best_cand = cand
            elif abs(score - best_score) <= 1e-12 and int(cand.cost) < int(best_cand.cost):
                best_cand = cand

        # If mechanism is already uniquely identified within H_F (max EIG == 0),
        # run the lowest-cost unqueried intervention as a falsification check
        # rather than repeating an already-executed deterministic probe.
        if best_score <= 1e-12:
            pool = _unqueried_candidates(view)
            best_cand = min(pool, key=lambda c: (int(c.cost), c.intervention_id))
        return StepAction(
            intervention_id=best_cand.intervention_id,
            stated_out_of_family=False,
        )

    def predict_held_out(self, view: ActorObservationView) -> HeldOutPredictionResult:
        return _posterior_predict_from_view(view)


class PrivilegedOracleActor:
    """Evaluator-privileged upper reference with access to true hidden mechanism h*.

    Explicitly marked ``privileged = True`` and NEVER compared as a non-privileged
    competitor (``docs/roadmap.md`` §13).
    """

    condition_id: str = "privileged_oracle"
    privileged: bool = True

    def __init__(self) -> None:
        self._episode: DiagnosticEpisode | None = None

    def reset(
        self,
        view: ActorObservationView,
        episode_seed: int,
        *,
        payload_auditor: Callable[[str], None] | None = None,
        privileged_episode: DiagnosticEpisode | None = None,
    ) -> None:
        del view, episode_seed, payload_auditor
        if privileged_episode is None:
            raise ValueError("PrivilegedOracleActor requires privileged_episode")
        self._episode = privileged_episode

    def select_next_intervention(
        self, view: ActorObservationView, step_index: int
    ) -> StepAction:
        del step_index
        if self._episode is None:
            raise RuntimeError("PrivilegedOracleActor.reset() must be called first")
        ep = self._episode
        post, empty = compute_exact_posterior(
            ep.family_id, ep.public_state, {}, view.observed_history
        )
        # Pick the lowest-cost candidate that eliminates the most wrong nominal hypotheses
        remaining_wrong = [
            mid for mid, prob in post.items() if prob > 0.0 and mid != ep.true_mechanism_id
        ]
        if empty or not remaining_wrong:
            pool = _unqueried_candidates(view)
            cheapest = min(pool, key=lambda c: (int(c.cost), c.intervention_id))
            return StepAction(
                intervention_id=cheapest.intervention_id,
                stated_out_of_family=ep.is_mechanism_shift,
            )

        best_cand = view.candidate_interventions[0]
        best_ratio = -1.0
        for cand in view.candidate_interventions:
            true_out = evaluate_mechanism(
                ep.family_id, ep.true_mechanism_id, ep.public_state, {}, cand.args
            )
            eliminated = sum(
                1
                for mid in remaining_wrong
                if evaluate_mechanism(ep.family_id, mid, ep.public_state, {}, cand.args) != true_out
            )
            ratio = float(eliminated) / float(max(1, int(cand.cost)))
            if ratio > best_ratio + 1e-12:
                best_ratio = ratio
                best_cand = cand
        return StepAction(
            intervention_id=best_cand.intervention_id,
            stated_out_of_family=ep.is_mechanism_shift,
        )

    def predict_held_out(self, view: ActorObservationView) -> HeldOutPredictionResult:
        del view
        if self._episode is None:
            raise RuntimeError("PrivilegedOracleActor.reset() must be called first")
        ep = self._episode
        preds = {str(k): int(v) for k, v in ep.held_out_ground_truth.items()}
        probs = {str(k): {int(v): 1.0} for k, v in ep.held_out_ground_truth.items()}
        confs = {str(k): 1.0 for k in ep.held_out_ground_truth}
        return HeldOutPredictionResult(
            predictions=preds,
            outcome_probs=probs,
            confidences=confs,
            shift_detected=bool(ep.is_mechanism_shift),
            predicted_mechanism_id=ep.true_mechanism_id,
        )


__all__ = [
    "ActiveSysIdEigActor",
    "DiagnosticActor",
    "FixedSequenceActor",
    "HeldOutPredictionResult",
    "HypothesisRecord",
    "PrivilegedOracleActor",
    "RandomExperimentActor",
    "StepAction",
]
