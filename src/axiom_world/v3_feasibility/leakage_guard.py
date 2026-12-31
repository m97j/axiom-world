"""Fail-closed information-access and anti-leakage boundary for §13 actors.

Enforces ``docs/roadmap.md`` §13: the evaluator may know the true hidden
mechanism, while the actor must never receive it through prompts, views,
logs, generated code, or adapter metadata.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from axiom_world.v3_feasibility.mechanisms import (
    ActorObservationView,
    DiagnosticEpisode,
    Observation,
    get_family,
)


class LeakageViolationError(RuntimeError):
    """Raised fail-closed whenever evaluator-only secrets leak toward an actor."""


_FORBIDDEN_KEY_NAMES: frozenset[str] = frozenset(
    {
        "true_mechanism_id",
        "hidden_params",
        "held_out_ground_truth",
        "is_mechanism_shift",
        "suite",
    }
)

_FORBIDDEN_SUITE_TOKENS: tuple[str, ...] = (
    "diag_in_family",
    "diag_cost_asymmetric",
    "diag_mechanism_shift",
    "diag_dev_sanity",
    "mechanism_shift",
)


class LeakageGuard:
    """Constructs sanitized actor views and verifies zero secret leakage."""

    @staticmethod
    def anonymize_episode_id(episode_id: str) -> str:
        return "ep_" + hashlib.sha256(episode_id.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def build_actor_view(
        episode: DiagnosticEpisode,
        observed_history: tuple[Observation, ...] | list[Observation],
        remaining_steps: int,
    ) -> ActorObservationView:
        fam = get_family(episode.family_id)
        view = ActorObservationView(
            actor_episode_token=LeakageGuard.anonymize_episode_id(episode.episode_id),
            family_id=episode.family_id,
            interface_description=fam.interface_description,
            public_state=dict(episode.public_state),
            candidate_interventions=episode.candidate_interventions,
            observed_history=tuple(observed_history),
            remaining_steps=int(remaining_steps),
            held_out_interventions=episode.held_out_interventions,
        )
        LeakageGuard.assert_clean_payload(view.to_dict(), episode)
        return view

    @staticmethod
    def forbidden_tokens_for_episode(episode: DiagnosticEpisode) -> tuple[str, ...]:
        tokens = [
            episode.true_mechanism_id,
            episode.episode_id,
            "true_mechanism_id",
            "hidden_params",
            "held_out_ground_truth",
            "is_mechanism_shift",
            "shifted_",
            *_FORBIDDEN_SUITE_TOKENS,
        ]
        return tuple(dict.fromkeys(t for t in tokens if t))

    @staticmethod
    def assert_clean_payload(payload: Any, episode: DiagnosticEpisode) -> None:
        if isinstance(payload, dict):
            for k in payload:
                if str(k) in _FORBIDDEN_KEY_NAMES:
                    raise LeakageViolationError(f"Evaluator-only key {k!r} leaked into actor payload")
            serialized = json.dumps(payload, sort_keys=True)
        else:
            serialized = str(payload)

        for tok in LeakageGuard.forbidden_tokens_for_episode(episode):
            if tok in serialized:
                raise LeakageViolationError(
                    f"Secret token {tok!r} leaked into actor payload for {episode.episode_id}"
                )
