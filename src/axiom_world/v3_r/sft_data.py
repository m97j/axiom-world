"""Programmatic sandbox-verified SFT trace and RL prompt-pool builder for V3-R Unit 1.

Generates structured training records strictly from ``H_train`` (never touching
any ``v3-feasibility-unit1`` unseen family) using the exact prompt schema consumed
by ``ExecutableHypothesisLLMActor`` and verifies every emitted Python program
inside ``SafeHypothesisSandbox`` fail-closed at build time.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from typing import Any

from axiom_world.v3_feasibility.actors import _SANDBOX_PROMPT_RULES, _format_view_context
from axiom_world.v3_feasibility.leakage_guard import LeakageGuard
from axiom_world.v3_feasibility.mechanisms import (
    ActorObservationView,
    DiagnosticEpisode,
    Observation,
)
from axiom_world.v3_feasibility.sandbox import SafeHypothesisSandbox
from axiom_world.v3_r.leakage import assert_records_free_of_unseen_families
from axiom_world.v3_r.train_families import (
    TRAIN_FAMILY_NAMES,
    compute_any_cost_normalized_eig,
    compute_any_exact_posterior,
    evaluate_train_mechanism,
    get_train_family,
    get_train_reference_code,
)


def build_actor_view_any_v3(
    episode: DiagnosticEpisode,
    observed_history: tuple[Observation, ...] | list[Observation],
    remaining_steps: int,
) -> ActorObservationView:
    """Build zero-leakage ActorObservationView for either H_train or H_unseen episodes."""
    fam = get_train_family(episode.family_id)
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


def _best_eig_candidate_id(episode: DiagnosticEpisode, history: Sequence[Observation]) -> str:
    post, empty = compute_any_exact_posterior(episode.family_id, episode.public_state, list(history))
    seen = {o.intervention_id for o in history}
    unseen = [c for c in episode.candidate_interventions if c.intervention_id not in seen]
    pool = unseen if unseen else list(episode.candidate_interventions)
    if empty:
        return min(pool, key=lambda c: (int(c.cost), c.intervention_id)).intervention_id
    best_cand = pool[0]
    best_score = -1.0
    for cand in pool:
        score = compute_any_cost_normalized_eig(post, episode.family_id, episode.public_state, cand)
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12 and int(cand.cost) < int(best_cand.cost)
        ):
            best_score = score
            best_cand = cand
    if best_score <= 1e-12:
        return min(pool, key=lambda c: (int(c.cost), c.intervention_id)).intervention_id
    return best_cand.intervention_id


def _make_hypothesis_messages(
    view: ActorObservationView,
    *,
    min_count: int,
    revision_note: str = "",
) -> list[dict[str, str]]:
    """Construct exact messages matching ExecutableHypothesisLLMActor._propose_hypotheses."""
    return [
        {
            "role": "system",
            "content": (
                "You are a scientific world-model synthesis agent. Propose competing executable Python "
                "hypotheses consistent with all observed simulator outcomes. "
                + _SANDBOX_PROMPT_RULES
                + "\nReply ONLY with valid JSON: "
                '{"out_of_family": false, "fallback_intervention_id": "<id>", '
                '"hypotheses": ["def transition(state, intervention):\\n    return ..."]}.'
            ),
        },
        {
            "role": "user",
            "content": _format_view_context(view)
            + f"\nPropose at least {min_count} functionally distinct executable Python hypotheses "
            + "consistent with EVERY observed outcome above."
            + (f"\n{revision_note}" if revision_note else "")
            + "\nReply in JSON only.",
        },
    ]


def _simulate_active_prefix(
    episode: DiagnosticEpisode,
    n_steps: int,
) -> list[Observation]:
    """Run n_steps of exact cost-normalized EIG interventions to reach a realistic counterexample state."""
    history = list(episode.passive_observations)
    cand_map = {c.intervention_id: c for c in episode.candidate_interventions}
    for _ in range(n_steps):
        cid = _best_eig_candidate_id(episode, history)
        cand = cand_map[cid]
        out = evaluate_train_mechanism(
            episode.family_id, episode.true_mechanism_id, episode.public_state, {}, cand.args
        )
        history.append(
            Observation(
                intervention_id=cand.intervention_id,
                args=dict(cand.args),
                output=int(out),
                cost=int(cand.cost),
            )
        )
    return history


def build_sft_turns_from_episodes(
    episodes: Sequence[DiagnosticEpisode],
    sandbox: SafeHypothesisSandbox | None = None,
    *,
    seed: int = 20270101,
) -> list[dict[str, Any]]:
    """Build sandbox-verified multi-hypothesis synthesis, revision, and shift SFT turns."""
    sb = sandbox or SafeHypothesisSandbox()
    rng = random.Random(seed)
    turns: list[dict[str, Any]] = []

    for idx, ep in enumerate(episodes):
        if ep.family_id not in TRAIN_FAMILY_NAMES:
            raise RuntimeError(f"Illegal non-H_train family in SFT builder: {ep.family_id!r}")
        fam = get_train_family(ep.family_id)

        # Turn Type A: Initial multi-hypothesis synthesis on passive prefix D_0
        if not ep.is_mechanism_shift and (idx % 2 == 0):
            view0 = build_actor_view_any_v3(ep, ep.passive_observations, remaining_steps=ep.experiment_budget)
            messages = _make_hypothesis_messages(view0, min_count=3)
            LeakageGuard.assert_clean_payload(json.dumps(messages), ep)

            mids = list(fam.nominal_mechanism_ids)
            rng.shuffle(mids)
            codes = [get_train_reference_code(ep.family_id, m) for m in mids]
            obs_pairs = [(o.args, o.output) for o in ep.passive_observations]
            for code in codes:
                ok, status = sb.check_consistency(code, ep.public_state, obs_pairs)
                if not ok:
                    raise RuntimeError(f"SFT reference code failed sandbox check on {ep.episode_id}: {status}")

            best_cid = _best_eig_candidate_id(ep, ep.passive_observations)
            assistant_obj = {
                "out_of_family": False,
                "fallback_intervention_id": best_cid,
                "hypotheses": codes,
            }
            turns.append(
                {
                    "record_id": f"sft_init__{ep.episode_id}",
                    "source": "v3r_h_train",
                    "turn_type": "initial_synthesis",
                    "family_id": ep.family_id,
                    "messages": messages,
                    "assistant_response": json.dumps(assistant_obj, sort_keys=True),
                }
            )
            continue

        # Turn Type B: Counterexample-driven revision on nominal H_train episodes
        if not ep.is_mechanism_shift:
            n_active = 1 if (idx % 3 != 0) else 2
            hist = _simulate_active_prefix(ep, n_active)
            view_t = build_actor_view_any_v3(
                ep, hist, remaining_steps=max(0, ep.experiment_budget - n_active)
            )
            note = (
                "Previous hypotheses were falsified by the latest outcome; revise or synthesize "
                "new rules (including out-of-family rules if all nominal rules fail)."
            )
            messages = _make_hypothesis_messages(view_t, min_count=2, revision_note=note)
            LeakageGuard.assert_clean_payload(json.dumps(messages), ep)

            post, empty = compute_any_exact_posterior(ep.family_id, ep.public_state, hist)
            if empty:
                raise RuntimeError(f"Unexpected empty nominal posterior on {ep.episode_id}")
            surv_mids = [m for m, p in post.items() if p > 0.0]
            rng.shuffle(surv_mids)
            codes = [get_train_reference_code(ep.family_id, m) for m in surv_mids]
            obs_pairs = [(o.args, o.output) for o in hist]
            for code in codes:
                ok, status = sb.check_consistency(code, ep.public_state, obs_pairs)
                if not ok:
                    raise RuntimeError(f"SFT revision code failed sandbox check on {ep.episode_id}: {status}")

            best_cid = _best_eig_candidate_id(ep, hist)
            assistant_obj = {
                "out_of_family": False,
                "fallback_intervention_id": best_cid,
                "hypotheses": codes,
            }
            turns.append(
                {
                    "record_id": f"sft_rev__{ep.episode_id}",
                    "source": "v3r_h_train",
                    "turn_type": "counterexample_revision",
                    "family_id": ep.family_id,
                    "messages": messages,
                    "assistant_response": json.dumps(assistant_obj, sort_keys=True),
                }
            )
            continue

        # Turn Type C: Out-of-family mechanism shift calibration on H_train shifted episodes
        hist = _simulate_active_prefix(ep, 2)
        view_s = build_actor_view_any_v3(ep, hist, remaining_steps=max(0, ep.experiment_budget - 2))
        note = (
            "Previous hypotheses were falsified by the latest outcome; revise or synthesize "
            "new rules (including out-of-family rules if all nominal rules fail)."
        )
        messages = _make_hypothesis_messages(view_s, min_count=2, revision_note=note)
        LeakageGuard.assert_clean_payload(json.dumps(messages), ep)
        best_cid = _best_eig_candidate_id(ep, hist)

        # Balance 50% exact out-of-family code synthesis and 50% honest abstention (preserving shift calibration)
        if idx % 2 == 0:
            shifted_code = get_train_reference_code(ep.family_id, fam.shifted_mechanism_id)
            obs_pairs = [(o.args, o.output) for o in hist]
            ok, status = sb.check_consistency(shifted_code, ep.public_state, obs_pairs)
            if not ok:
                raise RuntimeError(f"SFT shifted code failed sandbox check on {ep.episode_id}: {status}")
            hyps = [shifted_code]
        else:
            hyps = []

        assistant_obj = {
            "out_of_family": True,
            "fallback_intervention_id": best_cid,
            "hypotheses": hyps,
        }
        turns.append(
            {
                "record_id": f"sft_shift__{ep.episode_id}",
                "source": "v3r_h_train",
                "turn_type": "mechanism_shift_calibration",
                "family_id": ep.family_id,
                "messages": messages,
                "assistant_response": json.dumps(assistant_obj, sort_keys=True),
            }
        )

    assert_records_free_of_unseen_families(turns)
    return turns


def build_rl_prompt_records(
    episodes: Sequence[DiagnosticEpisode],
    *,
    initial_fraction_of_nominal: float = 50.0 / 85.0,
) -> list[dict[str, Any]]:
    """Build H_train online RL rollout prompt records (prompt messages strictly separated from evaluator truth)."""
    # Pre-count nominal episodes per family so synth vs revision ratio matches exact pre-registration counts.
    nom_totals: dict[str, int] = {}
    for ep in episodes:
        if not ep.is_mechanism_shift:
            nom_totals[ep.family_id] = nom_totals.get(ep.family_id, 0) + 1
    nom_seen: dict[str, int] = {}

    records: list[dict[str, Any]] = []
    for ep in episodes:
        if ep.family_id not in TRAIN_FAMILY_NAMES:
            raise RuntimeError(f"Illegal non-H_train family in RL pool: {ep.family_id!r}")

        if ep.is_mechanism_shift:
            turn_type = "mechanism_shift_calibration"
            hist = _simulate_active_prefix(ep, 2)
            view = build_actor_view_any_v3(ep, hist, remaining_steps=max(0, ep.experiment_budget - 2))
            note = (
                "Previous hypotheses were falsified by the latest outcome; revise or synthesize "
                "new rules (including out-of-family rules if all nominal rules fail)."
            )
            messages = _make_hypothesis_messages(view, min_count=2, revision_note=note)
        else:
            f_idx = nom_seen.get(ep.family_id, 0)
            nom_seen[ep.family_id] = f_idx + 1
            n_init = int(round(nom_totals[ep.family_id] * initial_fraction_of_nominal))
            if f_idx < n_init:
                turn_type = "initial_synthesis"
                hist = list(ep.passive_observations)
                view = build_actor_view_any_v3(ep, hist, remaining_steps=ep.experiment_budget)
                messages = _make_hypothesis_messages(view, min_count=3)
            else:
                turn_type = "counterexample_revision"
                n_active = 1 if ((f_idx - n_init) % 2 == 0) else 2
                hist = _simulate_active_prefix(ep, n_active)
                view = build_actor_view_any_v3(
                    ep, hist, remaining_steps=max(0, ep.experiment_budget - n_active)
                )
                note = (
                    "Previous hypotheses were falsified by the latest outcome; revise or synthesize "
                    "new rules (including out-of-family rules if all nominal rules fail)."
                )
                messages = _make_hypothesis_messages(view, min_count=2, revision_note=note)

        LeakageGuard.assert_clean_payload(json.dumps(messages), ep)
        records.append(
            {
                "prompt_id": f"rl_{turn_type}__{ep.episode_id}",
                "turn_type": turn_type,
                "family_id": ep.family_id,
                "messages": messages,
                "observed_history": [o.to_dict() for o in hist],
                "episode": ep.to_dict(),
            }
        )

    assert_records_free_of_unseen_families([{"messages": r["messages"], "family_id": r["family_id"]} for r in records])
    return records


__all__ = [
    "build_actor_view_any_v3",
    "build_rl_prompt_records",
    "build_sft_turns_from_episodes",
]
