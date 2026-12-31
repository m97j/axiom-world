"""End-to-end episode runner, frozen-manifest verification, and pilot aggregation.

Enforces fail-closed SHA-256 verification of frozen ``data/v3/feasibility_unit1``
manifests, zero-leakage actor views, mandatory pre-pilot format/sandbox gating,
and 100% CPU replay verification of every logged episode trace.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from axiom_world.v3_feasibility.baselines import DiagnosticActor
from axiom_world.v3_feasibility.bayesian_eig import compute_step_regret
from axiom_world.v3_feasibility.leakage_guard import LeakageGuard
from axiom_world.v3_feasibility.mechanisms import (
    DiagnosticEpisode,
    Observation,
    evaluate_mechanism,
    fingerprint_episodes,
)
from axiom_world.v3_feasibility.metrics import (
    EpisodeResult,
    StepTrace,
    evaluate_confirmatory_contrasts,
    replay_verify_episode_trace,
    score_held_out_predictions,
    summarize_condition_suite,
)
from axiom_world.v3_feasibility.sandbox import SafeHypothesisSandbox


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def load_frozen_suites(
    manifest_path: str | Path,
) -> tuple[dict[str, list[DiagnosticEpisode]], dict[str, Any]]:
    """Load frozen §13 suites and fail-closed verify every file & episode fingerprint."""
    mpath = Path(manifest_path)
    if not mpath.exists():
        raise FileNotFoundError(f"Missing frozen v3 feasibility manifest: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    base_dir = mpath.parent
    suites: dict[str, list[DiagnosticEpisode]] = {}

    for suite_name, meta in manifest["suites"].items():
        spath = base_dir / meta["filename"]
        if not spath.exists():
            raise FileNotFoundError(f"Missing frozen suite file: {spath}")
        actual_file_sha = _sha256_file(spath)
        if actual_file_sha != meta["file_sha256"]:
            raise RuntimeError(
                f"Frozen suite file SHA mismatch for {suite_name}: "
                f"{actual_file_sha} != {meta['file_sha256']}"
            )
        episodes: list[DiagnosticEpisode] = []
        for line in spath.read_text(encoding="utf-8").splitlines():
            if line.strip():
                episodes.append(DiagnosticEpisode.from_dict(json.loads(line)))
        if len(episodes) != int(meta["count"]):
            raise RuntimeError(
                f"Episode count mismatch for {suite_name}: {len(episodes)} != {meta['count']}"
            )
        actual_fp = fingerprint_episodes(episodes)
        if actual_fp != meta["episodes_fingerprint"]:
            raise RuntimeError(
                f"Episodes fingerprint mismatch for {suite_name}: "
                f"{actual_fp} != {meta['episodes_fingerprint']}"
            )
        suites[suite_name] = episodes
    return suites, manifest


def run_episode(
    episode: DiagnosticEpisode,
    actor: DiagnosticActor,
    sandbox: SafeHypothesisSandbox | None = None,
    *,
    episode_index: int = 0,
) -> EpisodeResult:
    """Execute one diagnostic episode under strict LeakageGuard + CPU replay verification."""
    sb = sandbox or SafeHypothesisSandbox()
    history: list[Observation] = list(episode.passive_observations)
    cand_map = {c.intervention_id: c for c in episode.candidate_interventions}

    def _audit(payload: str) -> None:
        LeakageGuard.assert_clean_payload(payload, episode)

    init_view = LeakageGuard.build_actor_view(
        episode, history, remaining_steps=episode.experiment_budget
    )
    actor.reset(
        init_view,
        episode_seed=episode_index + 1,
        payload_auditor=_audit,
        privileged_episode=episode if actor.privileged else None,
    )

    step_traces: list[StepTrace] = []
    parse_valid_all = True
    any_truncated = False
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_security_violations = 0
    total_proposed_hyps = 0
    total_syntax_valid_hyps = 0
    initial_consistent_distinct = False

    for step_idx in range(episode.experiment_budget):
        view = LeakageGuard.build_actor_view(
            episode,
            history,
            remaining_steps=episode.experiment_budget - step_idx,
        )
        action = actor.select_next_intervention(view, step_idx)
        chosen = cand_map.get(action.intervention_id)
        if chosen is None:
            # Fail-safe deterministic fallback while marking parse_valid=False
            chosen = min(
                episode.candidate_interventions, key=lambda c: (int(c.cost), c.intervention_id)
            )
            step_parse_valid = False
        else:
            step_parse_valid = bool(action.parse_valid)

        regret = compute_step_regret(episode, history, chosen)
        sim_out = evaluate_mechanism(
            episode.family_id,
            episode.true_mechanism_id,
            episode.public_state,
            episode.hidden_params,
            chosen.args,
        )

        # Hypothesis diagnostics
        hyps = action.hypotheses
        syn_valid_cnt = sum(1 for h in hyps if h.syntax_valid)
        cons_cnt = sum(1 for h in hyps if h.consistent)
        distinct_sigs = {h.signature for h in hyps if h.consistent and h.signature is not None}
        sec_viol_cnt = sum(1 for h in hyps if h.security_violation)

        if step_idx == 0 and len(distinct_sigs) >= 2:
            initial_consistent_distinct = True

        total_proposed_hyps += len(hyps)
        total_syntax_valid_hyps += syn_valid_cnt
        total_security_violations += sec_viol_cnt
        parse_valid_all = parse_valid_all and step_parse_valid
        any_truncated = any_truncated or bool(action.truncated)
        total_prompt_tokens += int(action.prompt_tokens)
        total_completion_tokens += int(action.completion_tokens)

        step_traces.append(
            StepTrace(
                step_index=step_idx,
                intervention_id=chosen.intervention_id,
                args=dict(chosen.args),
                cost=int(chosen.cost),
                output=int(sim_out),
                eig_bits=regret.chosen_eig_bits,
                eig_per_cost=regret.chosen_eig_per_cost,
                optimal_eig_bits=regret.optimal_eig_bits,
                optimal_eig_per_cost=regret.optimal_eig_per_cost,
                eig_regret_bits=regret.eig_regret_bits,
                eig_cost_regret=regret.eig_cost_regret,
                version_space_empty=regret.version_space_empty,
                parse_valid=step_parse_valid,
                truncated=bool(action.truncated),
                prompt_tokens=int(action.prompt_tokens),
                completion_tokens=int(action.completion_tokens),
                syntax_valid_hypotheses=syn_valid_cnt,
                consistent_hypotheses=cons_cnt,
                distinct_consistent_hypotheses=len(distinct_sigs),
                total_proposed_hypotheses=len(hyps),
                security_violations=sec_viol_cnt,
                ess=action.ess,
            )
        )
        history.append(
            Observation(
                intervention_id=chosen.intervention_id,
                args=dict(chosen.args),
                output=int(sim_out),
                cost=int(chosen.cost),
            )
        )

    final_view = LeakageGuard.build_actor_view(episode, history, remaining_steps=0)
    pred_res = actor.predict_held_out(final_view)
    parse_valid_all = parse_valid_all and bool(pred_res.parse_valid)
    any_truncated = any_truncated or bool(pred_res.truncated)
    total_prompt_tokens += int(pred_res.prompt_tokens)
    total_completion_tokens += int(pred_res.completion_tokens)

    held_acc, brier, overconf_wrong = score_held_out_predictions(
        episode.held_out_ground_truth,
        pred_res.predictions,
        pred_res.confidences,
    )
    mean_eig_regret = (
        sum(s.eig_regret_bits for s in step_traces) / len(step_traces) if step_traces else 0.0
    )
    mean_eig_cost_regret = (
        sum(s.eig_cost_regret for s in step_traces) / len(step_traces) if step_traces else 0.0
    )
    total_cost = sum(s.cost for s in step_traces)
    syntax_valid_rate = (
        total_syntax_valid_hyps / total_proposed_hyps if total_proposed_hyps > 0 else None
    )

    replay_ok, replay_mismatches = replay_verify_episode_trace(
        episode=episode,
        steps=step_traces,
        predictions=pred_res.predictions,
        confidences=pred_res.confidences,
        surviving_hypotheses=pred_res.surviving_hypotheses,
        surviving_weights=pred_res.surviving_weights,
        logged_held_out_acc=held_acc,
        logged_brier_score=brier,
        sandbox=sb,
    )

    return EpisodeResult(
        condition_id=actor.condition_id,
        privileged=bool(actor.privileged),
        episode_id=episode.episode_id,
        suite=episode.suite,
        family_id=episode.family_id,
        is_mechanism_shift=bool(episode.is_mechanism_shift),
        steps=tuple(step_traces),
        predictions=dict(pred_res.predictions),
        confidences=dict(pred_res.confidences),
        surviving_hypotheses=tuple(pred_res.surviving_hypotheses),
        surviving_weights=tuple(pred_res.surviving_weights),
        shift_detected=bool(pred_res.shift_detected),
        predicted_mechanism_id=pred_res.predicted_mechanism_id,
        held_out_acc=held_acc,
        brier_score=brier,
        overconfident_wrong_rate=overconf_wrong,
        mean_eig_regret=mean_eig_regret,
        mean_eig_cost_regret=mean_eig_cost_regret,
        total_experiment_cost=total_cost,
        initial_consistent_distinct=initial_consistent_distinct,
        syntax_valid_rate=syntax_valid_rate,
        total_security_violations=total_security_violations,
        parse_valid_all_calls=parse_valid_all,
        any_truncated=any_truncated,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        replay_exact_match=replay_ok,
        replay_mismatches=replay_mismatches,
    )


def evaluate_pre_pilot_gate(
    dev_results_by_condition: dict[str, list[EpisodeResult]],
    *,
    min_parse_valid_rate: float = 0.90,
    max_truncation_rate: float = 0.05,
    max_sandbox_security_violations: int = 0,
) -> dict[str, Any]:
    """Verify pre-registered pre-pilot format, truncation, and security gates on diag_dev_sanity."""
    per_condition: dict[str, Any] = {}
    all_passed = True
    for cond_id, results in dev_results_by_condition.items():
        n = len(results)
        parse_rate = sum(1 for r in results if r.parse_valid_all_calls) / n if n else 0.0
        trunc_rate = sum(1 for r in results if r.any_truncated) / n if n else 1.0
        sec_viols = sum(r.total_security_violations for r in results)
        replay_ok = all(r.replay_exact_match for r in results)
        passed = (
            n > 0
            and parse_rate >= min_parse_valid_rate
            and trunc_rate <= max_truncation_rate
            and sec_viols <= max_sandbox_security_violations
            and replay_ok
        )
        all_passed = all_passed and passed
        per_condition[cond_id] = {
            "n_episodes": n,
            "parse_valid_rate": round(parse_rate, 6),
            "truncation_rate": round(trunc_rate, 6),
            "security_violations": int(sec_viols),
            "all_replays_exact_match": replay_ok,
            "passed": passed,
        }
    return {
        "passed": all_passed,
        "thresholds": {
            "min_parse_valid_rate": min_parse_valid_rate,
            "max_truncation_rate": max_truncation_rate,
            "max_sandbox_security_violations": max_sandbox_security_violations,
        },
        "per_condition": per_condition,
    }


def aggregate_pilot_report(
    results_by_condition: dict[str, list[EpisodeResult]],
    episodes_by_id: dict[str, DiagnosticEpisode],
    *,
    manifest_fingerprint: str,
    bootstrap_resamples: int = 10000,
    permutation_iterations: int = 10000,
    holm_alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble the complete JSON summary report with Holm–Bonferroni contrasts and isolation flags."""
    suite_names = sorted({r.suite for res in results_by_condition.values() for r in res})
    by_condition_and_suite: dict[str, dict[str, Any]] = {}
    for cond_id, results in results_by_condition.items():
        cond_summary: dict[str, Any] = {
            "privileged": bool(results[0].privileged) if results else False,
            "suites": {},
        }
        for sname in suite_names:
            sub = [r for r in results if r.suite == sname]
            if sub:
                cond_summary["suites"][sname] = summarize_condition_suite(sub, episodes_by_id)
        by_condition_and_suite[cond_id] = cond_summary

    contrasts = evaluate_confirmatory_contrasts(
        results_by_condition,
        bootstrap_resamples=bootstrap_resamples,
        permutation_iterations=permutation_iterations,
        holm_alpha=holm_alpha,
        seed=seed,
    )
    all_replays_exact = all(
        r.replay_exact_match for res in results_by_condition.values() for r in res
    )
    total_sec_violations = sum(
        r.total_security_violations for res in results_by_condition.values() for r in res
    )
    return {
        "protocol_version": "v3-feasibility-unit1",
        "is_v3_completion_claim": False,
        "isolation": {
            "outside_v2_clb_scope": True,
            "modifies_playworld_v1": False,
            "modifies_v2_clb": False,
            "is_clb_distributed_rl": False,
        },
        "manifest_fingerprint": manifest_fingerprint,
        "all_replays_exact_match": all_replays_exact,
        "total_sandbox_security_violations": int(total_sec_violations),
        "conditions": by_condition_and_suite,
        "confirmatory_contrasts": contrasts,
    }


__all__ = [
    "aggregate_pilot_report",
    "evaluate_pre_pilot_gate",
    "load_frozen_suites",
    "run_episode",
]
