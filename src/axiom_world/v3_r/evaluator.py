"""Unified 4-axis evaluator, CPU replay verifier, parity gate, and Holm–Bonferroni tests for V3-R Unit 1.

Supports both ``H_train`` (``val_v3r_dev``, ``eval_v3r_id``) and untouched frozen
``H_unseen`` (``eval_v3_unseen_family``, ``eval_v3_mechanism_shift``) without
modifying any ``v3_feasibility`` module or frozen suite file.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import Any

from axiom_world.v3_feasibility.actors import execute_hypotheses_for_held_out
from axiom_world.v3_feasibility.baselines import (
    DiagnosticActor,
    HeldOutPredictionResult,
    StepAction,
)
from axiom_world.v3_feasibility.leakage_guard import LeakageGuard
from axiom_world.v3_feasibility.mechanisms import (
    ActorObservationView,
    DiagnosticEpisode,
    Observation,
)
from axiom_world.v3_feasibility.metrics import (
    EpisodeResult,
    StepTrace,
    holm_bonferroni_adjust,
    paired_bootstrap_ci,
    paired_sign_flip_permutation_p,
    score_held_out_predictions,
    summarize_condition_suite,
)
from axiom_world.v3_feasibility.sandbox import SafeHypothesisSandbox
from axiom_world.v3_r.train_families import (
    compute_any_cost_normalized_eig,
    compute_any_exact_posterior,
    compute_any_posterior_predictive,
    compute_any_step_regret,
    evaluate_any_v3_mechanism,
    get_any_v3_family,
)


def _build_any_actor_view(
    episode: DiagnosticEpisode,
    observed_history: Sequence[Observation],
    remaining_steps: int,
) -> ActorObservationView:
    fam = get_any_v3_family(episode.family_id)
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


def _posterior_predict_any_v3(view: ActorObservationView) -> HeldOutPredictionResult:
    post, empty = compute_any_exact_posterior(view.family_id, view.public_state, list(view.observed_history))
    preds: dict[str, int] = {}
    probs: dict[str, dict[int, float]] = {}
    confs: dict[str, float] = {}
    if empty:
        fam = get_any_v3_family(view.family_id)
        for h_spec in view.held_out_interventions:
            outs = sorted(
                evaluate_any_v3_mechanism(view.family_id, mid, view.public_state, {}, h_spec.args)
                for mid in fam.nominal_mechanism_ids
            )
            med = outs[len(outs) // 2]
            preds[h_spec.intervention_id] = int(med)
            probs[h_spec.intervention_id] = {int(med): 0.25}
            confs[h_spec.intervention_id] = 0.25
        return HeldOutPredictionResult(preds, probs, confs, shift_detected=True)

    best_mid = max(sorted(post.keys()), key=lambda m: post[m])
    for h_spec in view.held_out_interventions:
        dist = compute_any_posterior_predictive(post, view.family_id, view.public_state, h_spec.args)
        top_out = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        preds[h_spec.intervention_id] = int(top_out)
        probs[h_spec.intervention_id] = {int(k): float(v) for k, v in dist.items()}
        confs[h_spec.intervention_id] = float(dist[top_out])
    return HeldOutPredictionResult(
        preds,
        probs,
        confs,
        shift_detected=False,
        predicted_mechanism_id=best_mid if post[best_mid] > 0.999 else None,
    )


class ActiveSysIdAnyV3Actor:
    """Non-privileged exact Bayesian EIG/cost reference supporting both H_train and H_unseen."""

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

    def select_next_intervention(self, view: ActorObservationView, step_index: int) -> StepAction:
        del step_index
        post, empty = compute_any_exact_posterior(view.family_id, view.public_state, list(view.observed_history))
        seen = {o.intervention_id for o in view.observed_history}
        unseen = [c for c in view.candidate_interventions if c.intervention_id not in seen]
        pool = unseen if unseen else list(view.candidate_interventions)
        if empty:
            best = min(pool, key=lambda c: (int(c.cost), c.intervention_id))
            return StepAction(intervention_id=best.intervention_id, stated_out_of_family=True)

        best_cand = view.candidate_interventions[0]
        best_score = -1.0
        for cand in view.candidate_interventions:
            score = compute_any_cost_normalized_eig(post, view.family_id, view.public_state, cand)
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12 and int(cand.cost) < int(best_cand.cost)
            ):
                best_score = score
                best_cand = cand
        if best_score <= 1e-12:
            best_cand = min(pool, key=lambda c: (int(c.cost), c.intervention_id))
        return StepAction(intervention_id=best_cand.intervention_id, stated_out_of_family=False)

    def predict_held_out(self, view: ActorObservationView) -> HeldOutPredictionResult:
        return _posterior_predict_any_v3(view)


class RandomAnyV3Actor:
    """Seed-pinned random intervention baseline supporting both H_train and H_unseen."""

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

    def select_next_intervention(self, view: ActorObservationView, step_index: int) -> StepAction:
        del step_index
        seen = {o.intervention_id for o in view.observed_history}
        unseen = [c for c in view.candidate_interventions if c.intervention_id not in seen]
        pool = unseen if unseen else list(view.candidate_interventions)
        choice = self._rng.choice(pool)
        _, empty = compute_any_exact_posterior(view.family_id, view.public_state, list(view.observed_history))
        return StepAction(intervention_id=choice.intervention_id, stated_out_of_family=empty)

    def predict_held_out(self, view: ActorObservationView) -> HeldOutPredictionResult:
        return _posterior_predict_any_v3(view)


def replay_verify_v3r_episode(
    episode: DiagnosticEpisode,
    steps: Sequence[StepTrace],
    predictions: dict[str, int],
    confidences: dict[str, float],
    surviving_hypotheses: Sequence[str],
    surviving_weights: Sequence[float],
    logged_held_out_acc: float,
    logged_brier_score: float,
    sandbox: SafeHypothesisSandbox,
) -> tuple[bool, tuple[str, ...]]:
    """Independently replay simulator outcomes, EIG regret, and sandbox hypotheses on CPU."""
    mismatches: list[str] = []
    cand_map = {c.intervention_id: c for c in episode.candidate_interventions}
    history: list[Observation] = list(episode.passive_observations)

    for st in steps:
        cand = cand_map.get(st.intervention_id)
        if cand is None:
            mismatches.append(f"step {st.step_index}: unknown intervention_id {st.intervention_id!r}")
            continue
        reg = compute_any_step_regret(episode, history, cand)
        if abs(reg.eig_regret_bits - st.eig_regret_bits) > 1e-5:
            mismatches.append(f"step {st.step_index}: eig_regret mismatch")
        if abs(reg.eig_cost_regret - st.eig_cost_regret) > 1e-5:
            mismatches.append(f"step {st.step_index}: eig_cost_regret mismatch")
        sim_out = evaluate_any_v3_mechanism(
            episode.family_id, episode.true_mechanism_id, episode.public_state, {}, cand.args
        )
        if int(sim_out) != int(st.output):
            mismatches.append(f"step {st.step_index}: simulator output mismatch")
        history.append(
            Observation(cand.intervention_id, dict(cand.args), int(sim_out), int(cand.cost))
        )

    if surviving_hypotheses:
        obs_pairs = [(o.args, o.output) for o in history]
        for idx, code in enumerate(surviving_hypotheses):
            ok, status = sandbox.check_consistency(code, episode.public_state, obs_pairs)
            if not ok:
                mismatches.append(f"surviving hypothesis #{idx} replay failed: {status.error_kind}")
        view = _build_any_actor_view(episode, history, remaining_steps=0)
        re_preds, _, re_confs, _ = execute_hypotheses_for_held_out(
            list(surviving_hypotheses), list(surviving_weights), view, sandbox
        )
        for hid, re_val in re_preds.items():
            if predictions.get(hid) != re_val:
                mismatches.append(f"held-out replay prediction mismatch on {hid}")
            if abs(float(re_confs.get(hid, -1.0)) - float(confidences.get(hid, -2.0))) > 1e-5:
                mismatches.append(f"held-out replay confidence mismatch on {hid}")

    re_acc, re_brier, _ = score_held_out_predictions(
        episode.held_out_ground_truth, predictions, confidences
    )
    if abs(re_acc - logged_held_out_acc) > 1e-5:
        mismatches.append("held_out_acc mismatch")
    if abs(re_brier - logged_brier_score) > 1e-5:
        mismatches.append("brier_score mismatch")
    return len(mismatches) == 0, tuple(mismatches)


def run_v3r_episode(
    episode: DiagnosticEpisode,
    actor: DiagnosticActor,
    sandbox: SafeHypothesisSandbox | None = None,
    *,
    episode_index: int = 0,
    condition_override: str | None = None,
) -> EpisodeResult:
    """Run one episode on either H_train or H_unseen with zero-leakage and CPU replay."""
    sb = sandbox or SafeHypothesisSandbox()
    history: list[Observation] = list(episode.passive_observations)
    cand_map = {c.intervention_id: c for c in episode.candidate_interventions}

    def _audit(payload: str) -> None:
        LeakageGuard.assert_clean_payload(payload, episode)

    init_view = _build_any_actor_view(episode, history, remaining_steps=episode.experiment_budget)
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
    total_proposed = 0
    total_syntax_valid = 0
    initial_consistent_distinct = False

    for step_idx in range(episode.experiment_budget):
        view = _build_any_actor_view(
            episode, history, remaining_steps=episode.experiment_budget - step_idx
        )
        action = actor.select_next_intervention(view, step_idx)
        chosen = cand_map.get(action.intervention_id)
        if chosen is None:
            chosen = min(episode.candidate_interventions, key=lambda c: (int(c.cost), c.intervention_id))
            step_parse_valid = False
        else:
            step_parse_valid = bool(action.parse_valid)

        regret = compute_any_step_regret(episode, history, chosen)
        sim_out = evaluate_any_v3_mechanism(
            episode.family_id, episode.true_mechanism_id, episode.public_state, {}, chosen.args
        )

        hyps = action.hypotheses
        syn_cnt = sum(1 for h in hyps if h.syntax_valid)
        cons_cnt = sum(1 for h in hyps if h.consistent)
        dist_sigs = {h.signature for h in hyps if h.consistent and h.signature is not None}
        sec_cnt = sum(1 for h in hyps if h.security_violation)
        if step_idx == 0 and len(dist_sigs) >= 2:
            initial_consistent_distinct = True

        total_proposed += len(hyps)
        total_syntax_valid += syn_cnt
        total_security_violations += sec_cnt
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
                syntax_valid_hypotheses=syn_cnt,
                consistent_hypotheses=cons_cnt,
                distinct_consistent_hypotheses=len(dist_sigs),
                total_proposed_hypotheses=len(hyps),
                security_violations=sec_cnt,
                ess=action.ess,
            )
        )
        history.append(Observation(chosen.intervention_id, dict(chosen.args), int(sim_out), int(chosen.cost)))

    final_view = _build_any_actor_view(episode, history, remaining_steps=0)
    pred_res = actor.predict_held_out(final_view)
    parse_valid_all = parse_valid_all and bool(pred_res.parse_valid)
    any_truncated = any_truncated or bool(pred_res.truncated)
    total_prompt_tokens += int(pred_res.prompt_tokens)
    total_completion_tokens += int(pred_res.completion_tokens)

    held_acc, brier, overconf_wrong = score_held_out_predictions(
        episode.held_out_ground_truth, pred_res.predictions, pred_res.confidences
    )
    mean_eig_regret = sum(s.eig_regret_bits for s in step_traces) / len(step_traces) if step_traces else 0.0
    mean_eig_cost_regret = (
        sum(s.eig_cost_regret for s in step_traces) / len(step_traces) if step_traces else 0.0
    )
    total_cost = sum(s.cost for s in step_traces)
    syn_rate = total_syntax_valid / total_proposed if total_proposed > 0 else None

    replay_ok, replay_mm = replay_verify_v3r_episode(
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
        condition_id=condition_override or actor.condition_id,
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
        syntax_valid_rate=syn_rate,
        total_security_violations=total_security_violations,
        parse_valid_all_calls=parse_valid_all,
        any_truncated=any_truncated,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        replay_exact_match=replay_ok,
        replay_mismatches=replay_mm,
    )


def evaluate_serving_parity_gate(
    dev_results: Sequence[EpisodeResult],
    *,
    merge_adapter: bool,
    min_parse_valid_rate: float = 0.90,
    max_truncation_rate: float = 0.05,
) -> dict[str, Any]:
    """Fail-closed unmerged PEFT BF16 serving parity & determinism gate on val_v3r_dev."""
    n = len(dev_results)
    parse_rate = sum(1 for r in dev_results if r.parse_valid_all_calls) / n if n else 0.0
    trunc_rate = sum(1 for r in dev_results if r.any_truncated) / n if n else 1.0
    sec_viols = sum(r.total_security_violations for r in dev_results)
    replay_ok = all(r.replay_exact_match for r in dev_results)
    passed = (
        not merge_adapter
        and n > 0
        and parse_rate >= min_parse_valid_rate
        and trunc_rate <= max_truncation_rate
        and sec_viols == 0
        and replay_ok
    )
    return {
        "passed": passed,
        "merge_adapter": bool(merge_adapter),
        "n_episodes": n,
        "parse_valid_rate": round(parse_rate, 6),
        "truncation_rate": round(trunc_rate, 6),
        "security_violations": int(sec_viols),
        "all_replays_exact_match": replay_ok,
    }


def _paired_episode_contrast(
    contrast_id: str,
    res_a: Sequence[EpisodeResult],
    res_b: Sequence[EpisodeResult],
    suites: tuple[str, ...],
    metric_attr: str,
    direction: str,
    *,
    bootstrap_resamples: int,
    permutation_iterations: int,
    seed: int,
) -> tuple[dict[str, Any], float]:
    map_a = {r.episode_id: r for r in res_a if r.suite in suites}
    map_b = {r.episode_id: r for r in res_b if r.suite in suites}
    common = sorted(set(map_a) & set(map_b))
    if not common:
        return {"contrast_id": contrast_id, "status": "missing_paired_episodes"}, 1.0
    xs = [float(getattr(map_a[i], metric_attr)) for i in common]
    ys = [float(getattr(map_b[i], metric_attr)) for i in common]
    diff, lo, hi = paired_bootstrap_ci(xs, ys, n_resamples=bootstrap_resamples, seed=seed)
    p_raw = paired_sign_flip_permutation_p(xs, ys, n_permutations=permutation_iterations, seed=seed + 7)
    row = {
        "contrast_id": contrast_id,
        "suites": list(suites),
        "metric": metric_attr,
        "direction": direction,
        "n_paired": len(common),
        "mean_a": round(sum(xs) / len(xs), 6),
        "mean_b": round(sum(ys) / len(ys), 6),
        "mean_diff_a_minus_b": diff,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "p_raw": p_raw,
        "status": "computed",
    }
    return row, p_raw


def evaluate_v3r_confirmatory_family(
    results_by_arm: dict[str, list[EpisodeResult]],
    *,
    p1_correct_by_arm: dict[str, list[float]] | None = None,
    bootstrap_resamples: int = 10000,
    permutation_iterations: int = 10000,
    holm_alpha: float = 0.05,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute the 6-slot Holm–Bonferroni primary confirmatory family (V3R-Q1..Q5)."""
    unseen = ("diag_in_family", "diag_cost_asymmetric")
    rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []

    ep_specs = [
        ("V3R-Q1_rl_vs_base_unseen_family_heldout_acc", "V3R-RL", "V3R-Base", unseen, "held_out_acc", "higher_is_better"),
        ("V3R-Q2a_rl_vs_sft_unseen_family_heldout_acc", "V3R-RL", "V3R-SFT", unseen, "held_out_acc", "higher_is_better"),
        ("V3R-Q2b_rl_vs_random_unseen_family_eig_cost_regret", "V3R-RL", "random_experiment", unseen, "mean_eig_cost_regret", "lower_is_better"),
        ("V3R-Q3_rl_vs_base_id_heldout_acc", "V3R-RL", "V3R-Base", ("eval_v3r_id",), "held_out_acc", "higher_is_better"),
        ("V3R-Q4_rl_vs_base_mechanism_shift_brier", "V3R-RL", "V3R-Base", ("diag_mechanism_shift",), "brier_score", "lower_is_better"),
    ]
    for idx, (cid, a_key, b_key, suites, attr, direction) in enumerate(ep_specs):
        row, p_raw = _paired_episode_contrast(
            cid,
            results_by_arm.get(a_key, ()),
            results_by_arm.get(b_key, ()),
            suites,
            attr,
            direction,
            bootstrap_resamples=bootstrap_resamples,
            permutation_iterations=permutation_iterations,
            seed=seed + idx * 101,
        )
        if cid.startswith("V3R-Q4") and row.get("status") == "computed":
            shift_rl = [r for r in results_by_arm.get("V3R-RL", ()) if r.suite == "diag_mechanism_shift"]
            overconf = (
                sum(r.overconfident_wrong_rate for r in shift_rl) / len(shift_rl) if shift_rl else 1.0
            )
            row["rl_overconfident_wrong_rate"] = round(overconf, 6)
            row["non_inferiority_preserved"] = bool(
                row["mean_diff_a_minus_b"] <= 0.05 and overconf <= 0.05
            )
        rows.append(row)
        raw_ps.append(p_raw)

    # Slot 6: V3R-Q5 general P1 math holdout preservation
    p1_map = p1_correct_by_arm or {}
    if "V3R-RL" in p1_map and "V3R-Base" in p1_map and len(p1_map["V3R-RL"]) == len(p1_map["V3R-Base"]) > 0:
        xs = [float(x) for x in p1_map["V3R-RL"]]
        ys = [float(y) for y in p1_map["V3R-Base"]]
        diff, lo, hi = paired_bootstrap_ci(xs, ys, n_resamples=bootstrap_resamples, seed=seed + 505)
        p_raw = paired_sign_flip_permutation_p(xs, ys, n_permutations=permutation_iterations, seed=seed + 512)
        rows.append(
            {
                "contrast_id": "V3R-Q5_rl_vs_base_p1_math_retention",
                "suites": ["p1_holdout_500"],
                "metric": "exact_match_acc",
                "direction": "non_inferior_preserve",
                "n_paired": len(xs),
                "mean_a": round(sum(xs) / len(xs), 6),
                "mean_b": round(sum(ys) / len(ys), 6),
                "mean_diff_a_minus_b": diff,
                "ci95_lo": lo,
                "ci95_hi": hi,
                "p_raw": p_raw,
                "non_inferiority_preserved": bool(diff >= -0.030),
                "status": "computed",
            }
        )
        raw_ps.append(p_raw)
    else:
        rows.append({"contrast_id": "V3R-Q5_rl_vs_base_p1_math_retention", "status": "missing_p1_scores"})
        raw_ps.append(1.0)

    adj_ps = holm_bonferroni_adjust(raw_ps)
    for row, p_adj in zip(rows, adj_ps, strict=True):
        row["p_holm"] = p_adj
        row["holm_alpha"] = holm_alpha
        row["significant_at_alpha"] = bool(row.get("status") == "computed" and p_adj < holm_alpha)
    return rows


def summarize_v3r_arm(
    results: Sequence[EpisodeResult],
    episodes_by_id: dict[str, DiagnosticEpisode],
) -> dict[str, Any]:
    """Summarize one arm across all evaluated suites with explicit surv_ge1 coverage."""
    suites_present = sorted({r.suite for r in results})
    out: dict[str, Any] = {}
    for sname in suites_present:
        sub = [r for r in results if r.suite == sname]
        base_stats = summarize_condition_suite(sub, episodes_by_id)
        base_stats["surv_ge1_rate"] = round(
            sum(1 for r in sub if len(r.surviving_hypotheses) >= 1) / len(sub), 6
        )
        out[sname] = base_stats
    return out


__all__ = [
    "ActiveSysIdAnyV3Actor",
    "RandomAnyV3Actor",
    "evaluate_serving_parity_gate",
    "evaluate_v3r_confirmatory_family",
    "replay_verify_v3r_episode",
    "run_v3r_episode",
    "summarize_v3r_arm",
]
