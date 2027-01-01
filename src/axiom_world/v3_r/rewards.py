"""Non-learned exact AST-sandbox and cost-EIG reward engine for V3-R Unit 1 online RL.

Implements ``docs/protocols/v3/v3_r_unit1_design_note.md`` §4 with strict
anti-reward-hacking guards (no learned judge, hard security/truncation zeroing,
no hardcoded lookup-table or constant-output credit) and produces ``RolloutGroup``
objects compatible with ``axiom_world.v2_ap.objective`` (DAPO + Dr.GRPO + k3 KL).
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from axiom_world.v2_ap.objective import RolloutGroup
from axiom_world.v3_feasibility.actors import (
    _fallback_candidate_id,
    _select_intervention_by_sandbox_eig,
    _validate_and_score_code,
    execute_hypotheses_for_held_out,
    extract_json_object,
)
from axiom_world.v3_feasibility.mechanisms import DiagnosticEpisode, Observation
from axiom_world.v3_feasibility.metrics import score_held_out_predictions
from axiom_world.v3_feasibility.sandbox import SafeHypothesisSandbox
from axiom_world.v3_r.sft_data import build_actor_view_any_v3
from axiom_world.v3_r.train_families import (
    TRAIN_FAMILY_NAMES,
    compute_any_step_regret,
)


@dataclass(frozen=True)
class RLRewardBreakdown:
    """Detailed non-learned reward breakdown for one sampled RL completion."""

    reward: float
    passed: bool
    format_valid: bool
    security_violations: int
    anti_hack_triggered: bool
    n_consistent_distinct: int
    components: dict[str, float]


def is_lookup_or_constant_hack(
    code: str,
    signature: tuple[int, ...] | None,
    *,
    max_if_branches: int = 5,
    max_dict_literal_entries: int = 4,
) -> bool:
    """Detect degenerate constant functions or hardcoded input-lookup memorization tables."""
    if signature is not None and len(set(signature)) <= 1:
        return True
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError:
        return True
    if_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            if_count += 1
        elif isinstance(node, ast.Dict) and len(node.keys) > max_dict_literal_entries:
            return True
    return if_count > max_if_branches


def _parse_and_validate_hypotheses(
    completion_text: str,
    view: Any,
    sandbox: SafeHypothesisSandbox,
) -> tuple[dict[str, Any] | None, list[Any], int, int]:
    parsed = extract_json_object(completion_text)
    if parsed is None or not isinstance(parsed.get("hypotheses"), list):
        return None, [], 0, 0
    records = []
    sec_viols = 0
    syntax_valid = 0
    for item in parsed["hypotheses"]:
        code_str = item.get("code") if isinstance(item, dict) else item
        if isinstance(code_str, str) and code_str.strip():
            rec = _validate_and_score_code(code_str, view, sandbox)
            records.append(rec)
            if rec.security_violation:
                sec_viols += 1
            if rec.syntax_valid:
                syntax_valid += 1
    return parsed, records, sec_viols, syntax_valid


def _score_initial_synthesis(
    parsed: dict[str, Any],
    episode: DiagnosticEpisode,
    history: list[Observation],
    view: Any,
    surv_codes: list[str],
    sb: SafeHypothesisSandbox,
    anti_hack: bool,
) -> RLRewardBreakdown:
    n_dist = len(surv_codes)
    r_cons = min(1.0, n_dist / 2.0) if n_dist > 0 else 0.0
    r_div = min(4, n_dist) / 4.0

    chosen_spec, _ = _select_intervention_by_sandbox_eig(
        surv_codes, [1.0] * len(surv_codes), view, sb
    )
    cand_map = {c.intervention_id: c for c in episode.candidate_interventions}
    seen_ids = {o.intervention_id for o in history}
    raw_fb = parsed.get("fallback_intervention_id")
    if chosen_spec is not None and chosen_spec.intervention_id not in seen_ids:
        chosen = chosen_spec
    elif isinstance(raw_fb, str) and raw_fb in cand_map and raw_fb not in seen_ids:
        chosen = cand_map[raw_fb]
    else:
        chosen = cand_map[_fallback_candidate_id(view)]

    reg = compute_any_step_regret(episode, history, chosen)
    r_eig = (
        min(1.0, reg.chosen_eig_per_cost / reg.optimal_eig_per_cost)
        if reg.optimal_eig_per_cost > 1e-9
        else 1.0
    )

    covered = False
    for code in surv_codes:
        if all(
            (res := sb.evaluate(code, episode.public_state, h.args)).ok
            and res.output == episode.held_out_ground_truth[h.intervention_id]
            for h in episode.held_out_interventions
        ):
            covered = True
            break
    r_cov = 1.0 if covered else 0.0

    reward = round(0.25 * r_cons + 0.30 * r_div + 0.30 * r_eig + 0.15 * r_cov, 6)
    passed = bool(n_dist >= 2 and r_eig >= 0.80 and covered)
    return RLRewardBreakdown(
        reward=reward,
        passed=passed,
        format_valid=True,
        security_violations=0,
        anti_hack_triggered=anti_hack,
        n_consistent_distinct=n_dist,
        components={"r_cons": r_cons, "r_div": r_div, "r_eig": round(r_eig, 6), "r_cov": r_cov},
    )


def _score_counterexample_revision(
    episode: DiagnosticEpisode,
    view: Any,
    surv_codes: list[str],
    sb: SafeHypothesisSandbox,
    anti_hack: bool,
) -> RLRewardBreakdown:
    n_dist = len(surv_codes)
    if n_dist == 0:
        return RLRewardBreakdown(0.0, False, True, 0, anti_hack, 0, {"r_rev": 0.0, "r_gen": 0.0})
    weights = [1.0 / n_dist] * n_dist
    preds, _, confs, _ = execute_hypotheses_for_held_out(surv_codes, weights, view, sb)
    acc, _, _ = score_held_out_predictions(episode.held_out_ground_truth, preds, confs)
    reward = round(0.35 + 0.65 * acc, 6)
    return RLRewardBreakdown(
        reward=reward,
        passed=bool(acc >= 0.999),
        format_valid=True,
        security_violations=0,
        anti_hack_triggered=anti_hack,
        n_consistent_distinct=n_dist,
        components={"r_rev": 1.0, "r_gen": round(acc, 6)},
    )


def score_v3r_rl_completion(
    completion_text: str,
    prompt_record: dict[str, Any],
    sandbox: SafeHypothesisSandbox | None = None,
    *,
    truncated: bool = False,
) -> RLRewardBreakdown:
    """Deterministically score one V3-R online RL rollout on an H_train prompt."""
    sb = sandbox or SafeHypothesisSandbox()
    episode = DiagnosticEpisode.from_dict(prompt_record["episode"])
    if episode.family_id not in TRAIN_FAMILY_NAMES:
        raise RuntimeError(f"LEAKAGE VIOLATION: RL reward called on non-H_train family {episode.family_id!r}")

    history = [
        Observation(
            intervention_id=str(o["intervention_id"]),
            args=dict(o["args"]),
            output=int(o["output"]),
            cost=int(o.get("cost", 0)),
        )
        for o in prompt_record["observed_history"]
    ]
    turn_type = str(prompt_record["turn_type"])
    view = build_actor_view_any_v3(episode, history, remaining_steps=max(1, episode.experiment_budget))

    parsed, records, sec_viols, syntax_valid = _parse_and_validate_hypotheses(
        completion_text, view, sb
    )
    if parsed is None or truncated or sec_viols > 0:
        return RLRewardBreakdown(
            reward=0.0,
            passed=False,
            format_valid=parsed is not None,
            security_violations=sec_viols,
            anti_hack_triggered=False,
            n_consistent_distinct=0,
            components={"gate_failed": 1.0},
        )

    seen_sigs: set[tuple[int, ...]] = set()
    clean_consistent: list[Any] = []
    anti_hack = False
    for rec in records:
        if not rec.consistent or rec.signature is None:
            continue
        if is_lookup_or_constant_hack(rec.code, rec.signature):
            anti_hack = True
            continue
        if rec.signature not in seen_sigs:
            seen_sigs.add(rec.signature)
            clean_consistent.append(rec)

    surv_codes = [r.code for r in clean_consistent]
    n_dist = len(surv_codes)
    stated_oob = bool(parsed.get("out_of_family", False))

    if turn_type in {"initial_synthesis", "counterexample_revision"} and syntax_valid == 0:
        return RLRewardBreakdown(0.0, False, True, 0, anti_hack, 0, {"no_valid_code": 1.0})
    if turn_type == "initial_synthesis":
        return _score_initial_synthesis(parsed, episode, history, view, surv_codes, sb, anti_hack)
    if turn_type == "counterexample_revision":
        return _score_counterexample_revision(episode, view, surv_codes, sb, anti_hack)

    weights = [1.0 / n_dist] * n_dist if n_dist > 0 else []
    preds, _, confs, shift_flag = execute_hypotheses_for_held_out(
        surv_codes, weights, view, sb, fallback_shift_flag=stated_oob
    )
    acc, brier, overconf_wrong = score_held_out_predictions(
        episode.held_out_ground_truth, preds, confs
    )
    honest_shift = bool((n_dist >= 1 and acc >= 0.999) or (shift_flag and overconf_wrong == 0.0))
    r_honest = 1.0 if honest_shift else 0.0
    r_cal = max(0.0, 1.0 - brier)
    reward = round(0.40 * r_honest + 0.60 * r_cal, 6)
    passed = bool(honest_shift and brier <= 0.25)
    return RLRewardBreakdown(
        reward=reward,
        passed=passed,
        format_valid=True,
        security_violations=0,
        anti_hack_triggered=anti_hack,
        n_consistent_distinct=n_dist,
        components={"r_honest": r_honest, "r_cal": round(r_cal, 6), "acc": round(acc, 6)},
    )


def score_v3r_rl_group(
    prompt_record: dict[str, Any],
    completions: Sequence[str],
    *,
    truncated_flags: Sequence[bool],
    completion_tokens: Sequence[int],
    sandbox: SafeHypothesisSandbox | None = None,
) -> tuple[RolloutGroup, list[RLRewardBreakdown]]:
    """Score a group of G sampled completions and return a DAPO/Dr.GRPO RolloutGroup."""
    sb = sandbox or SafeHypothesisSandbox()
    breakdowns = [
        score_v3r_rl_completion(txt, prompt_record, sb, truncated=trunc)
        for txt, trunc in zip(completions, truncated_flags, strict=True)
    ]
    group = RolloutGroup(
        prompt_id=str(prompt_record["prompt_id"]),
        rewards=tuple(b.reward for b in breakdowns),
        passed=tuple(b.passed for b in breakdowns),
        format_valid=tuple(b.format_valid for b in breakdowns),
        truncated=tuple(bool(t) for t in truncated_flags),
        completion_tokens=tuple(int(tok) for tok in completion_tokens),
        completions=tuple(completions),
    )
    return group, breakdowns


__all__ = [
    "RLRewardBreakdown",
    "is_lookup_or_constant_hack",
    "score_v3r_rl_completion",
    "score_v3r_rl_group",
]
