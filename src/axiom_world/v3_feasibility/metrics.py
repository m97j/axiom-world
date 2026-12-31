"""Multi-axis evaluation metrics, independent CPU replay verification, and Holm–Bonferroni tests.

Implements all metrics and confirmatory contrasts pre-registered in
``docs/protocols/v3/v3_feasibility_pilot_registration.md`` (§3–§4).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from axiom_world.v3_feasibility.actors import execute_hypotheses_for_held_out
from axiom_world.v3_feasibility.bayesian_eig import compute_step_regret
from axiom_world.v3_feasibility.leakage_guard import LeakageGuard
from axiom_world.v3_feasibility.mechanisms import (
    DiagnosticEpisode,
    Observation,
    evaluate_mechanism,
)
from axiom_world.v3_feasibility.sandbox import SafeHypothesisSandbox


@dataclass(frozen=True)
class StepTrace:
    """Serialized trace of one active experiment step."""

    step_index: int
    intervention_id: str
    args: dict[str, Any]
    cost: int
    output: int
    eig_bits: float
    eig_per_cost: float
    optimal_eig_bits: float
    optimal_eig_per_cost: float
    eig_regret_bits: float
    eig_cost_regret: float
    version_space_empty: bool
    parse_valid: bool
    truncated: bool
    prompt_tokens: int
    completion_tokens: int
    syntax_valid_hypotheses: int
    consistent_hypotheses: int
    distinct_consistent_hypotheses: int
    total_proposed_hypotheses: int
    security_violations: int
    ess: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": int(self.step_index),
            "intervention_id": self.intervention_id,
            "args": dict(self.args),
            "cost": int(self.cost),
            "output": int(self.output),
            "eig_bits": float(self.eig_bits),
            "eig_per_cost": float(self.eig_per_cost),
            "optimal_eig_bits": float(self.optimal_eig_bits),
            "optimal_eig_per_cost": float(self.optimal_eig_per_cost),
            "eig_regret_bits": float(self.eig_regret_bits),
            "eig_cost_regret": float(self.eig_cost_regret),
            "version_space_empty": bool(self.version_space_empty),
            "parse_valid": bool(self.parse_valid),
            "truncated": bool(self.truncated),
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "syntax_valid_hypotheses": int(self.syntax_valid_hypotheses),
            "consistent_hypotheses": int(self.consistent_hypotheses),
            "distinct_consistent_hypotheses": int(self.distinct_consistent_hypotheses),
            "total_proposed_hypotheses": int(self.total_proposed_hypotheses),
            "security_violations": int(self.security_violations),
            "ess": self.ess,
        }


@dataclass(frozen=True)
class EpisodeResult:
    """Complete scored result + replayable trace for one (condition, episode) pair."""

    condition_id: str
    privileged: bool
    episode_id: str
    suite: str
    family_id: str
    is_mechanism_shift: bool
    steps: tuple[StepTrace, ...]
    predictions: dict[str, int]
    confidences: dict[str, float]
    surviving_hypotheses: tuple[str, ...]
    surviving_weights: tuple[float, ...]
    shift_detected: bool
    predicted_mechanism_id: str | None
    held_out_acc: float
    brier_score: float
    overconfident_wrong_rate: float
    mean_eig_regret: float
    mean_eig_cost_regret: float
    total_experiment_cost: int
    initial_consistent_distinct: bool
    syntax_valid_rate: float | None
    total_security_violations: int
    parse_valid_all_calls: bool
    any_truncated: bool
    total_prompt_tokens: int
    total_completion_tokens: int
    replay_exact_match: bool
    replay_mismatches: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "privileged": bool(self.privileged),
            "episode_id": self.episode_id,
            "suite": self.suite,
            "family_id": self.family_id,
            "is_mechanism_shift": bool(self.is_mechanism_shift),
            "steps": [s.to_dict() for s in self.steps],
            "predictions": {str(k): int(v) for k, v in self.predictions.items()},
            "confidences": {str(k): float(v) for k, v in self.confidences.items()},
            "surviving_hypotheses": list(self.surviving_hypotheses),
            "surviving_weights": [float(w) for w in self.surviving_weights],
            "shift_detected": bool(self.shift_detected),
            "predicted_mechanism_id": self.predicted_mechanism_id,
            "held_out_acc": round(float(self.held_out_acc), 6),
            "brier_score": round(float(self.brier_score), 6),
            "overconfident_wrong_rate": round(float(self.overconfident_wrong_rate), 6),
            "mean_eig_regret": round(float(self.mean_eig_regret), 6),
            "mean_eig_cost_regret": round(float(self.mean_eig_cost_regret), 6),
            "total_experiment_cost": int(self.total_experiment_cost),
            "initial_consistent_distinct": bool(self.initial_consistent_distinct),
            "syntax_valid_rate": (
                round(float(self.syntax_valid_rate), 6)
                if self.syntax_valid_rate is not None
                else None
            ),
            "total_security_violations": int(self.total_security_violations),
            "parse_valid_all_calls": bool(self.parse_valid_all_calls),
            "any_truncated": bool(self.any_truncated),
            "total_prompt_tokens": int(self.total_prompt_tokens),
            "total_completion_tokens": int(self.total_completion_tokens),
            "replay_exact_match": bool(self.replay_exact_match),
            "replay_mismatches": list(self.replay_mismatches),
        }


def score_held_out_predictions(
    ground_truth: dict[str, int],
    predictions: dict[str, int],
    confidences: dict[str, float],
) -> tuple[float, float, float]:
    """Compute (held_out_acc, top1_brier_score, overconfident_wrong_rate)."""
    if not ground_truth:
        return 0.0, 1.0, 0.0
    n = len(ground_truth)
    correct_sum = 0.0
    brier_sum = 0.0
    overconf_wrong = 0.0
    for hid, true_val in ground_truth.items():
        pred = predictions.get(hid)
        conf = float(min(1.0, max(0.0, confidences.get(hid, 0.5))))
        is_correct = 1.0 if (pred is not None and int(pred) == int(true_val)) else 0.0
        correct_sum += is_correct
        brier_sum += (conf - is_correct) ** 2
        if is_correct == 0.0 and conf >= 0.80:
            overconf_wrong += 1.0
    return correct_sum / n, brier_sum / n, overconf_wrong / n


def compute_ece(
    results: list[EpisodeResult],
    episodes_by_id: dict[str, DiagnosticEpisode],
    num_bins: int = 10,
) -> float:
    """Compute 10-bin Expected Calibration Error over all held-out predictions."""
    pairs: list[tuple[float, float]] = []
    for res in results:
        ep = episodes_by_id[res.episode_id]
        for hid, true_val in ep.held_out_ground_truth.items():
            pred = res.predictions.get(hid)
            conf = float(min(1.0, max(0.0, res.confidences.get(hid, 0.5))))
            acc = 1.0 if (pred is not None and int(pred) == int(true_val)) else 0.0
            pairs.append((conf, acc))
    if not pairs:
        return 0.0
    total = len(pairs)
    ece = 0.0
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        if b == num_bins - 1:
            bucket = [p for p in pairs if lo <= p[0] <= hi]
        else:
            bucket = [p for p in pairs if lo <= p[0] < hi]
        if not bucket:
            continue
        mean_conf = sum(p[0] for p in bucket) / len(bucket)
        mean_acc = sum(p[1] for p in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(mean_acc - mean_conf)
    return round(ece, 6)


def replay_verify_episode_trace(
    episode: DiagnosticEpisode,
    steps: tuple[StepTrace, ...] | list[StepTrace],
    predictions: dict[str, int],
    confidences: dict[str, float],
    surviving_hypotheses: tuple[str, ...] | list[str],
    surviving_weights: tuple[float, ...] | list[float],
    logged_held_out_acc: float,
    logged_brier_score: float,
    sandbox: SafeHypothesisSandbox,
) -> tuple[bool, tuple[str, ...]]:
    """Independently replay simulator outcomes, EIG regret, and sandboxed hypotheses on CPU."""
    mismatches: list[str] = []
    cand_map = {c.intervention_id: c for c in episode.candidate_interventions}
    history: list[Observation] = list(episode.passive_observations)

    for st in steps:
        cand = cand_map.get(st.intervention_id)
        if cand is None:
            mismatches.append(f"step {st.step_index}: unknown intervention_id {st.intervention_id!r}")
            continue
        reg = compute_step_regret(episode, history, cand)
        if abs(reg.eig_regret_bits - st.eig_regret_bits) > 1e-5:
            mismatches.append(
                f"step {st.step_index}: eig_regret mismatch ({reg.eig_regret_bits} != {st.eig_regret_bits})"
            )
        if abs(reg.eig_cost_regret - st.eig_cost_regret) > 1e-5:
            mismatches.append(
                f"step {st.step_index}: eig_cost_regret mismatch ({reg.eig_cost_regret} != {st.eig_cost_regret})"
            )
        sim_out = evaluate_mechanism(
            episode.family_id,
            episode.true_mechanism_id,
            episode.public_state,
            episode.hidden_params,
            cand.args,
        )
        if int(sim_out) != int(st.output):
            mismatches.append(f"step {st.step_index}: simulator output mismatch ({sim_out} != {st.output})")
        if int(cand.cost) != int(st.cost):
            mismatches.append(f"step {st.step_index}: cost mismatch ({cand.cost} != {st.cost})")
        history.append(
            Observation(
                intervention_id=cand.intervention_id,
                args=dict(cand.args),
                output=int(sim_out),
                cost=int(cand.cost),
            )
        )

    # Re-execute any surviving executable hypotheses in SafeHypothesisSandbox
    if surviving_hypotheses:
        obs_pairs = [(o.args, o.output) for o in history]
        for idx, code in enumerate(surviving_hypotheses):
            ok, status = sandbox.check_consistency(code, episode.public_state, obs_pairs)
            if not ok:
                mismatches.append(
                    f"surviving hypothesis #{idx} failed replay consistency: {status.error_kind}"
                )
        view = LeakageGuard.build_actor_view(episode, history, remaining_steps=0)
        re_preds, _, re_confs, _ = execute_hypotheses_for_held_out(
            list(surviving_hypotheses),
            list(surviving_weights),
            view,
            sandbox,
        )
        for hid, re_val in re_preds.items():
            if predictions.get(hid) != re_val:
                mismatches.append(
                    f"held-out replay prediction mismatch on {hid}: {re_val} != {predictions.get(hid)}"
                )
            if abs(float(re_confs.get(hid, -1.0)) - float(confidences.get(hid, -2.0))) > 1e-5:
                mismatches.append(
                    f"held-out replay confidence mismatch on {hid}: {re_confs.get(hid)} != {confidences.get(hid)}"
                )

    re_acc, re_brier, _ = score_held_out_predictions(
        episode.held_out_ground_truth, predictions, confidences
    )
    if abs(re_acc - logged_held_out_acc) > 1e-5:
        mismatches.append(f"held_out_acc mismatch ({re_acc} != {logged_held_out_acc})")
    if abs(re_brier - logged_brier_score) > 1e-5:
        mismatches.append(f"brier_score mismatch ({re_brier} != {logged_brier_score})")

    return len(mismatches) == 0, tuple(mismatches)


def paired_bootstrap_ci(
    xs: list[float],
    ys: list[float],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired bootstrap mean difference (xs - ys) and 95% percentile CI."""
    if len(xs) != len(ys) or not xs:
        raise ValueError("Paired arrays must be non-empty and equal length")
    diffs = [float(a) - float(b) for a, b in zip(xs, ys, strict=True)]
    n = len(diffs)
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    lo = boot_means[int(0.025 * n_resamples)]
    hi = boot_means[min(n_resamples - 1, int(0.975 * n_resamples))]
    return round(mean_diff, 6), round(lo, 6), round(hi, 6)


def paired_sign_flip_permutation_p(
    xs: list[float],
    ys: list[float],
    *,
    n_permutations: int = 10000,
    seed: int = 42,
) -> float:
    """Two-sided paired sign-flip permutation p-value on (xs - ys)."""
    if len(xs) != len(ys) or not xs:
        raise ValueError("Paired arrays must be non-empty and equal length")
    diffs = [float(a) - float(b) for a, b in zip(xs, ys, strict=True)]
    obs = abs(sum(diffs))
    if obs <= 1e-12:
        return 1.0
    rng = random.Random(seed)
    ge_count = 0
    for _ in range(n_permutations):
        signed_sum = 0.0
        for d in diffs:
            signed_sum += d if rng.getrandbits(1) else -d
        if abs(signed_sum) >= obs - 1e-12:
            ge_count += 1
    return round((ge_count + 1) / (n_permutations + 1), 6)


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Step-down Holm–Bonferroni family-wise adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def summarize_condition_suite(
    results: list[EpisodeResult],
    episodes_by_id: dict[str, DiagnosticEpisode],
) -> dict[str, Any]:
    """Aggregate all mandatory §13 metrics for one (condition, suite) slice."""
    n = len(results)
    if n == 0:
        return {"n_episodes": 0}
    syntax_vals = [r.syntax_valid_rate for r in results if r.syntax_valid_rate is not None]
    mean_syntax = (
        round(sum(syntax_vals) / len(syntax_vals), 6) if syntax_vals else None
    )
    return {
        "n_episodes": n,
        "held_out_acc": round(sum(r.held_out_acc for r in results) / n, 6),
        "brier_score": round(sum(r.brier_score for r in results) / n, 6),
        "ece": compute_ece(results, episodes_by_id),
        "overconfident_wrong_rate": round(
            sum(r.overconfident_wrong_rate for r in results) / n, 6
        ),
        "mean_eig_regret": round(sum(r.mean_eig_regret for r in results) / n, 6),
        "mean_eig_cost_regret": round(sum(r.mean_eig_cost_regret for r in results) / n, 6),
        "mean_experiment_cost": round(sum(r.total_experiment_cost for r in results) / n, 6),
        "shift_detected_rate": round(sum(1 for r in results if r.shift_detected) / n, 6),
        "initial_consistent_distinct_rate": round(
            sum(1 for r in results if r.initial_consistent_distinct) / n, 6
        ),
        "syntax_valid_rate": mean_syntax,
        "total_security_violations": int(sum(r.total_security_violations for r in results)),
        "parse_valid_rate": round(sum(1 for r in results if r.parse_valid_all_calls) / n, 6),
        "truncation_rate": round(sum(1 for r in results if r.any_truncated) / n, 6),
        "total_prompt_tokens": int(sum(r.total_prompt_tokens for r in results)),
        "total_completion_tokens": int(sum(r.total_completion_tokens for r in results)),
        "replay_exact_match_rate": round(
            sum(1 for r in results if r.replay_exact_match) / n, 6
        ),
    }


def evaluate_confirmatory_contrasts(
    results_by_condition: dict[str, list[EpisodeResult]],
    *,
    bootstrap_resamples: int = 10000,
    permutation_iterations: int = 10000,
    holm_alpha: float = 0.05,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute the four pre-registered Holm–Bonferroni primary contrasts (V3D-Q1..Q4)."""
    specs = [
        (
            "V3D-Q1_exec_hyp_vs_direct_heldout_acc_in_family_and_cost",
            "llm_exec_hyp",
            "llm_direct_no_exec_hyp",
            ("diag_in_family", "diag_cost_asymmetric"),
            "held_out_acc",
            "higher_is_better",
        ),
        (
            "V3D-Q2_exec_hyp_vs_random_eig_cost_regret_in_family_and_cost",
            "llm_exec_hyp",
            "random_experiment",
            ("diag_in_family", "diag_cost_asymmetric"),
            "mean_eig_cost_regret",
            "lower_is_better",
        ),
        (
            "V3D-Q3_active_sysid_vs_exec_hyp_heldout_acc_gap",
            "active_sysid_eig",
            "llm_exec_hyp",
            ("diag_in_family", "diag_cost_asymmetric"),
            "held_out_acc",
            "diagnostic_gap",
        ),
        (
            "V3D-Q4_exec_hyp_vs_direct_brier_mechanism_shift",
            "llm_exec_hyp",
            "llm_direct_no_exec_hyp",
            ("diag_mechanism_shift",),
            "brier_score",
            "lower_is_better",
        ),
    ]

    raw_rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for idx, (name, cond_a, cond_b, suites, metric_attr, direction) in enumerate(specs):
        if cond_a not in results_by_condition or cond_b not in results_by_condition:
            raw_rows.append(
                {
                    "contrast_id": name,
                    "cond_a": cond_a,
                    "cond_b": cond_b,
                    "suites": list(suites),
                    "metric": metric_attr,
                    "direction": direction,
                    "status": "missing_condition",
                }
            )
            raw_ps.append(1.0)
            continue

        map_a = {r.episode_id: r for r in results_by_condition[cond_a] if r.suite in suites}
        map_b = {r.episode_id: r for r in results_by_condition[cond_b] if r.suite in suites}
        common_ids = sorted(set(map_a) & set(map_b))
        if not common_ids:
            raw_rows.append(
                {
                    "contrast_id": name,
                    "cond_a": cond_a,
                    "cond_b": cond_b,
                    "suites": list(suites),
                    "metric": metric_attr,
                    "direction": direction,
                    "status": "no_paired_episodes",
                }
            )
            raw_ps.append(1.0)
            continue

        xs = [float(getattr(map_a[eid], metric_attr)) for eid in common_ids]
        ys = [float(getattr(map_b[eid], metric_attr)) for eid in common_ids]
        mean_diff, ci_lo, ci_hi = paired_bootstrap_ci(
            xs, ys, n_resamples=bootstrap_resamples, seed=seed + idx * 101
        )
        p_raw = paired_sign_flip_permutation_p(
            xs, ys, n_permutations=permutation_iterations, seed=seed + idx * 101 + 7
        )
        raw_ps.append(p_raw)
        raw_rows.append(
            {
                "contrast_id": name,
                "cond_a": cond_a,
                "cond_b": cond_b,
                "suites": list(suites),
                "metric": metric_attr,
                "direction": direction,
                "n_paired": len(common_ids),
                "mean_a": round(sum(xs) / len(xs), 6),
                "mean_b": round(sum(ys) / len(ys), 6),
                "mean_diff_a_minus_b": mean_diff,
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
                "p_raw": p_raw,
                "status": "computed",
            }
        )

    adj_ps = holm_bonferroni_adjust(raw_ps)
    for row, p_adj in zip(raw_rows, adj_ps, strict=True):
        row["p_holm"] = p_adj
        row["significant_at_alpha"] = bool(
            row.get("status") == "computed" and p_adj < holm_alpha
        )
        row["holm_alpha"] = holm_alpha
    return raw_rows


__all__ = [
    "EpisodeResult",
    "StepTrace",
    "compute_ece",
    "evaluate_confirmatory_contrasts",
    "holm_bonferroni_adjust",
    "paired_bootstrap_ci",
    "paired_sign_flip_permutation_p",
    "replay_verify_episode_trace",
    "score_held_out_predictions",
    "summarize_condition_suite",
]
