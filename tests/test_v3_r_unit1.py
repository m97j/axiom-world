"""Unit, zero-leakage, sandbox, reward anti-hacking, and manifest contract tests for V3-R Unit 1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from axiom_world.v2_ap.guards import GuardrailConfig, GuardrailMonitor, StepTelemetry
from axiom_world.v2_ap.objective import (
    compute_group_advantages,
    filter_zero_variance_groups,
    schulman_k3_kl_mean,
)
from axiom_world.v3_feasibility.mechanisms import build_diagnostic_suites
from axiom_world.v3_feasibility.runner import load_frozen_suites
from axiom_world.v3_feasibility.sandbox import SafeHypothesisSandbox
from axiom_world.v3_r import (
    TRAIN_FAMILY_NAMES,
    UNSEEN_FAMILY_NAMES,
    ActiveSysIdAnyV3Actor,
    RandomAnyV3Actor,
    V3RLeakageError,
    assert_records_free_of_unseen_families,
    assert_split_disjointness,
    assert_zero_family_overlap,
    build_h_train_episodes,
    build_rl_prompt_records,
    build_sft_turns_from_episodes,
    evaluate_serving_parity_gate,
    evaluate_train_mechanism,
    evaluate_v3r_confirmatory_family,
    get_train_family,
    get_train_reference_code,
    is_lookup_or_constant_hack,
    replay_verify_v3r_episode,
    run_v3r_episode,
    score_v3r_rl_completion,
    score_v3r_rl_group,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_zero_family_and_mechanism_overlap() -> None:
    report = assert_zero_family_overlap()
    assert report["family_overlap_count"] == 0
    assert report["mechanism_overlap_count"] == 0
    assert len(TRAIN_FAMILY_NAMES) == 6
    assert len(UNSEEN_FAMILY_NAMES) == 4
    assert set(TRAIN_FAMILY_NAMES).isdisjoint(set(UNSEEN_FAMILY_NAMES))


def test_all_30_h_train_reference_templates_match_evaluator_in_sandbox() -> None:
    sandbox = SafeHypothesisSandbox()
    eps = build_h_train_episodes(
        "ref_check", "train", per_family_count=5, seed=99, mechanism_shift_fraction=0.20
    )
    checked_pairs: set[tuple[str, str]] = set()
    for ep in eps:
        fam = get_train_family(ep.family_id)
        for mid in (*fam.nominal_mechanism_ids, fam.shifted_mechanism_id):
            code = get_train_reference_code(ep.family_id, mid)
            for spec in (*ep.candidate_interventions, *ep.held_out_interventions):
                res = sandbox.evaluate(code, ep.public_state, spec.args)
                assert res.ok, f"Sandbox failed for {ep.family_id}/{mid}: {res.error_kind} {res.error_detail}"
                expected = evaluate_train_mechanism(ep.family_id, mid, ep.public_state, {}, spec.args)
                assert res.output == expected
            checked_pairs.add((ep.family_id, mid))
    assert len(checked_pairs) == 30


def test_split_disjointness_and_fail_closed_leakage_detection() -> None:
    tr = build_h_train_episodes("tr", "train", per_family_count=10, seed=1)
    va = build_h_train_episodes("va", "val", per_family_count=6, seed=2)
    ev = build_h_train_episodes("ev", "eval_id", per_family_count=6, seed=3)

    stats = assert_split_disjointness(tr, va, ev)
    assert stats["cross_split_state_overlap"] == 0

    # Inject state overlap -> must fail closed
    with pytest.raises(V3RLeakageError):
        assert_split_disjointness(tr + [ev[0]], va, ev)

    # Inject unseen family episode -> must fail closed
    unseen = build_diagnostic_suites(
        builder_seed=1, dev_sanity_seed=2, in_family_per_family=1, cost_asym_per_family=1, shift_per_family=1, dev_per_family=1
    )["diag_in_family"]
    with pytest.raises(V3RLeakageError):
        assert_split_disjointness(tr + [unseen[0]], va, ev)

    # Inject unseen family string in training record -> must fail closed
    with pytest.raises(V3RLeakageError):
        assert_records_free_of_unseen_families(
            [{"messages": [{"role": "user", "content": "Evaluate threshold_vs_linear_gate"}]}]
        )
    with pytest.raises(V3RLeakageError):
        assert_records_free_of_unseen_families(
            [{"messages": [{"role": "user", "content": "Try diag_in_family"}]}]
        )


def test_sft_turns_and_rl_pool_zero_leakage_and_exact_ratios() -> None:
    sandbox = SafeHypothesisSandbox()
    eps_sft = build_h_train_episodes(
        "sft", "train", per_family_count=20, seed=20270101, mechanism_shift_fraction=0.15
    )
    turns = build_sft_turns_from_episodes(eps_sft, sandbox=sandbox, seed=20270101)
    assert len(turns) == 120
    assert_records_free_of_unseen_families(turns)
    types = {t["turn_type"] for t in turns}
    assert types == {"initial_synthesis", "counterexample_revision", "mechanism_shift_calibration"}

    eps_rl = build_h_train_episodes(
        "rl", "train", per_family_count=20, seed=20270102, mechanism_shift_fraction=0.15
    )
    prompts = build_rl_prompt_records(eps_rl)
    assert len(prompts) == 120
    assert_records_free_of_unseen_families([{"messages": p["messages"], "family_id": p["family_id"]} for p in prompts])


def test_anti_hacking_and_non_learned_rl_rewards() -> None:
    sandbox = SafeHypothesisSandbox()
    eps = build_h_train_episodes(
        "rl_test", "train", per_family_count=6, seed=11, mechanism_shift_fraction=0.20
    )
    prompts = build_rl_prompt_records(eps)
    init_prompt = next(p for p in prompts if p["turn_type"] == "initial_synthesis")
    rev_prompt = next(p for p in prompts if p["turn_type"] == "counterexample_revision")
    shift_prompt = next(p for p in prompts if p["turn_type"] == "mechanism_shift_calibration")

    # 1. Constant-output hack & lookup-table hack must be detected
    assert is_lookup_or_constant_hack("def transition(state, intervention):\n    return 5", (5, 5, 5, 5))
    lookup_code = (
        "def transition(state, intervention):\n"
        "    t = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}\n"
        "    return t.get(intervention['step'], 0)"
    )
    assert is_lookup_or_constant_hack(lookup_code, (1, 2, 3, 4))

    # 2. Malformed JSON, truncation, or security violation => exact 0.0
    bad_json = score_v3r_rl_completion("not valid json", init_prompt, sandbox)
    assert bad_json.reward == 0.0 and not bad_json.format_valid

    sec_payload = json.dumps(
        {
            "out_of_family": False,
            "fallback_intervention_id": "x",
            "hypotheses": ["import os\ndef transition(state, intervention):\n    return 1"],
        }
    )
    sec_res = score_v3r_rl_completion(sec_payload, init_prompt, sandbox)
    assert sec_res.reward == 0.0 and sec_res.security_violations >= 1

    fam_init = get_train_family(init_prompt["family_id"])
    good_init_json = json.dumps(
        {
            "out_of_family": False,
            "fallback_intervention_id": init_prompt["episode"]["candidate_interventions"][0]["intervention_id"],
            "hypotheses": [get_train_reference_code(fam_init.family_id, m) for m in fam_init.nominal_mechanism_ids],
        }
    )
    good_res = score_v3r_rl_completion(good_init_json, init_prompt, sandbox)
    assert good_res.reward >= 0.95 and good_res.passed and good_res.n_consistent_distinct == 4

    trunc_res = score_v3r_rl_completion(good_init_json, init_prompt, sandbox, truncated=True)
    assert trunc_res.reward == 0.0 and not trunc_res.passed

    # 3. Counterexample revision reward favors true surviving rule over degenerate constant
    fam_rev = get_train_family(rev_prompt["family_id"])
    true_rev_code = get_train_reference_code(fam_rev.family_id, rev_prompt["episode"]["true_mechanism_id"])
    good_rev_json = json.dumps(
        {
            "out_of_family": False,
            "fallback_intervention_id": rev_prompt["episode"]["candidate_interventions"][0]["intervention_id"],
            "hypotheses": [true_rev_code],
        }
    )
    rev_res = score_v3r_rl_completion(good_rev_json, rev_prompt, sandbox)
    assert rev_res.reward == 1.0 and rev_res.passed

    # 4. Shift calibration rewards honest out-of-family reporting (no overconfident errors)
    honest_shift = json.dumps(
        {
            "out_of_family": True,
            "fallback_intervention_id": shift_prompt["episode"]["candidate_interventions"][0]["intervention_id"],
            "hypotheses": [],
        }
    )
    shift_res = score_v3r_rl_completion(honest_shift, shift_prompt, sandbox)
    assert shift_res.reward > 0.70 and shift_res.passed

    # 5. DAPO + Dr.GRPO + Schulman k3 KL + GuardrailMonitor integration
    group, _ = score_v3r_rl_group(
        init_prompt,
        [good_init_json, good_init_json, bad_json_txt := "bad", sec_payload],
        truncated_flags=[False, False, False, False],
        completion_tokens=[200, 200, 10, 40],
        sandbox=sandbox,
    )
    del bad_json_txt
    filt = filter_zero_variance_groups([group], filter_binary_zero_var=False, min_reward_std=0.02)
    assert len(filt.valid_groups) == 1
    adv = compute_group_advantages(group.rewards, mode="centered_unbiased")
    assert adv[0] > 0.0 and adv[2] < 0.0
    assert schulman_k3_kl_mean([-1.0, -1.0], [-1.0, -1.0]) == 0.0

    mon = GuardrailMonitor(GuardrailConfig(rolling_window=4, warmup_updates=1))
    verdict = mon.update(
        StepTelemetry(
            step=1,
            total_loss=0.1,
            grad_norm=0.4,
            policy_entropy=0.10,
            kl_to_parent=0.02,
            raw_zero_var_frac=0.0,
            effective_zero_var_frac=0.0,
            format_valid_rate=1.0,
            truncation_rate=0.0,
            train_pass_rate=0.6,
        )
    )
    assert not verdict.should_abort


def test_serving_parity_gate_rejects_merged_adapter_and_replay_verifies() -> None:
    sandbox = SafeHypothesisSandbox()
    eps = build_h_train_episodes("parity", "val", per_family_count=2, seed=7)
    bayes = ActiveSysIdAnyV3Actor()
    results = [run_v3r_episode(ep, bayes, sandbox, episode_index=i) for i, ep in enumerate(eps)]
    assert all(r.held_out_acc == 1.0 for r in results)
    assert all(r.mean_eig_cost_regret == 0.0 for r in results)
    assert all(r.replay_exact_match for r in results)

    # Independent replay call directly
    ok, mm = replay_verify_v3r_episode(
        episode=eps[0],
        steps=results[0].steps,
        predictions=results[0].predictions,
        confidences=results[0].confidences,
        surviving_hypotheses=results[0].surviving_hypotheses,
        surviving_weights=results[0].surviving_weights,
        logged_held_out_acc=results[0].held_out_acc,
        logged_brier_score=results[0].brier_score,
        sandbox=sandbox,
    )
    assert ok and not mm

    # Fail-closed unmerged PEFT BF16 gate
    assert evaluate_serving_parity_gate(results, merge_adapter=False)["passed"] is True
    assert evaluate_serving_parity_gate(results, merge_adapter=True)["passed"] is False


def test_confirmatory_6_slot_holm_bonferroni_family() -> None:
    sandbox = SafeHypothesisSandbox()
    eps = build_h_train_episodes("stat", "val", per_family_count=2, seed=13)
    bayes = ActiveSysIdAnyV3Actor()
    rand = RandomAnyV3Actor(base_seed=42)

    b_res = [run_v3r_episode(ep, bayes, sandbox, episode_index=i) for i, ep in enumerate(eps)]
    r_res = [run_v3r_episode(ep, rand, sandbox, episode_index=i) for i, ep in enumerate(eps)]

    def _retag(lst, suite_name, cond):
        from dataclasses import replace

        return [replace(r, suite=suite_name, condition_id=cond, episode_id=f"{suite_name}__{r.episode_id}") for r in lst]

    by_arm = {
        "V3R-RL": _retag(b_res, "diag_in_family", "V3R-RL")
        + _retag(b_res, "eval_v3r_id", "V3R-RL")
        + _retag(b_res, "diag_mechanism_shift", "V3R-RL"),
        "V3R-SFT": _retag(r_res, "diag_in_family", "V3R-SFT"),
        "V3R-Base": _retag(r_res, "diag_in_family", "V3R-Base")
        + _retag(r_res, "eval_v3r_id", "V3R-Base")
        + _retag(r_res, "diag_mechanism_shift", "V3R-Base"),
        "random_experiment": _retag(r_res, "diag_in_family", "random_experiment"),
    }
    rows = evaluate_v3r_confirmatory_family(
        by_arm,
        p1_correct_by_arm={"V3R-RL": [1.0] * 30, "V3R-Base": [1.0] * 30},
        bootstrap_resamples=400,
        permutation_iterations=400,
        seed=42,
    )
    assert len(rows) == 6
    assert [r["contrast_id"] for r in rows] == [
        "V3R-Q1_rl_vs_base_unseen_family_heldout_acc",
        "V3R-Q2a_rl_vs_sft_unseen_family_heldout_acc",
        "V3R-Q2b_rl_vs_random_unseen_family_eig_cost_regret",
        "V3R-Q3_rl_vs_base_id_heldout_acc",
        "V3R-Q4_rl_vs_base_mechanism_shift_brier",
        "V3R-Q5_rl_vs_base_p1_math_retention",
    ]
    assert all(r["status"] == "computed" and 0.0 <= r["p_holm"] <= 1.0 for r in rows)


def test_frozen_v3r_and_untouched_v3_feasibility_manifests() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs/protocols/v3_r/unit1.yaml").read_text(encoding="utf-8"))
    assert cfg["model"]["merge_adapter"] is False
    assert cfg["isolation"]["modifies_v3_feasibility_frozen_suites"] is False

    # Verify untouched v3-feasibility-unit1 manifest
    unseen_suites, unseen_manifest = load_frozen_suites(
        REPO_ROOT / cfg["data"]["v3_feasibility_manifest_path"]
    )
    assert unseen_manifest["manifest_fingerprint"] == cfg["data"]["expected_v3_feasibility_manifest_fp"]
    assert len(unseen_suites["diag_in_family"]) == 120
    assert len(unseen_suites["diag_cost_asymmetric"]) == 60
    assert len(unseen_suites["diag_mechanism_shift"]) == 60

    # Verify frozen V3-R Unit 1 manifest via builder loader
    sys.path.insert(0, str(REPO_ROOT / "scripts/v3_r"))
    from build_v3r_unit1_datasets import load_v3r_frozen_splits

    v3r_splits, v3r_manifest = load_v3r_frozen_splits(
        REPO_ROOT / cfg["data"]["v3r_freeze_manifest_path"]
    )
    assert v3r_manifest["manifest_fingerprint"] == cfg["data"]["expected_v3r_manifest_fp"]
    assert len(v3r_splits["val_v3r_dev"]) == 60
    assert len(v3r_splits["eval_v3r_id"]) == 120
    assert v3r_manifest["zero_leakage_audit"]["family_overlap_count"] == 0
    assert v3r_manifest["zero_leakage_audit"]["mechanism_overlap_count"] == 0
    assert v3r_manifest["zero_leakage_audit"]["cross_split_state_overlap"] == 0
