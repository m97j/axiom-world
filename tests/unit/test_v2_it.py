"""CPU unit and contract tests for Protocol v2-IT inference-time machinery."""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from axiom_world.inference_time import (
    ActionLegalityPotential,
    EpisodeComputeRecord,
    InferenceComputeLedger,
    MockActionProposalModel,
    PrivilegedBfsDistancePotential,
    SyntaxPrefixPotential,
    TerminalVerifierPotential,
    TrainingComputeRecord,
    apply_holm_bonferroni,
    compute_binary_verifier_degeneracy,
    effective_sample_size,
    enumerate_world_actions,
    evaluate_paired_contrast,
    format_action_sft_json,
    format_actions_prefix_sft,
    format_plan_json,
    format_scenario_prompt,
    normalize_log_weights,
    paired_bootstrap_ci,
    paired_sign_flip_pvalue,
    parse_plan_prefix,
    run_best_of_n,
    run_constrained_greedy,
    run_greedy,
    run_legality_pruned_beam,
    run_smc,
    systematic_resample,
    truncate_after_action_delimiter,
    validate_action_grammar,
    verify_adapter_file_sha256,
)
from axiom_world.worlds.playworld.engine import TransitionEngine
from axiom_world.worlds.playworld.oracle import solve
from axiom_world.worlds.playworld.scenario import ScenarioGenerator
from axiom_world.worlds.playworld.spec import (
    Action,
    Goal,
    ResourceRule,
    Scenario,
    WorldSpec,
    WorldState,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_simple_scenario() -> Scenario:
    spec = WorldSpec(
        spec_id="test-spec",
        family_id="test-fam0",
        rule_primitives=["movement", "collection", "deposit"],
        locations=["loc_0", "loc_1", "loc_2"],
        edges=[("loc_0", "loc_1"), ("loc_1", "loc_2")],
        resources=[ResourceRule(resource_id="res_0", location_id="loc_1", collect_cost=1)],
        move_cost=1,
        rest_gain=2,
        max_energy=10,
        inventory_capacity=3,
        deposit_location="loc_0",
    )
    return Scenario(
        scenario_id="test-0000",
        spec=spec,
        initial_state=WorldState(location="loc_0", energy=8),
        goal=Goal(kind="deposit_resources", resources={"res_0": 1}),
        step_limit=8,
    )


# -- incremental JSON prefix parser ------------------------------------------


def test_parse_plan_prefix_valid_streaming_stages() -> None:
    stages = [
        "",
        "{",
        '{"act',
        '{"actions": [',
        '{"actions": [{"type": "MO',
        '{"actions": [{"type": "MOVE", "target": "loc_1"}',
        '{"actions": [{"type": "MOVE", "target": "loc_1"},',
        '{"actions": [{"type": "MOVE", "target": "loc_1"}, {"type": "COLLECT", "resource": "res_0"}]',
        '{"actions": [{"type": "MOVE", "target": "loc_1"}], "final_state": {"location": "loc_1"',
    ]
    for prefix in stages:
        result = parse_plan_prefix(prefix)
        assert result.syntax_valid, f"Expected valid prefix for {prefix!r}, got {result}"
        assert not result.is_complete

    full = parse_plan_prefix(
        '{"actions":[{"type":"MOVE","target":"loc_1"},{"type":"REST"}],'
        '"final_state":{"location":"loc_1","energy":9}}'
    )
    assert full.syntax_valid
    assert full.is_complete
    assert len(full.actions) == 2
    assert full.actions[0] == Action(type="MOVE", target="loc_1")
    assert full.actions[1] == Action(type="REST")


def test_parse_plan_prefix_rejects_malformed_and_schema_errors() -> None:
    bad_inputs = [
        '{"wrong_key": []}',
        '{"actions": []}',
        '{"actions": [{"type": "TELEPORT", "target": "loc_1"}]}',
        '{"actions": [{"type": "TELEPORT"',
        '{"actions": [{"type": "MOVE", "resource": "res_0"}]}',
        '{"actions": [{"type": "REST", "target": "loc_0"}]}',
        '{"actions": [{"type": "MOVE", "extra": 1',
        '{"actions": [123',
        "not json at all",
    ]
    for bad in bad_inputs:
        result = parse_plan_prefix(bad)
        assert not result.syntax_valid, f"Expected invalid syntax for {bad!r}, got {result}"


def test_validate_action_grammar_enforces_exact_arguments() -> None:
    assert validate_action_grammar(Action(type="MOVE", target="loc_1"))[0]
    assert validate_action_grammar(Action(type="COLLECT", resource="res_0"))[0]
    assert validate_action_grammar(Action(type="REST"))[0]
    assert not validate_action_grammar(Action(type="MOVE"))[0]
    assert not validate_action_grammar(Action(type="MOVE", target="loc_1", resource="res_0"))[0]
    assert not validate_action_grammar(Action(type="WAIT", target="loc_0"))[0]


# -- deterministic potentials -------------------------------------------------


def test_non_privileged_potentials_syntax_legality_terminal() -> None:
    scenario = _make_simple_scenario()
    syntax_pot = SyntaxPrefixPotential()
    legality_pot = ActionLegalityPotential()
    terminal_pot = TerminalVerifierPotential()

    assert not syntax_pot.privileged
    assert not legality_pot.privileged
    assert not terminal_pot.privileged

    valid_actions = [
        Action(type="MOVE", target="loc_1"),
        Action(type="COLLECT", resource="res_0"),
        Action(type="MOVE", target="loc_0"),
        Action(type="DEPOSIT", resource="res_0"),
    ]
    engine = TransitionEngine(scenario.spec)
    reached, _, final_state, _ = engine.replay(scenario, valid_actions)
    assert reached

    text = format_plan_json(valid_actions, final_state=final_state)
    s_score = syntax_pot.score_text(text)
    l_score = legality_pot.score_text(scenario, text)
    t_score = terminal_pot.score_text(scenario, text)

    assert s_score.valid and s_score.weight == 1.0 and not s_score.privileged
    assert l_score.valid and l_score.weight == 1.0 and l_score.metadata["goal_reached"] is True
    assert t_score.valid and t_score.weight == 1.0 and t_score.verifier_calls == 1

    # Illegal first action is zeroed immediately.
    illegal_score = legality_pot.score_actions(scenario, [Action(type="MOVE", target="loc_2")])
    assert not illegal_score.valid
    assert illegal_score.weight == 0.0
    assert illegal_score.log_weight == -math.inf
    assert illegal_score.reason_code == "illegal_not_adjacent"


def test_privileged_bfs_potential_telescopes_and_flags_privileged() -> None:
    scenario = _make_simple_scenario()
    bfs_pot = PrivilegedBfsDistancePotential(beta=0.5)
    assert bfs_pot.privileged is True

    sol = solve(scenario)
    assert sol.solvable
    engine = TransitionEngine(scenario.spec)
    state = scenario.initial_state
    prev_dist, _ = bfs_pot.remaining_distance(scenario, state, 0)
    assert prev_dist == len(sol.actions)

    total_log_weight = 0.0
    for step_idx, action in enumerate(sol.actions, start=1):
        res = engine.step(state, action)
        assert res.legal and res.next_state is not None
        state = res.next_state
        score = bfs_pot.score_state(scenario, state, step_idx, previous_distance=prev_dist)
        assert score.privileged is True
        assert score.valid is True
        total_log_weight += score.log_weight
        prev_dist = score.metadata["remaining_bfs_distance"]

    # Product of telescoping ratios equals exp(+beta * d_0) since d_T = 0.
    assert prev_dist == 0
    assert math.isclose(total_log_weight, 0.5 * len(sol.actions), rel_tol=1e-9)

    # Impossible remaining budget yields weight 0.
    impossible = bfs_pot.score_state(scenario, scenario.initial_state, scenario.step_limit)
    assert not impossible.valid
    assert impossible.weight == 0.0


# -- SMC math & degeneracy analytics ------------------------------------------


def test_smc_weight_and_resampling_invariants() -> None:
    assert normalize_log_weights([-math.inf, -math.inf]) == [0.0, 0.0]
    w = normalize_log_weights([-1000.0, -1000.0, -1000.0, -1000.0])
    assert all(math.isclose(x, 0.25) for x in w)
    assert math.isclose(effective_sample_size(w), 4.0)
    assert math.isclose(effective_sample_size([1.0, 0.0, 0.0, 0.0]), 1.0)
    assert effective_sample_size([0.0, 0.0]) == 0.0

    rng1 = random.Random(123)
    rng2 = random.Random(123)
    idx1 = systematic_resample([0.7, 0.2, 0.1, 0.0], rng1)
    idx2 = systematic_resample([0.7, 0.2, 0.1, 0.0], rng2)
    assert idx1 == idx2
    assert len(idx1) == 4
    assert 3 not in idx1

    with pytest.raises(ValueError, match="non-positive"):
        systematic_resample([0.0, 0.0], rng1)


def test_binary_verifier_degeneracy_analytics() -> None:
    # Extreme cases.
    zero = compute_binary_verifier_degeneracy(0.0, group_size=8, num_particles=16)
    assert zero.grpo_zero_variance_prob == 1.0
    assert zero.smc_collapse_prob == 1.0
    assert zero.smc_survival_prob == 0.0
    assert zero.smc_conditional_expected_ess == 0.0

    one = compute_binary_verifier_degeneracy(1.0, group_size=8, num_particles=16)
    assert one.grpo_zero_variance_prob == 1.0
    assert one.smc_collapse_prob == 0.0
    assert one.smc_survival_prob == 1.0
    assert one.smc_conditional_expected_ess == 16.0

    # Intermediate regime (v1 B6/B6-R reference scale: G=8, p=0.10 -> zero-var ~ 0.4305).
    low_p = compute_binary_verifier_degeneracy(0.10, group_size=8, num_particles=16)
    assert math.isclose(low_p.grpo_all_fail_prob, 0.9**8, rel_tol=1e-12)
    assert math.isclose(low_p.grpo_zero_variance_prob, 0.9**8 + 0.1**8, rel_tol=1e-12)
    assert math.isclose(low_p.smc_survival_prob, 1.0 - 0.9**16, rel_tol=1e-12)
    assert math.isclose(
        low_p.smc_conditional_expected_ess,
        (16 * 0.10) / (1.0 - 0.9**16),
        rel_tol=1e-12,
    )


# -- search / SMC methods & compute ledger ------------------------------------


def test_all_inference_methods_and_ledger_break_even() -> None:
    generator = ScenarioGenerator(seed=7)
    scenarios = generator.generate("unit-fam0", ["movement", "collection", "deposit"], count=6)
    backend = MockActionProposalModel(illegal_prob=0.30, optimal_prob=0.55)
    rng = random.Random(42)

    ledger = InferenceComputeLedger()
    ledger.register_training_compute(
        TrainingComputeRecord(endpoint_id="B4v2", training_gpu_hours=3.0, gpu_type="G4")
    )

    for scenario in scenarios:
        g_out = run_greedy(scenario, backend)
        cg_out = run_constrained_greedy(scenario, backend)
        bon_out = run_best_of_n(scenario, backend, n=4, rng=rng)
        beam_out = run_legality_pruned_beam(scenario, backend, beam_width=4)
        smc_out = run_smc(scenario, backend, num_particles=4, rng=rng, ess_threshold=0.5)
        priv_out = run_smc(
            scenario,
            backend,
            num_particles=4,
            rng=rng,
            ess_threshold=0.5,
            use_privileged_bfs=True,
        )

        # Privileged flag strictly isolated.
        assert not g_out.privileged
        assert not cg_out.privileged
        assert not bon_out.privileged
        assert not beam_out.privileged
        assert not smc_out.privileged
        assert priv_out.privileged is True

        # Constrained greedy never takes an illegal action.
        legality = ActionLegalityPotential().score_actions(scenario, cg_out.actions)
        assert legality.valid

        # Compute accounting is strictly positive.
        for outcome in (g_out, cg_out, bon_out, beam_out, smc_out, priv_out):
            assert outcome.prefill_tokens > 0
            assert outcome.generated_tokens > 0
            assert outcome.verifier_calls >= 1
            ledger.record_episode(
                EpisodeComputeRecord(
                    episode_id=scenario.scenario_id,
                    suite="unit_test",
                    endpoint_id="B4v2",
                    method=outcome.method,
                    particle_budget=outcome.particle_budget,
                    privileged=outcome.privileged,
                    passed=outcome.passed,
                    verifier_score=outcome.verifier_score,
                    reason_code=outcome.reason_code,
                    prefill_tokens=outcome.prefill_tokens,
                    generated_tokens=outcome.generated_tokens,
                    accelerator_seconds=outcome.accelerator_seconds,
                    verifier_calls=outcome.verifier_calls,
                    final_ess=outcome.ess_trace[-1] if outcome.ess_trace else None,
                    min_ess_fraction=(
                        min(outcome.ess_trace) / outcome.particle_budget
                        if outcome.ess_trace
                        else None
                    ),
                    resample_count=len(outcome.resample_steps),
                )
            )

    summaries = ledger.summarize()
    assert len(summaries) == 6
    assert sum(1 for s in summaries if s.privileged) == 1

    # Break-even query count: 2.0 GPU-h delta (7200 s) / 1.5 added GPU-s per query = 4800 queries.
    be = InferenceComputeLedger.break_even_queries(
        added_inference_gpu_seconds_per_query=1.5,
        training_gpu_hours_delta=2.0,
    )
    assert be is not None and math.isclose(be, 4800.0)
    assert InferenceComputeLedger.break_even_queries(
        added_inference_gpu_seconds_per_query=0.0,
        training_gpu_hours_delta=2.0,
    ) is None


def test_smc_handles_total_particle_collapse_cleanly() -> None:
    scenario = _make_simple_scenario()
    always_illegal = MockActionProposalModel(illegal_prob=1.0, optimal_prob=0.0)
    out = run_smc(scenario, always_illegal, num_particles=4, rng=random.Random(0))
    assert not out.passed
    assert out.active_particles_final == 0
    assert out.reason_code == "smc_all_particles_collapsed"
    assert out.ess_trace == (0.0,)


# -- config & CLI end-to-end checks -------------------------------------------


def test_unit1_config_matches_frozen_manifest_and_cli_dry_run(tmp_path: Path) -> None:
    cfg_path = REPO_ROOT / "configs/protocols/v2_it/unit1_playworld_v1.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    manifest = json.loads(
        (REPO_ROOT / cfg["data"]["freeze_manifest_path"]).read_text(encoding="utf-8")
    )
    assert cfg["data"]["expected_manifest_fingerprint"] == manifest["manifest_fingerprint"]
    assert cfg["clb_separation"]["outside_v2_clb_scope"] is True
    assert cfg["tuning"]["max_configurations"] == 3
    assert cfg["tuning"]["forbid_frozen_eval_suites"] is True

    out_json = tmp_path / "dry_run_summary.json"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/v2_it/run_v2_it_eval.py"),
        "--config",
        str(cfg_path),
        "--freeze-manifest",
        str(REPO_ROOT / cfg["data"]["freeze_manifest_path"]),
        "--dry-run-mock",
        "--dry-run-episodes",
        "4",
        "--output",
        str(out_json),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["mode"] == "dry_run_mock"
    assert payload["episode_count"] == 24
    assert len(payload["summaries"]) == 6

    # Without --dry-run-mock the CLI must fail closed (never silently mock).
    fail_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/v2_it/run_v2_it_eval.py"),
        "--config",
        str(cfg_path),
        "--freeze-manifest",
        str(REPO_ROOT / cfg["data"]["freeze_manifest_path"]),
    ]
    fail_proc = subprocess.run(
        fail_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False
    )
    assert fail_proc.returncode != 0


# -- GPU backend helper unit tests (CPU-only, no torch required) --------------


def test_hf_backend_helpers_truncation_formatting_and_sha_check(tmp_path: Path) -> None:
    scenario = _make_simple_scenario()
    prompt = format_scenario_prompt(scenario)
    assert "World spec (JSON):" in prompt
    assert '"actions"' in prompt

    world_actions = enumerate_world_actions(scenario)
    assert Action(type="REST") in world_actions
    assert Action(type="WAIT") in world_actions
    assert Action(type="MOVE", target="loc_1") in world_actions
    assert Action(type="COLLECT", resource="res_0") in world_actions
    assert Action(type="DEPOSIT", resource="res_0") in world_actions

    act1 = Action(type="MOVE", target="loc_1")
    act2 = Action(type="COLLECT", resource="res_0")
    assert format_action_sft_json(act1) == '{"target": "loc_1", "type": "MOVE"}'
    assert format_actions_prefix_sft([]) == '{"actions": ['
    assert format_actions_prefix_sft([act1]) == '{"actions": [{"target": "loc_1", "type": "MOVE"}'
    assert format_actions_prefix_sft([act1, act2]) == (
        '{"actions": [{"target": "loc_1", "type": "MOVE"}, '
        '{"resource": "res_0", "type": "COLLECT"}'
    )

    sample_gen = (
        '{"actions": [{"target": "loc_1", "type": "MOVE"}, '
        '{"resource": "res_0", "type": "COLLECT"}], "final_state": {"energy": 5}}'
    )
    cut1 = truncate_after_action_delimiter(sample_gen, 1)
    cut2 = truncate_after_action_delimiter(sample_gen, 2)
    cut3 = truncate_after_action_delimiter(sample_gen, 3)
    assert cut1 == ('{"actions": [{"target": "loc_1", "type": "MOVE"},', False)
    assert cut2 == (sample_gen, True)
    assert cut3 is None

    # Action closed right at chunk boundary with no delimiter yet -> None (continue generating).
    no_delim = '{"actions": [{"target": "loc_1", "type": "MOVE"}'
    assert truncate_after_action_delimiter(no_delim, 1) is None

    # Adapter SHA-256 verification fail-closed check.
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    weights = adapter_dir / "adapter_model.safetensors"
    weights.write_bytes(b"playworld-test-weights")
    actual = verify_adapter_file_sha256(adapter_dir, "")
    assert verify_adapter_file_sha256(adapter_dir, actual) == actual
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_adapter_file_sha256(adapter_dir, "sha256:" + "0" * 64)

    from axiom_world.inference_time.hf_backend import HFPlayWorldBackend

    assert HFPlayWorldBackend._common_prefix_len([[1, 2, 3, 4], [1, 2, 3, 5]]) == 3
    assert HFPlayWorldBackend._common_prefix_len([[1, 2, 3], [1, 2, 3]]) == 2
    assert HFPlayWorldBackend._common_prefix_len([[1, 2], [9, 2]]) == 0


# -- paired statistics & Holm-Bonferroni tests --------------------------------


def test_paired_statistics_and_holm_bonferroni() -> None:
    a = [1.0] * 40 + [0.0] * 10
    b = [0.0] * 50
    delta, low, high = paired_bootstrap_ci(a, b, resamples=2000, seed=42)
    assert math.isclose(delta, 0.8)
    assert low > 0.6 and high <= 1.0
    p_sig = paired_sign_flip_pvalue(a, b, iterations=2000, seed=42)
    assert p_sig < 0.005

    # Identical sequences yield p = 1.0.
    assert paired_sign_flip_pvalue(a, a, iterations=500, seed=42) == 1.0

    c1 = evaluate_paired_contrast("strong", a, b, resamples=2000, seed=42)
    c2 = evaluate_paired_contrast("null", a, a, resamples=500, seed=42)
    adjusted = apply_holm_bonferroni([c1, c2], alpha=0.05)
    assert adjusted[0].significant_holm is True
    assert adjusted[1].significant_holm is False
    assert adjusted[0].holm_adjusted_p is not None and adjusted[0].holm_adjusted_p <= 0.01
    assert adjusted[1].holm_adjusted_p == 1.0


