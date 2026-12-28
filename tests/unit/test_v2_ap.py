"""CPU unit and mock-integration tests for Protocol v2-AP Unit 1."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from axiom_world.core.errors import AxiomError
from axiom_world.v2_ap import (
    SYSTEMS_SCOPE_LABEL,
    TRAIN_AP_FAMILIES,
    VAL_AP_FAMILIES,
    CalibratedPrompt,
    CheckpointCandidate,
    CurriculumScheduler,
    DifficultyBand,
    GuardrailConfig,
    GuardrailMonitor,
    ParetoPoint,
    ReplayExample,
    RolloutGroup,
    SingleGpuSystemsProfiler,
    StepSystemsRecord,
    StepTelemetry,
    SupervisedReplayMixer,
    adaptive_entropy_coef,
    assert_no_leakage,
    assign_difficulty_band,
    asymmetric_clipped_surrogate_mean,
    build_diversified_prompt_pool,
    compare_break_even,
    compute_group_advantages,
    compute_pareto_frontier,
    evaluate_pilot_gate,
    filter_zero_variance_groups,
    run_ap1b_fresh_seed_confirmatory_family,
    run_ap1b_sensitivity_family,
    run_ap_confirmatory_family,
    schulman_k3_kl_mean,
    schulman_k3_kl_scalar,
    select_best_checkpoint,
    summarize_multi_seed_deltas,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs/protocols/v2_ap/unit1_playworld_v1.yaml"
UNIT1B_CONFIG_PATH = REPO_ROOT / "configs/protocols/v2_ap/unit1b_playworld_v1.yaml"
FREEZE_PATH = REPO_ROOT / "data/v1/eval_suites/freeze_manifest.json"


# ---------------------------------------------------------------------------
# 1. Config contract & leakage-exclusion invariants
# ---------------------------------------------------------------------------


def test_v2_ap_config_contract_and_clb_separation() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["protocol_version"] == "v2-AP-unit1"
    assert cfg["clb_separation"]["outside_v2_clb_scope"] is True
    assert cfg["clb_separation"]["uses_clb_checkpoints"] is False
    assert cfg["clb_separation"]["uses_clb_eval_suites"] is False
    assert cfg["clb_separation"]["is_clb_distributed_rl"] is False
    assert cfg["clb_separation"]["systems_characterization_scope"] == SYSTEMS_SCOPE_LABEL
    assert cfg["parent_initialization"]["merge_adapter"] is False
    assert cfg["parent_initialization"]["dual_adapter_ref_kl"] is True
    assert cfg["parent_initialization"]["modules_to_save"] == ["lm_head", "embed_tokens"]
    assert set(cfg["data"]["forbid_comp_ood_primitive_pair"]) == {"capacity", "deposit"}
    assert len(cfg["evaluation"]["confirmatory_contrasts"]) == 5


def test_leakage_gate_blocks_eval_family_and_comp_ood_pair() -> None:
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    eval_fams = set(freeze["eval_family_ids"])
    # Default families pass cleanly
    assert_no_leakage({**TRAIN_AP_FAMILIES, **VAL_AP_FAMILIES}, eval_fams)

    # Family-ID overlap must fail closed
    with pytest.raises(AxiomError, match="overlap frozen eval"):
        assert_no_leakage({"eval_id-fam0": (["movement", "collection"], 6)}, eval_fams)

    # Compositional-OOD primitive pair (capacity + deposit) must fail closed
    with pytest.raises(AxiomError, match="Compositional-OOD leakage"):
        assert_no_leakage(
            {"train-ap-bad": (["movement", "collection", "capacity", "deposit"], 6)},
            eval_fams,
        )


def test_build_diversified_prompt_pool_deterministic_and_solvable() -> None:
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    eval_fams = set(freeze["eval_family_ids"])
    t1, v1, s1, m1 = build_diversified_prompt_pool(
        seed=99, train_per_family=2, val_per_family=2, eval_family_ids=eval_fams
    )
    t2, v2, s2, m2 = build_diversified_prompt_pool(
        seed=99, train_per_family=2, val_per_family=2, eval_family_ids=eval_fams
    )
    assert len(t1) == 2 * len(TRAIN_AP_FAMILIES)
    assert len(v1) == 2 * len(VAL_AP_FAMILIES)
    assert len(s1) == len(t1)
    assert [r.id for r in t1] == [r.id for r in t2]
    assert [r.id for r in v1] == [r.id for r in v2]
    assert m1 == m2
    # Confirm zero comp-OOD pairs anywhere in generated scenarios
    for rec in (*t1, *v1):
        prims = set(rec.scenario["spec"]["rule_primitives"])
        assert not {"capacity", "deposit"}.issubset(prims)


# ---------------------------------------------------------------------------
# 2. Difficulty banding & 3-stage curriculum scheduler
# ---------------------------------------------------------------------------


def test_assign_difficulty_band_boundaries() -> None:
    assert assign_difficulty_band(1.0) is DifficultyBand.TRIVIAL
    assert assign_difficulty_band(0.875) is DifficultyBand.EASY_FRONTIER
    assert assign_difficulty_band(0.625) is DifficultyBand.EASY_FRONTIER
    assert assign_difficulty_band(0.5) is DifficultyBand.CORE_FRONTIER
    assert assign_difficulty_band(0.125) is DifficultyBand.CORE_FRONTIER
    assert assign_difficulty_band(0.0) is DifficultyBand.HARD_ZERO
    with pytest.raises(ValueError):
        assign_difficulty_band(1.1)


def test_curriculum_scheduler_stage_progression_and_redistribution() -> None:
    prompts = [
        CalibratedPrompt(
            record_id=f"p-{band.value}-{i}",
            family_id="train-ap-fam0",
            prompt_text="prompt",
            scenario_json="{}",
            parent_passes=k,
            calibration_rollouts=8,
            parent_pass_rate=k / 8.0,
            band=band,
        )
        for band, k in [
            (DifficultyBand.TRIVIAL, 8),
            (DifficultyBand.EASY_FRONTIER, 6),
            (DifficultyBand.CORE_FRONTIER, 3),
            (DifficultyBand.HARD_ZERO, 0),
        ]
        for i in range(4)
    ]
    sched = CurriculumScheduler(prompts, total_updates=200, seed=7)
    assert sched.stage_for_step(1).name == "stage1_stabilize"
    assert sched.stage_for_step(100).name == "stage2_frontier_push"
    assert sched.stage_for_step(190).name == "stage3_consolidate"

    w1 = sched.effective_weights(10)
    assert DifficultyBand.TRIVIAL not in w1
    assert math.isclose(sum(w1.values()), 1.0, rel_tol=1e-9)

    w3 = sched.effective_weights(180)
    assert w3[DifficultyBand.HARD_ZERO] > w1[DifficultyBand.HARD_ZERO]
    assert DifficultyBand.TRIVIAL in w3

    # Edge case: missing HARD_ZERO redistributes cleanly without crashing
    partial = [p for p in prompts if p.band is not DifficultyBand.HARD_ZERO]
    sched_partial = CurriculumScheduler(partial, total_updates=200, seed=7)
    wp = sched_partial.effective_weights(100)
    assert math.isclose(sum(wp.values()), 1.0, rel_tol=1e-9)
    assert len(sched_partial.sample_batch(100, 4)) == 4


# ---------------------------------------------------------------------------
# 3. Zero-variance filtering, unbiased advantages, k3 KL, entropy, SFT replay
# ---------------------------------------------------------------------------


def test_zero_variance_group_filtering_catches_all_fail_partial_credit() -> None:
    # All-fail group with tiny pass_gated score variation (0.01..0.05)
    all_fail = RolloutGroup(
        prompt_id="p-fail",
        rewards=(0.01, 0.02, 0.03, 0.05),
        passed=(False, False, False, False),
        format_valid=(True, True, True, True),
        truncated=(False, False, False, False),
        completion_tokens=(50, 55, 60, 65),
    )
    all_pass = RolloutGroup(
        prompt_id="p-pass",
        rewards=(1.0, 1.0, 1.0, 1.0),
        passed=(True, True, True, True),
        format_valid=(True, True, True, True),
        truncated=(False, False, False, False),
        completion_tokens=(40, 42, 44, 41),
    )
    mixed = RolloutGroup(
        prompt_id="p-mixed",
        rewards=(0.05, 0.95, 0.04, 1.0),
        passed=(False, True, False, True),
        format_valid=(True, True, True, True),
        truncated=(False, False, False, False),
        completion_tokens=(45, 48, 49, 44),
    )
    res = filter_zero_variance_groups([all_fail, all_pass, mixed], filter_binary_zero_var=True)
    assert len(res.valid_groups) == 1
    assert res.valid_groups[0].prompt_id == "p-mixed"
    assert res.filtered_out == 2
    assert math.isclose(res.binary_zero_var_frac, 2 / 3, rel_tol=1e-6)


def test_centered_unbiased_advantages_prevent_noise_amplification() -> None:
    tiny_noise = [0.020, 0.021, 0.020, 0.021]
    centered = compute_group_advantages(tiny_noise, mode="centered_unbiased")
    normed = compute_group_advantages(tiny_noise, mode="normalized")
    assert math.isclose(sum(centered), 0.0, abs_tol=1e-9)
    assert max(abs(a) for a in centered) < 0.001
    # Normalized blows tiny 0.001 partial-credit jitter up to O(1.0)
    assert max(abs(a) for a in normed) > 0.9


def test_schulman_k3_kl_and_adaptive_entropy_and_asymmetric_clip() -> None:
    assert schulman_k3_kl_scalar(-1.0, -1.0) == 0.0
    assert schulman_k3_kl_scalar(-1.0, -1.5) > 0.0
    assert schulman_k3_kl_scalar(-1.5, -1.0) > 0.0
    assert schulman_k3_kl_mean([-1.0, -0.5], [-1.2, -0.4]) > 0.0

    # Adaptive entropy ramps up when below floor and zeros out above ceiling
    c_low = adaptive_entropy_coef(0.02, base=0.01, max_coef=0.04, target_floor=0.06, target_ceiling=0.25)
    c_mid = adaptive_entropy_coef(0.12, base=0.01, max_coef=0.04, target_floor=0.06, target_ceiling=0.25)
    c_high = adaptive_entropy_coef(0.30, base=0.01, max_coef=0.04, target_floor=0.06, target_ceiling=0.25)
    assert c_low > c_mid == 0.01
    assert c_high == 0.0

    # Clip-higher allows ratio 1.25 (> 1.20) when advantage > 0
    loss_higher = asymmetric_clipped_surrogate_mean(
        [math.log(1.25)], [0.0], [1.0], eps_low=0.20, eps_high=0.28
    )
    loss_sym = asymmetric_clipped_surrogate_mean(
        [math.log(1.25)], [0.0], [1.0], eps_low=0.20, eps_high=0.20
    )
    assert loss_higher < loss_sym  # more negative loss = larger unclipped positive objective


def test_supervised_replay_mixer_blocks_p1_holdout_leakage() -> None:
    pw = [ReplayExample("pw-1", "playworld", "p", "r")]
    p1 = [ReplayExample("p1-hold-1", "p1_general", "q", "a")]
    with pytest.raises(AxiomError, match="P1 holdout leakage"):
        SupervisedReplayMixer(pw, p1, p1_holdout_ids={"p1-hold-1"})

    mixer = SupervisedReplayMixer(pw, p1, p1_holdout_ids={"p1-hold-999"}, playworld_fraction=0.7, seed=42)
    batch = mixer.sample(20)
    assert len(batch) == 20
    assert any(ex.source == "playworld" for ex in batch)
    assert any(ex.source == "p1_general" for ex in batch)


# ---------------------------------------------------------------------------
# 4. Guardrails, Pilot Gate, and zero-eval-leakage checkpoint selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expected_code", "kwargs"),
    [
        ("NON_FINITE_ABORT", {"total_loss": float("nan")}),
        ("ENTROPY_COLLAPSE_ABORT", {"policy_entropy": 0.01}),
        ("KL_DIVERGENCE_ABORT", {"kl_to_parent": 0.50}),
        ("STARVATION_ABORT", {"effective_zero_var_frac": 0.80}),
        ("FORMAT_COLLAPSE_ABORT", {"format_valid_rate": 0.70, "truncation_rate": 0.25}),
    ],
)
def test_guardrail_monitor_triggers_all_pre_registered_aborts(
    expected_code: str, kwargs: dict
) -> None:
    monitor = GuardrailMonitor(
        GuardrailConfig(
            rolling_window=5,
            warmup_updates=2,
            max_consecutive_non_finite=3,
            entropy_abort_consecutive=4,
            kl_abort_consecutive=4,
            starvation_abort_consecutive=4,
            format_abort_consecutive=4,
        )
    )
    triggered = None
    for step in range(1, 20):
        params = {
            "step": step,
            "total_loss": 0.2,
            "grad_norm": 0.5,
            "policy_entropy": 0.12,
            "kl_to_parent": 0.05,
            "raw_zero_var_frac": 0.2,
            "effective_zero_var_frac": 0.1,
            "format_valid_rate": 0.99,
            "truncation_rate": 0.0,
            "train_pass_rate": 0.5,
        }
        params.update(kwargs)
        dec = monitor.update(StepTelemetry(**params))
        if dec.should_abort:
            triggered = dec.reason_code
            break
    assert triggered == expected_code


def test_pilot_gate_and_checkpoint_selection() -> None:
    ok = evaluate_pilot_gate(
        had_hard_abort=False,
        pilot_val_pass_rate=0.45,
        parent_val_pass_rate=0.42,
        rolling_entropy=0.11,
        rolling_kl=0.06,
        format_valid_rate=0.99,
        truncation_rate=0.005,
        pilot_p1_probe_acc=0.83,
        parent_p1_probe_acc=0.84,
    )
    assert ok.passed is True
    assert ok.failed_checks == ()

    bad = evaluate_pilot_gate(
        had_hard_abort=False,
        pilot_val_pass_rate=0.35,
        parent_val_pass_rate=0.42,
        rolling_entropy=0.01,
        rolling_kl=0.25,
        format_valid_rate=0.90,
        truncation_rate=0.05,
        pilot_p1_probe_acc=0.75,
        parent_p1_probe_acc=0.84,
    )
    assert bad.passed is False
    assert len(bad.failed_checks) == 6

    cands = [
        CheckpointCandidate("ckpt-40", 40, val_pass_rate=0.50, p1_probe_acc=0.83, truncation_rate=0.0),
        # Higher val_pass but violates P1 retention drop (>0.03) -> must be excluded
        CheckpointCandidate("ckpt-80", 80, val_pass_rate=0.65, p1_probe_acc=0.78, truncation_rate=0.0),
        # Eligible highest
        CheckpointCandidate("ckpt-120", 120, val_pass_rate=0.58, p1_probe_acc=0.82, truncation_rate=0.01),
    ]
    chosen = select_best_checkpoint(cands, parent_p1_probe_acc=0.84)
    assert chosen is not None
    assert chosen.checkpoint_id == "ckpt-120"


# ---------------------------------------------------------------------------
# 5. Secondary §8 systems profiler, unified Pareto frontier, and AP-Q1..Q5
# ---------------------------------------------------------------------------


def test_systems_profiler_explicit_scope_labels_and_math() -> None:
    prof = SingleGpuSystemsProfiler(gpu_name="NVIDIA A100-SXM4-80GB")
    prof.record(
        StepSystemsRecord(
            step=1,
            episodes_generated=32,
            rollout_tokens_generated=3200,
            rollout_gen_seconds=8.0,
            verifier_seconds=0.2,
            ref_logprob_seconds=0.8,
            policy_backward_seconds=1.0,
            sft_replay_seconds=0.0,
            total_step_seconds=10.0,
            peak_vram_gb=48.5,
            allocated_vram_gb=31.2,
        )
    )
    summary = prof.summarize()
    assert summary["systems_characterization_scope"] == "secondary_single_gpu_only"
    assert summary["is_clb_distributed_rl"] is False
    assert math.isclose(summary["rollout_tokens_per_s"], 400.0, rel_tol=1e-6)
    assert math.isclose(summary["phase_time_shares"]["cpu_verifier_scoring"], 0.02, rel_tol=1e-6)
    assert summary["peak_vram_gb"] == 48.5


def test_pareto_frontier_break_even_and_confirmatory_family() -> None:
    b4_bon16 = ParetoPoint("B4v2", "best_of_n", 16, 3.5, 1.59, 0.7993, 0.6967)
    ap_greedy = ParetoPoint("AP1", "greedy", 1, 13.5, 0.28, 0.8050, 0.7100)
    b6r_greedy = ParetoPoint("B6-R", "greedy", 1, 15.5, 0.32, 0.3507, 0.2400)

    be = compare_break_even(ap_greedy, b4_bon16)
    assert be.regime == "finite_breakeven_a_wins_large_n"
    # (13.5 - 3.5) * 3600 / (1.59 - 0.28) = 36000 / 1.31 = 27480.9 queries
    assert be.break_even_queries is not None
    assert abs(be.break_even_queries - 27480.9) < 1.0

    dom = compare_break_even(ap_greedy, b6r_greedy)
    assert dom.regime == "a_strictly_dominates"

    # At small horizon N=1,000, B4v2 BoN16 is cheaper; at N=100,000, AP1 greedy dominates both.
    f_small = compute_pareto_frontier([b4_bon16, ap_greedy, b6r_greedy], query_horizon=1_000)
    assert b4_bon16 in f_small and ap_greedy in f_small and b6r_greedy not in f_small
    f_large = compute_pareto_frontier([b4_bon16, ap_greedy, b6r_greedy], query_horizon=100_000)
    assert f_large == [ap_greedy]

    fam = run_ap_confirmatory_family(
        ap1_greedy_all5=[1.0] * 30 + [0.0] * 10,
        b6r_greedy_all5=[1.0] * 12 + [0.0] * 28,
        b4v2_greedy_all5=[1.0] * 18 + [0.0] * 22,
        ap1_greedy_comp_ood=[1.0] * 14 + [0.0] * 6,
        b4v2_greedy_comp_ood=[1.0] * 8 + [0.0] * 12,
        ap1_bon16_all5=[1.0] * 34 + [0.0] * 6,
        b6r_bon16_all5=[1.0] * 20 + [0.0] * 20,
        ap1_p1_holdout=[1.0] * 17 + [0.0] * 3,
        b4v2_p1_holdout=[1.0] * 17 + [0.0] * 3,
        resamples=300,
    )
    assert len(fam) == 5
    assert fam[0].significant_holm is True
    assert fam[4].delta == 0.0
    assert fam[4].significant_holm is False


# ---------------------------------------------------------------------------
# 6. End-to-end CPU CLI mock-integration tests
# ---------------------------------------------------------------------------


def test_cli_end_to_end_pool_train_and_eval_mock(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pool"
    train_dir = tmp_path / "train"
    eval_dir = tmp_path / "eval"

    r_pool = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/v2_ap/build_v2_ap_prompt_pool.py"),
            "--train-per-family",
            "2",
            "--val-per-family",
            "2",
            "--output-dir",
            str(pool_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_pool.returncode == 0, r_pool.stderr
    assert (pool_dir / "pool_manifest.json").is_file()

    r_train = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/v2_ap/run_v2_ap_unit1_train.py"),
            "--dry-run-mock",
            "--mock-updates",
            "8",
            "--mock-pilot-updates",
            "4",
            "--output-dir",
            str(train_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_train.returncode == 0, r_train.stderr
    train_receipt = json.loads((train_dir / "train_receipt.json").read_text(encoding="utf-8"))
    assert train_receipt["clb_separation"]["is_clb_distributed_rl"] is False
    assert train_receipt["systems_profile"]["systems_characterization_scope"] == SYSTEMS_SCOPE_LABEL
    assert train_receipt["pilot_gate"] is not None

    r_eval = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/v2_ap/run_v2_ap_unit1_eval_and_pareto.py"),
            "--dry-run-mock",
            "--episodes-per-suite",
            "6",
            "--output-dir",
            str(eval_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_eval.returncode == 0, r_eval.stderr
    eval_summary = json.loads((eval_dir / "eval_and_pareto_summary.json").read_text(encoding="utf-8"))
    assert eval_summary["all_replays_exact_match"] is True
    assert len(eval_summary["confirmatory_holm_family"]) == 5
    assert "N_10000" in eval_summary["unified_pareto_frontiers"]


# ---------------------------------------------------------------------------
# 7. Protocol v2-AP Unit 1b (3-seed paired-parent + relaxed-KL sensitivity)
# ---------------------------------------------------------------------------


def test_v2_ap_unit1b_config_contract_zero_amendment_and_pinned_parents() -> None:
    cfg = yaml.safe_load(UNIT1B_CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["protocol_version"] == "v2-AP-unit1b"
    assert cfg["zero_amendment_target"] is True
    assert cfg["clb_separation"]["outside_v2_clb_scope"] is True
    assert cfg["clb_separation"]["is_clb_distributed_rl"] is False
    assert cfg["clb_separation"]["systems_characterization_scope"] == SYSTEMS_SCOPE_LABEL
    assert cfg["base_model"]["merge_adapter"] is False
    assert cfg["base_model"]["dual_adapter_ref_kl"] is True
    assert cfg["base_model"]["modules_to_save"] == ["lm_head", "embed_tokens"]

    # Zero-amendment pre-calibrated entropy thresholds anchored to Unit 1 H_0 = 0.0390
    assert cfg["guardrails"]["empirical_parent_h0_reference"] == pytest.approx(0.0390)
    assert cfg["guardrails"]["min_rolling_entropy"] == pytest.approx(0.012)
    assert cfg["guardrails"]["pilot_gate"]["min_entropy"] == pytest.approx(0.020)

    # All 3 new arms pinned with cryptographic parent SHAs
    arms = cfg["arms"]
    assert set(arms) == {"AP1-s43", "AP1-s44", "AP1-s42-relaxed"}
    assert arms["AP1-s43"]["parent_endpoint_id"] == "B4v2-s43"
    assert arms["AP1-s43"]["parent_adapter_weights_sha256"].startswith("sha256:701d4344")
    assert arms["AP1-s43"]["beta_kl"] == pytest.approx(0.04)
    assert arms["AP1-s43"]["total_updates"] == 200
    assert arms["AP1-s44"]["parent_endpoint_id"] == "B4v2-s44"
    assert arms["AP1-s44"]["parent_adapter_weights_sha256"].startswith("sha256:9e578ea0")
    assert arms["AP1-s42-relaxed"]["beta_kl"] == pytest.approx(0.01)
    assert arms["AP1-s42-relaxed"]["total_updates"] == 400
    assert arms["AP1-s42-relaxed"]["reuse_stage_a_from_campaign"] == "aw-v2-ap-unit1-20261228"
    assert len(cfg["evaluation"]["fresh_seed_confirmatory_contrasts"]) == 5
    assert len(cfg["evaluation"]["sensitivity_confirmatory_contrasts"]) == 4


def test_unit1b_relaxed_arm_proportional_400_step_curriculum() -> None:
    pool = [
        CalibratedPrompt("e1", "train-ap-0", "p", "{}", 6, 8, 0.75, DifficultyBand.EASY_FRONTIER),
        CalibratedPrompt("c1", "train-ap-0", "p", "{}", 3, 8, 0.375, DifficultyBand.CORE_FRONTIER),
        CalibratedPrompt("h1", "train-ap-0", "p", "{}", 0, 8, 0.0, DifficultyBand.HARD_ZERO),
        CalibratedPrompt("t1", "train-ap-0", "p", "{}", 8, 8, 1.0, DifficultyBand.TRIVIAL),
    ]
    sched = CurriculumScheduler(pool, total_updates=400, seed=42)
    assert sched.stage_for_step(1).name == "stage1_stabilize"
    assert sched.stage_for_step(140).name == "stage1_stabilize"
    assert sched.stage_for_step(141).name == "stage2_frontier_push"
    assert sched.stage_for_step(300).name == "stage2_frontier_push"
    assert sched.stage_for_step(301).name == "stage3_consolidate"
    assert sched.stage_for_step(400).name == "stage3_consolidate"


def test_unit1b_fresh_seed_confirmatory_and_sensitivity_families() -> None:
    fresh = run_ap1b_fresh_seed_confirmatory_family(
        ap1_bon4_all5_fresh=[1.0] * 140 + [0.0] * 60,
        b4v2_bon4_all5_fresh=[1.0] * 100 + [0.0] * 100,
        ap1_bon4_comp_ood_fresh=[1.0] * 45 + [0.0] * 35,
        b4v2_bon4_comp_ood_fresh=[1.0] * 25 + [0.0] * 55,
        ap1_bon16_all5_fresh=[1.0] * 140 + [0.0] * 60,
        b4v2_bon16_all5_fresh=[1.0] * 170 + [0.0] * 30,
        b6r_bon16_all5_repeated=[1.0] * 90 + [0.0] * 110,
        ap1_p1_holdout_fresh=[1.0] * 82 + [0.0] * 18,
        b4v2_p1_holdout_fresh=[1.0] * 81 + [0.0] * 19,
        resamples=400,
        alpha=0.05,
        seed=42,
    )
    by_id = {c.contrast_id: c for c in fresh}
    assert len(by_id) == 5
    assert by_id["AP1b-Q1a_ap1_vs_b4v2_bon4_all5_fresh_s43_s44"].delta > 0.15
    assert by_id["AP1b-Q1a_ap1_vs_b4v2_bon4_all5_fresh_s43_s44"].significant_holm is True
    assert by_id["AP1b-Q1b_ap1_vs_b4v2_bon4_comp_ood_fresh_s43_s44"].significant_holm is True
    assert by_id["AP1b-Q1c_ap1_vs_b4v2_bon16_all5_fresh_s43_s44"].delta < -0.10
    assert by_id["AP1b-Q1c_ap1_vs_b4v2_bon16_all5_fresh_s43_s44"].significant_holm is True
    assert by_id["AP1b-Q2_ap1_vs_b6r_bon16_all5_fresh_s43_s44"].significant_holm is True
    assert by_id["AP1b-Q3_ap1_vs_b4v2_p1_retention_fresh_s43_s44"].significant_holm is False

    sens = run_ap1b_sensitivity_family(
        relaxed_greedy_all5=[1.0] * 65 + [0.0] * 35,
        b4v2_greedy_all5=[1.0] * 40 + [0.0] * 60,
        ap1_s42_greedy_all5=[1.0] * 42 + [0.0] * 58,
        relaxed_bon16_all5=[1.0] * 60 + [0.0] * 40,
        ap1_s42_bon16_all5=[1.0] * 80 + [0.0] * 20,
        relaxed_p1_holdout=[1.0] * 79 + [0.0] * 21,
        b4v2_p1_holdout=[1.0] * 80 + [0.0] * 20,
        resamples=400,
        alpha=0.05,
        seed=42,
    )
    s_by_id = {c.contrast_id: c for c in sens}
    assert len(s_by_id) == 4
    assert s_by_id["AP1b-S1_relaxed_vs_b4v2_greedy_all5_s42"].significant_holm is True
    assert s_by_id["AP1b-S3_relaxed_vs_ap1_bon16_all5_s42"].delta < 0.0
    assert s_by_id["AP1b-S4_relaxed_vs_b4v2_p1_retention_s42"].significant_holm is False


def test_summarize_multi_seed_deltas_sign_consistency_and_sd() -> None:
    agg = summarize_multi_seed_deltas(
        "best_of_n_4_all5",
        {42: 0.60, 43: 0.62, 44: 0.64},
        {42: 0.55, 43: 0.56, 44: 0.57},
    )
    assert agg.seeds == (42, 43, 44)
    assert agg.mean_delta == pytest.approx(0.06)
    assert agg.sd_delta == pytest.approx(0.01)
    assert agg.positive_seeds == 3
    assert agg.negative_seeds == 0
    assert agg.sign_consistent is True

    mixed = summarize_multi_seed_deltas(
        "greedy_all5",
        {42: 0.45, 43: 0.42, 44: 0.46},
        {42: 0.44, 43: 0.44, 44: 0.44},
    )
    assert mixed.sign_consistent is False
    assert mixed.positive_seeds == 2
    assert mixed.negative_seeds == 1


def test_unit1b_analysis_cli_dry_run_mock(tmp_path: Path) -> None:
    out_dir = tmp_path / "unit1b_mock"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/v2_ap/run_v2_ap_unit1b_analysis.py"),
            "--dry-run-mock",
            "--episodes-per-suite",
            "10",
            "--resamples",
            "200",
            "--output-dir",
            str(out_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out_dir / "unit1b_analysis_summary.json").read_text(encoding="utf-8"))
    assert summary["protocol_version"] == "v2-AP-unit1b"
    assert summary["zero_amendment_target"] is True
    assert summary["clb_separation"]["is_clb_distributed_rl"] is False
    assert len(summary["fresh_seed_confirmatory_family"]) == 5
    assert len(summary["sensitivity_confirmatory_family"]) == 4
    assert len(summary["recipe_3seed_summaries"]) == 2
    assert "N_10000" in summary["unified_pareto_frontiers"]
