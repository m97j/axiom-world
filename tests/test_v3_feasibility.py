"""Unit and mock end-to-end tests for Protocol v3 Feasibility Unit 1 (§13).

All behavioral and E2E tests operate strictly on synthetic or disjoint dev
episodes to preserve Rule 1 (no evaluation on frozen diagnostic suites prior
to pre-registration freeze). Structural invariant tests verify build-time
properties of the frozen generator.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from axiom_world.v3_feasibility import (
    FAMILY_NAMES,
    ActiveSysIdEigActor,
    DirectLLMActor,
    ExecutableHypothesisLLMActor,
    FixedSequenceActor,
    GenerationOutput,
    LeakageGuard,
    LeakageViolationError,
    PrivilegedOracleActor,
    RandomExperimentActor,
    SafeHypothesisSandbox,
    SMCHypothesisLLMActor,
    aggregate_pilot_report,
    build_diagnostic_suites,
    compute_exact_posterior,
    evaluate_mechanism,
    evaluate_pre_pilot_gate,
    get_family,
    holm_bonferroni_adjust,
    load_frozen_suites,
    paired_bootstrap_ci,
    paired_sign_flip_permutation_p,
    run_episode,
)
from axiom_world.v3_feasibility.mechanisms import build_suite_episodes


class _MockSyntheticGenerator:
    """Deterministic mock TextGenerator supporting Direct, ExecHyp, and SMC actors."""

    def __init__(self, *, mode: str = "perfect_exec", malformed: bool = False) -> None:
        self.mode = mode
        self.malformed = malformed
        self.calls: int = 0

    @staticmethod
    def _family_candidate_code(family_id: str) -> list[str]:
        if family_id == "threshold_vs_linear_gate":
            return [
                (
                    "def transition(state, intervention):\n"
                    "    return state['a'] * intervention['u'] + state['b'] * intervention['v'] + state['c0']"
                ),
                (
                    "def transition(state, intervention):\n"
                    "    lin = state['a'] * intervention['u'] + state['b'] * intervention['v'] + state['c0']\n"
                    "    ceil_val = state['a'] * 2 + state['b'] * 2 + state['c0']\n"
                    "    return min(lin, ceil_val)"
                ),
                (
                    "def transition(state, intervention):\n"
                    "    u = intervention['u']\n"
                    "    v = intervention['v']\n"
                    "    lin = state['a'] * u + state['b'] * v + state['c0']\n"
                    "    du = max(0, u - 2)\n"
                    "    dv = max(0, v - 2)\n"
                    "    return lin + du * du + dv * dv"
                ),
                (
                    "def transition(state, intervention):\n"
                    "    u = intervention['u']\n"
                    "    v = intervention['v']\n"
                    "    lin = state['a'] * u + state['b'] * v + state['c0']\n"
                    "    du = max(0, u - 2)\n"
                    "    dv = max(0, v - 2)\n"
                    "    return lin + 3 * du - dv"
                ),
            ]
        if family_id == "causal_switch_circuit":
            return [
                (
                    "def transition(state, intervention):\n"
                    "    xs = [intervention['x0'], intervention['x1'], intervention['x2']]\n"
                    "    p = xs[state['wire_order'][0]]\n"
                    "    return p ^ state['invert_out']"
                ),
                (
                    "def transition(state, intervention):\n"
                    "    xs = [intervention['x0'], intervention['x1'], intervention['x2']]\n"
                    "    q = xs[state['wire_order'][1]]\n"
                    "    return q ^ state['invert_out']"
                ),
                (
                    "def transition(state, intervention):\n"
                    "    xs = [intervention['x0'], intervention['x1'], intervention['x2']]\n"
                    "    p = xs[state['wire_order'][0]]\n"
                    "    q = xs[state['wire_order'][1]]\n"
                    "    raw = 1 if (p == 1 and q == 1) else 0\n"
                    "    return raw ^ state['invert_out']"
                ),
                (
                    "def transition(state, intervention):\n"
                    "    xs = [intervention['x0'], intervention['x1'], intervention['x2']]\n"
                    "    p = xs[state['wire_order'][0]]\n"
                    "    q = xs[state['wire_order'][1]]\n"
                    "    r = xs[state['wire_order'][2]]\n"
                    "    raw = 1 if (p + q + r >= 2) else 0\n"
                    "    return raw ^ state['invert_out']"
                ),
            ]
        if family_id == "conservation_vs_decay_flow":
            return [
                "def transition(state, intervention):\n    return state['s0'] + intervention['inject']",
                (
                    "def transition(state, intervention):\n"
                    "    return min(state['s0'] + intervention['inject'], state['s0'] + state['cap_offset'])"
                ),
                (
                    "def transition(state, intervention):\n"
                    "    return max(0, state['s0'] + intervention['inject'] - state['leak_rate'] * intervention['wait'])"
                ),
                (
                    "def transition(state, intervention):\n"
                    "    cap = state['s0'] + state['cap_offset']\n"
                    "    return max(0, min(state['s0'] + intervention['inject'], cap) - state['leak_rate'] * intervention['wait'])"
                ),
            ]
        return [
            (
                "def transition(state, intervention):\n"
                "    v = state['s0']\n"
                "    step = state['delta'] * intervention['k']\n"
                "    for op in [intervention['op1'], intervention['op2']]:\n"
                "        if op == 'INC':\n"
                "            v = v + step\n"
                "        elif op == 'SUB':\n"
                "            v = v - step\n"
                "        else:\n"
                "            v = v * 2\n"
                "    return v"
            ),
            (
                "def transition(state, intervention):\n"
                "    v = state['s0']\n"
                "    step = state['delta'] * intervention['k']\n"
                "    for op in [intervention['op2'], intervention['op1']]:\n"
                "        if op == 'INC':\n"
                "            v = v + step\n"
                "        elif op == 'SUB':\n"
                "            v = v - step\n"
                "        else:\n"
                "            v = v * 2\n"
                "    return v"
            ),
            (
                "def transition(state, intervention):\n"
                "    s0 = state['s0']\n"
                "    step = state['delta'] * intervention['k']\n"
                "    f = s0\n"
                "    for op in [intervention['op1'], intervention['op2']]:\n"
                "        f = f + step if op == 'INC' else (f - step if op == 'SUB' else f * 2)\n"
                "    r = s0\n"
                "    for op in [intervention['op2'], intervention['op1']]:\n"
                "        r = r + step if op == 'INC' else (r - step if op == 'SUB' else r * 2)\n"
                "    return max(f, r)"
            ),
            (
                "def transition(state, intervention):\n"
                "    s0 = state['s0']\n"
                "    step = state['delta'] * intervention['k']\n"
                "    f = s0\n"
                "    for op in [intervention['op1'], intervention['op2']]:\n"
                "        f = f + step if op == 'INC' else (f - step if op == 'SUB' else f * 2)\n"
                "    r = s0\n"
                "    for op in [intervention['op2'], intervention['op1']]:\n"
                "        r = r + step if op == 'INC' else (r - step if op == 'SUB' else r * 2)\n"
                "    return min(f, r)"
            ),
        ]

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 1024,
        seed: int = 42,
    ) -> GenerationOutput:
        del temperature, top_p, max_new_tokens
        self.calls += 1
        if self.malformed:
            return GenerationOutput(text="not json at all", prompt_tokens=10, completion_tokens=5)

        user_msg = messages[-1]["content"]
        sys_msg = messages[0]["content"]
        fam_match = re.search(r"Family:\s*([a-z0-9_]+)", user_msg)
        family_id = fam_match.group(1) if fam_match else FAMILY_NAMES[0]
        cand_ids = re.findall(r"-\s+id=([A-Za-z0-9_]+),\s+args=.*,\s+cost=", user_msg)
        held_ids = re.findall(r"-\s+id=(h_[A-Za-z0-9_]+),\s+args=", user_msg)

        if "Sequential Monte Carlo" in sys_msg:
            pool = self._family_candidate_code(family_id)
            pick = pool[(seed + self.calls) % len(pool)]
            payload = {"out_of_family": False, "hypotheses": [pick]}
        elif "world-model synthesis agent" in sys_msg:
            pool = self._family_candidate_code(family_id)
            payload = {
                "out_of_family": False,
                "fallback_intervention_id": cand_ids[0] if cand_ids else "",
                "hypotheses": pool,
            }
        elif "Held-out test interventions" in user_msg:
            payload = {
                "out_of_family": False,
                "predictions": [
                    {"intervention_id": hid, "output": 0, "confidence": 0.90} for hid in held_ids
                ],
            }
        else:
            payload = {
                "intervention_id": cand_ids[self.calls % len(cand_ids)] if cand_ids else "",
                "out_of_family": False,
                "rationale": "Select candidate probe",
            }
        return GenerationOutput(
            text=json.dumps(payload),
            prompt_tokens=120,
            completion_tokens=80,
            truncated=False,
        )


def test_build_suites_invariants_and_passive_equivalence() -> None:
    suites = build_diagnostic_suites()
    assert len(suites["diag_in_family"]) == 120
    assert len(suites["diag_cost_asymmetric"]) == 60
    assert len(suites["diag_mechanism_shift"]) == 60
    assert len(suites["diag_dev_sanity"]) == 20

    for sname, eps in suites.items():
        for ep in eps:
            assert ep.hidden_params == {}
            post, empty = compute_exact_posterior(
                ep.family_id, ep.public_state, ep.hidden_params, ep.passive_observations
            )
            assert not empty, f"Empty passive posterior on {sname}/{ep.episode_id}"
            assert all(abs(p - 0.25) < 1e-9 for p in post.values())
            if sname == "diag_cost_asymmetric":
                assert {c.cost for c in ep.candidate_interventions} == {1, 2, 4}
            elif sname in {"diag_in_family", "diag_mechanism_shift"}:
                assert {c.cost for c in ep.candidate_interventions} == {1}


def test_sandbox_blocks_security_and_runtime_hazards() -> None:
    sb = SafeHypothesisSandbox()
    # Valid transition
    ok_res = sb.evaluate(
        "def transition(state, intervention):\n    return state['a'] * intervention['u'] + state['c0']",
        {"a": 2, "c0": 1},
        {"u": 3},
    )
    assert ok_res.ok and ok_res.output == 7 and not ok_res.security_violation

    # Forbidden imports, attributes, dunders, unbounded ranges, and power bombs
    malicious_cases = [
        "import os\ndef transition(state, intervention):\n    return 0",
        "def transition(state, intervention):\n    return state.get('a', 0)",
        "def transition(state, intervention):\n    return __import__('os').getpid()",
        "def transition(state, intervention):\n    return sum(range(1000))",
        "def transition(state, intervention):\n    return 2 ** 1000",
        "def transition(state, intervention):\n    return 1 << 100",
    ]
    for code in malicious_cases:
        res = sb.evaluate(code, {"a": 1}, {"u": 1})
        assert not res.ok and res.security_violation, f"Failed to block: {code}"

    # Syntax errors are caught without flagging security violation
    syn = sb.evaluate("def transition(state, intervention):\n    return (", {"a": 1}, {"u": 1})
    assert not syn.ok and syn.error_kind == "syntax_error" and not syn.security_violation

    # Non-int return rejected cleanly
    bad_ret = sb.evaluate("def transition(state, intervention):\n    return 'abc'", {"a": 1}, {"u": 1})
    assert not bad_ret.ok and bad_ret.error_kind == "invalid_return_type"


def test_leakage_guard_fail_closed() -> None:
    ep = build_suite_episodes("diag_mechanism_shift", 1, seed=999, mechanism_shift=True)[0]
    view = LeakageGuard.build_actor_view(ep, ep.passive_observations, remaining_steps=3)
    assert view.actor_episode_token.startswith("ep_")
    assert "diag_mechanism_shift" not in json.dumps(view.to_dict())
    assert ep.true_mechanism_id not in json.dumps(view.to_dict())

    with pytest.raises(LeakageViolationError):
        LeakageGuard.assert_clean_payload({"true_mechanism_id": ep.true_mechanism_id}, ep)
    with pytest.raises(LeakageViolationError):
        LeakageGuard.assert_clean_payload(f"hint: {ep.true_mechanism_id}", ep)
    with pytest.raises(LeakageViolationError):
        LeakageGuard.assert_clean_payload("suite is diag_mechanism_shift", ep)


def test_active_sysid_achieves_zero_regret_and_perfect_in_family_identification() -> None:
    # Disjoint synthetic seed (never touches frozen suites)
    synth_eps = build_suite_episodes(
        "synth_in_family", per_family_count=4, seed=7777, cost_asymmetric=True, mechanism_shift=False
    )
    active = ActiveSysIdEigActor()
    oracle = PrivilegedOracleActor()
    rand = RandomExperimentActor(base_seed=42)
    fixed = FixedSequenceActor()

    for idx, ep in enumerate(synth_eps):
        r_act = run_episode(ep, active, episode_index=idx)
        r_orc = run_episode(ep, oracle, episode_index=idx)
        r_rnd = run_episode(ep, rand, episode_index=idx)
        r_fix = run_episode(ep, fixed, episode_index=idx)

        assert r_act.replay_exact_match
        assert r_orc.replay_exact_match
        assert r_rnd.replay_exact_match
        assert r_fix.replay_exact_match
        assert r_act.mean_eig_cost_regret == 0.0
        assert r_act.held_out_acc == 1.0, f"ActiveSysID missed on {ep.episode_id}"
        assert r_orc.held_out_acc == 1.0
        assert not r_act.privileged
        assert r_orc.privileged


def test_mechanism_shift_empty_version_space_detection_and_calibration() -> None:
    shift_eps = build_suite_episodes(
        "synth_shift", per_family_count=2, seed=8888, cost_asymmetric=False, mechanism_shift=True
    )
    active = ActiveSysIdEigActor()
    oracle = PrivilegedOracleActor()
    for idx, ep in enumerate(shift_eps):
        r_act = run_episode(ep, active, episode_index=idx)
        r_orc = run_episode(ep, oracle, episode_index=idx)
        assert r_act.replay_exact_match
        assert r_act.shift_detected, f"ActiveSysID failed to detect shift on {ep.episode_id}"
        assert r_act.overconfident_wrong_rate == 0.0
        assert r_orc.held_out_acc == 1.0 and r_orc.shift_detected


def test_mock_llm_actors_e2e_replay_and_pre_pilot_gate() -> None:
    dev_eps = build_suite_episodes(
        "synth_dev", per_family_count=2, seed=5555, cost_asymmetric=True, mechanism_shift=False
    )
    sb = SafeHypothesisSandbox()
    direct = DirectLLMActor(_MockSyntheticGenerator())
    exec_hyp = ExecutableHypothesisLLMActor(_MockSyntheticGenerator(), sandbox=sb)
    smc = SMCHypothesisLLMActor(_MockSyntheticGenerator(), sandbox=sb, num_particles=4)

    dev_res = {
        direct.condition_id: [run_episode(ep, direct, sb, episode_index=i) for i, ep in enumerate(dev_eps)],
        exec_hyp.condition_id: [run_episode(ep, exec_hyp, sb, episode_index=i) for i, ep in enumerate(dev_eps)],
        smc.condition_id: [run_episode(ep, smc, sb, episode_index=i) for i, ep in enumerate(dev_eps)],
    }
    for cond_id, rows in dev_res.items():
        for r in rows:
            assert r.replay_exact_match, f"Replay mismatch in {cond_id}/{r.episode_id}: {r.replay_mismatches}"
            assert r.total_security_violations == 0
    # Executable-hypothesis mock knows the 4 nominal code templates -> 100% distinct initial + 100% held-out acc
    assert all(r.initial_consistent_distinct for r in dev_res["llm_exec_hyp"])
    assert all(r.held_out_acc == 1.0 for r in dev_res["llm_exec_hyp"])
    assert all(r.mean_eig_cost_regret == 0.0 for r in dev_res["llm_exec_hyp"])
    # Never repeat an already-executed deterministic candidate intervention when unqueried probes remain
    for r in dev_res["llm_exec_hyp"]:
        step_ids = [s.intervention_id for s in r.steps]
        assert len(step_ids) == len(set(step_ids)), f"Repeated deterministic probe in {r.episode_id}: {step_ids}"

    gate = evaluate_pre_pilot_gate(dev_res)
    assert gate["passed"]

    # Malformed output fails pre-pilot gate cleanly
    bad_direct = DirectLLMActor(_MockSyntheticGenerator(malformed=True))
    bad_gate = evaluate_pre_pilot_gate(
        {"llm_direct_no_exec_hyp": [run_episode(dev_eps[0], bad_direct, sb)]}
    )
    assert not bad_gate["passed"]


def test_statistical_helpers_and_report_aggregation() -> None:
    mean_d, lo, hi = paired_bootstrap_ci([1.0] * 20, [0.5] * 20, n_resamples=500, seed=42)
    assert abs(mean_d - 0.5) < 1e-6 and lo == 0.5 and hi == 0.5
    p = paired_sign_flip_permutation_p([1.0] * 20, [0.0] * 20, n_permutations=500, seed=42)
    assert p < 0.01
    adj = holm_bonferroni_adjust([0.001, 0.02, 0.04, 0.50])
    assert adj == [0.004, 0.06, 0.08, 0.5]

    # Aggregation on synthetic in-family + shift slices triggers all 4 V3D contrasts
    eps_in = build_suite_episodes("diag_in_family", 2, seed=3101)
    eps_sh = build_suite_episodes("diag_mechanism_shift", 2, seed=3102, mechanism_shift=True)
    all_eps = [*eps_in, *eps_sh]
    ep_map = {e.episode_id: e for e in all_eps}
    sb = SafeHypothesisSandbox()
    actors = [
        RandomExperimentActor(base_seed=42),
        ActiveSysIdEigActor(),
        DirectLLMActor(_MockSyntheticGenerator()),
        ExecutableHypothesisLLMActor(_MockSyntheticGenerator(), sandbox=sb),
    ]
    by_cond = {
        a.condition_id: [run_episode(ep, a, sb, episode_index=i) for i, ep in enumerate(all_eps)]
        for a in actors
    }
    report = aggregate_pilot_report(
        by_cond,
        ep_map,
        manifest_fingerprint="sha256:test",
        bootstrap_resamples=200,
        permutation_iterations=200,
    )
    assert report["is_v3_completion_claim"] is False
    assert report["isolation"]["outside_v2_clb_scope"] is True
    assert report["all_replays_exact_match"] is True
    assert len(report["confirmatory_contrasts"]) == 4
    assert all(c["status"] == "computed" for c in report["confirmatory_contrasts"])


def test_frozen_manifest_integrity_if_present() -> None:
    manifest_path = Path("data/v3/feasibility_unit1/freeze_manifest.json")
    if not manifest_path.exists():
        pytest.skip("Frozen manifest not yet generated")
    suites, manifest = load_frozen_suites(manifest_path)
    assert manifest["is_v3_completion_claim"] is False
    assert len(suites["diag_in_family"]) == 120
    assert len(suites["diag_cost_asymmetric"]) == 60
    assert len(suites["diag_mechanism_shift"]) == 60
    assert len(suites["diag_dev_sanity"]) == 20
    for fam in FAMILY_NAMES:
        assert get_family(fam).family_id == fam
        ep0 = suites["diag_in_family"][0]
        assert isinstance(
            evaluate_mechanism(
                ep0.family_id, ep0.true_mechanism_id, ep0.public_state, {}, ep0.passive_observations[0].args
            ),
            int,
        )
