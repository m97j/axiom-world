"""CLI pipeline for Protocol V3-R Unit 1 (CPU mock E2E, GPU SFT, GPU RL, 4-axis eval, aggregation).

Supports:
- ``--mode cpu-mock-e2e`` (CPU-only): Validates fail-closed SHA-256 manifests for both
  ``data/v3_r/unit1`` and untouched ``data/v3/feasibility_unit1``, exercises the
  complete SFT/RL DAPO + Dr.GRPO + Schulman k3 KL + adaptive entropy +
  ``GuardrailMonitor`` + Step-40 Pilot Gate + unmerged ``PEFT BF16`` serving
  parity gate + 100% CPU replay + 6-slot Holm–Bonferroni ``V3R-Q1..Q5``
  pipeline strictly on ``val_v3r_dev`` and synthetic fixtures (zero access to
  frozen ``eval_v3r_id`` or ``eval_v3_unseen_family`` before pre-reg freeze).
- ``--mode gpu-sft``: Trains Arm 1 (``V3R-SFT``) unmerged LoRA BF16 adapter on
  ``train_v3r_sft.jsonl`` (+ optional disjoint ``P1`` replay) with completion-only
  loss masking and ``val_v3r_dev`` checkpoint selection.
- ``--mode gpu-rl``: Trains Arm 2 (``V3R-RL``) from sealed ``V3R-SFT`` using dual
  unmerged PEFT adapters (``policy`` trainable + ``ref`` frozen) with DAPO
  dynamic zero-variance filtering, Dr.GRPO centered advantages, Schulman k3 KL,
  adaptive entropy, SFT/P1 replay, ``GuardrailMonitor``, and Step-40 Pilot Gate.
- ``--mode gpu-eval-arm``: Runs mandatory 20-episode unmerged ``PEFT BF16``
  serving parity gate on ``val_v3r_dev`` followed by resumable evaluation across
  ``eval_v3r_id``, ``eval_v3_unseen_family``, and ``eval_v3_mechanism_shift``
  with 100% CPU replay verification.
- ``--mode aggregate-report``: Independently replays and aggregates traces for
  ``V3R-Base``, ``V3R-SFT``, ``V3R-RL``, ``random_experiment``, and
  ``active_sysid_eig`` across all 4 frozen axes and computes ``V3R-Q1..Q5``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import yaml

from axiom_world.v2_ap.guards import (
    GuardrailConfig,
    GuardrailMonitor,
    StepTelemetry,
    evaluate_pilot_gate,
)
from axiom_world.v2_ap.objective import (
    ReplayExample,
    RolloutGroup,
    SupervisedReplayMixer,
    adaptive_entropy_coef,
    asymmetric_clipped_surrogate_mean,
    compute_group_advantages,
    compute_rl_step_loss_torch,
    filter_zero_variance_groups,
    schulman_k3_kl_mean,
)
from axiom_world.v3_feasibility.actors import (
    ExecutableHypothesisLLMActor,
    HuggingFaceChatGenerator,
)
from axiom_world.v3_feasibility.mechanisms import DiagnosticEpisode
from axiom_world.v3_feasibility.metrics import EpisodeResult, StepTrace
from axiom_world.v3_feasibility.runner import load_frozen_suites
from axiom_world.v3_feasibility.sandbox import SafeHypothesisSandbox
from axiom_world.v3_r.evaluator import (
    ActiveSysIdAnyV3Actor,
    RandomAnyV3Actor,
    evaluate_serving_parity_gate,
    evaluate_v3r_confirmatory_family,
    replay_verify_v3r_episode,
    run_v3r_episode,
    summarize_v3r_arm,
)
from axiom_world.v3_r.leakage import assert_zero_family_overlap
from axiom_world.v3_r.rewards import score_v3r_rl_group
from axiom_world.v3_r.sft_data import build_rl_prompt_records, build_sft_turns_from_episodes
from axiom_world.v3_r.train_families import (
    build_h_train_episodes,
    get_train_family,
    get_train_reference_code,
)

# Import manifest loader from sibling build script dynamically via helper
UNSEEN_EVAL_SUITES: tuple[str, ...] = ("diag_in_family", "diag_cost_asymmetric")
SHIFT_EVAL_SUITE: str = "diag_mechanism_shift"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _build_sandbox(cfg: dict[str, Any]) -> SafeHypothesisSandbox:
    sb = cfg["sandbox"]
    return SafeHypothesisSandbox(
        max_code_chars=int(sb["max_code_chars"]),
        max_ast_nodes=int(sb["max_ast_nodes"]),
        max_loop_bound=int(sb["max_loop_iterations"]),
    )


def _assert_unmerged_peft_contract(cfg: dict[str, Any]) -> None:
    if bool(cfg["model"].get("merge_adapter", False)):
        raise RuntimeError(
            "CONTRACT VIOLATION: Protocol V3-R Unit 1 strictly forbids merge_adapter=True "
            "(unmerged PEFT BF16 is mandatory)."
        )


def _verify_both_manifests(cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, list[DiagnosticEpisode]], dict[str, Any]]:
    """Verify both V3-R manifest and untouched v3-feasibility manifest fail-closed."""
    assert_zero_family_overlap()
    data_cfg = cfg["data"]
    v3r_manifest_path = Path(data_cfg["v3r_freeze_manifest_path"])
    if not v3r_manifest_path.is_file():
        raise FileNotFoundError(f"V3-R freeze manifest missing: {v3r_manifest_path}")
    v3r_manifest = json.loads(v3r_manifest_path.read_text(encoding="utf-8"))
    expected_v3r_fp = data_cfg.get("expected_v3r_manifest_fp")
    if expected_v3r_fp and v3r_manifest.get("manifest_fingerprint") != expected_v3r_fp:
        raise RuntimeError(
            f"V3-R manifest fingerprint mismatch: expected {expected_v3r_fp}, "
            f"got {v3r_manifest.get('manifest_fingerprint')}"
        )

    v3_feas_path = Path(data_cfg["v3_feasibility_manifest_path"])
    unseen_suites, unseen_manifest = load_frozen_suites(v3_feas_path)
    expected_unseen_fp = str(data_cfg["expected_v3_feasibility_manifest_fp"])
    if unseen_manifest.get("manifest_fingerprint") != expected_unseen_fp:
        raise RuntimeError(
            f"Untouched v3-feasibility manifest mismatch: expected {expected_unseen_fp}, "
            f"got {unseen_manifest.get('manifest_fingerprint')}"
        )
    return v3r_manifest, unseen_suites, unseen_manifest


def _load_v3r_split(v3r_manifest_path: Path, split_name: str) -> list[DiagnosticEpisode]:
    manifest = json.loads(v3r_manifest_path.read_text(encoding="utf-8"))
    entry = manifest["frozen_eval_suites"][split_name]
    fpath = v3r_manifest_path.parent / str(entry["filename"])
    if _sha256_file(fpath) != entry["file_sha256"]:
        raise RuntimeError(f"SHA-256 mismatch loading {fpath}")
    return [
        DiagnosticEpisode.from_dict(json.loads(line))
        for line in fpath.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _episode_result_from_dict(data: dict[str, Any]) -> EpisodeResult:
    steps = tuple(
        StepTrace(
            step_index=int(s["step_index"]),
            intervention_id=str(s["intervention_id"]),
            args=dict(s["args"]),
            cost=int(s["cost"]),
            output=int(s["output"]),
            eig_bits=float(s["eig_bits"]),
            eig_per_cost=float(s["eig_per_cost"]),
            optimal_eig_bits=float(s["optimal_eig_bits"]),
            optimal_eig_per_cost=float(s["optimal_eig_per_cost"]),
            eig_regret_bits=float(s["eig_regret_bits"]),
            eig_cost_regret=float(s["eig_cost_regret"]),
            version_space_empty=bool(s["version_space_empty"]),
            parse_valid=bool(s["parse_valid"]),
            truncated=bool(s["truncated"]),
            prompt_tokens=int(s["prompt_tokens"]),
            completion_tokens=int(s["completion_tokens"]),
            syntax_valid_hypotheses=int(s["syntax_valid_hypotheses"]),
            consistent_hypotheses=int(s["consistent_hypotheses"]),
            distinct_consistent_hypotheses=int(s["distinct_consistent_hypotheses"]),
            total_proposed_hypotheses=int(s["total_proposed_hypotheses"]),
            security_violations=int(s["security_violations"]),
            ess=float(s["ess"]) if s.get("ess") is not None else None,
        )
        for s in data["steps"]
    )
    return EpisodeResult(
        condition_id=str(data["condition_id"]),
        privileged=bool(data["privileged"]),
        episode_id=str(data["episode_id"]),
        suite=str(data["suite"]),
        family_id=str(data["family_id"]),
        is_mechanism_shift=bool(data["is_mechanism_shift"]),
        steps=steps,
        predictions={str(k): int(v) for k, v in data["predictions"].items()},
        confidences={str(k): float(v) for k, v in data["confidences"].items()},
        surviving_hypotheses=tuple(str(c) for c in data["surviving_hypotheses"]),
        surviving_weights=tuple(float(w) for w in data["surviving_weights"]),
        shift_detected=bool(data["shift_detected"]),
        predicted_mechanism_id=data.get("predicted_mechanism_id"),
        held_out_acc=float(data["held_out_acc"]),
        brier_score=float(data["brier_score"]),
        overconfident_wrong_rate=float(data["overconfident_wrong_rate"]),
        mean_eig_regret=float(data["mean_eig_regret"]),
        mean_eig_cost_regret=float(data["mean_eig_cost_regret"]),
        total_experiment_cost=int(data["total_experiment_cost"]),
        initial_consistent_distinct=bool(data["initial_consistent_distinct"]),
        syntax_valid_rate=(
            float(data["syntax_valid_rate"]) if data.get("syntax_valid_rate") is not None else None
        ),
        total_security_violations=int(data["total_security_violations"]),
        parse_valid_all_calls=bool(data["parse_valid_all_calls"]),
        any_truncated=bool(data["any_truncated"]),
        total_prompt_tokens=int(data["total_prompt_tokens"]),
        total_completion_tokens=int(data["total_completion_tokens"]),
        replay_exact_match=bool(data["replay_exact_match"]),
        replay_mismatches=tuple(str(m) for m in data.get("replay_mismatches", ())),
    )


def _run_arm_resumable(
    actor: Any,
    episodes: list[DiagnosticEpisode],
    trace_path: Path,
    sandbox: SafeHypothesisSandbox,
    *,
    arm_name: str,
) -> list[EpisodeResult]:
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[str, EpisodeResult] = {}
    if trace_path.exists():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = _episode_result_from_dict(json.loads(line))
                completed[rec.episode_id] = rec

    ordered: list[EpisodeResult] = []
    with trace_path.open("a", encoding="utf-8") as fout:
        for idx, ep in enumerate(episodes):
            if ep.episode_id in completed:
                ordered.append(completed[ep.episode_id])
                continue
            res = run_v3r_episode(
                ep, actor, sandbox, episode_index=idx, condition_override=arm_name
            )
            fout.write(json.dumps(res.to_dict(), sort_keys=True) + "\n")
            fout.flush()
            ordered.append(res)
            if (idx + 1) % 20 == 0 or (idx + 1) == len(episodes):
                print(
                    f"[{arm_name}] {idx + 1}/{len(episodes)} "
                    f"(last_acc={res.held_out_acc:.3f}, replay_ok={res.replay_exact_match})",
                    flush=True,
                )
    return ordered


def _mock_rl_completion(prompt_record: dict[str, Any], *, quality: float, rng: random.Random) -> str:
    """Synthetic completion generator for CPU-only E2E verification (no GPU required)."""
    ep = DiagnosticEpisode.from_dict(prompt_record["episode"])
    fam = get_train_family(ep.family_id)
    if rng.random() > quality:
        # Constant-output degenerate hack or incomplete candidate to generate within-group contrast
        return json.dumps(
            {
                "out_of_family": False,
                "fallback_intervention_id": ep.candidate_interventions[0].intervention_id,
                "hypotheses": ["def transition(state, intervention):\n    return 0"],
            }
        )
    if ep.is_mechanism_shift:
        return json.dumps(
            {
                "out_of_family": True,
                "fallback_intervention_id": ep.candidate_interventions[0].intervention_id,
                "hypotheses": [get_train_reference_code(ep.family_id, fam.shifted_mechanism_id)],
            }
        )
    mids = list(fam.nominal_mechanism_ids)
    codes = [get_train_reference_code(ep.family_id, m) for m in mids]
    return json.dumps(
        {
            "out_of_family": False,
            "fallback_intervention_id": ep.candidate_interventions[0].intervention_id,
            "hypotheses": codes,
        }
    )


def run_cpu_mock_e2e(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Full CPU-only end-to-end verification strictly touching ZERO frozen eval episodes."""
    t0 = time.perf_counter()
    _assert_unmerged_peft_contract(cfg)
    v3r_manifest, _, unseen_manifest = _verify_both_manifests(cfg)
    sandbox = _build_sandbox(cfg)
    v3r_manifest_path = Path(cfg["data"]["v3r_freeze_manifest_path"])

    # Only touch val_v3r_dev (never eval_v3r_id or frozen unseen suites!)
    val_eps = _load_v3r_split(v3r_manifest_path, "val_v3r_dev")
    rng = random.Random(int(cfg["rl"]["seed"]))

    # 1. Verify deterministic SFT & RL pool builders + replay mixer (with P1 holdout exclusion)
    mini_train_eps = build_h_train_episodes(
        "mock_train", "train", per_family_count=4, seed=20270101, mechanism_shift_fraction=0.25
    )
    mini_sft = build_sft_turns_from_episodes(mini_train_eps, sandbox=sandbox, seed=42)
    mini_rl = build_rl_prompt_records(mini_train_eps)

    sft_replay = [
        ReplayExample(r["record_id"], "playworld", json.dumps(r["messages"]), r["assistant_response"])
        for r in mini_sft
    ]
    p1_replay = [
        ReplayExample(f"p1-train-{i}", "p1_general", f"Compute {i}+1.", f"#### {i + 1}")
        for i in range(12)
    ]
    mixer = SupervisedReplayMixer(
        sft_replay,
        p1_replay,
        p1_holdout_ids={"p1-holdout-0001"},
        playworld_fraction=0.85,
        seed=42,
    )
    replay_sample = mixer.sample(8)
    assert len(replay_sample) == 8

    # 2. Exercise DAPO + Dr.GRPO + Schulman k3 KL + adaptive entropy + GuardrailMonitor loop
    rl_cfg = cfg["rl"]
    h0 = 0.08
    monitor = GuardrailMonitor(
        GuardrailConfig(
            rolling_window=6,
            warmup_updates=2,
            min_rolling_entropy=h0 * float(rl_cfg["entropy_abort_ratio_of_h0"]),
            max_rolling_kl=float(rl_cfg["guardrails"]["max_rolling_kl"]),
            max_effective_zero_var_frac=float(rl_cfg["guardrails"]["max_effective_zero_var_frac"]),
            min_format_valid_rate=float(rl_cfg["guardrails"]["min_format_valid_rate"]),
            max_truncation_rate=float(rl_cfg["guardrails"]["max_truncation_rate"]),
        )
    )

    step_logs: list[dict[str, Any]] = []
    for step in range(1, 7):
        raw_groups: list[RolloutGroup] = []
        for _ in range(int(rl_cfg["prompts_per_update"])):
            pr = rng.choice(mini_rl)
            comps = [
                _mock_rl_completion(pr, quality=0.55 + 0.05 * step, rng=rng)
                for _ in range(int(rl_cfg["group_size"]))
            ]
            grp, _ = score_v3r_rl_group(
                pr,
                comps,
                truncated_flags=[False] * len(comps),
                completion_tokens=[120] * len(comps),
                sandbox=sandbox,
            )
            raw_groups.append(grp)
        filtered = filter_zero_variance_groups(
            raw_groups,
            filter_binary_zero_var=False,
            min_reward_std=float(rl_cfg["min_reward_std"]),
        )
        adv_sample = (
            compute_group_advantages(filtered.valid_groups[0].rewards, mode="centered_unbiased")
            if filtered.valid_groups
            else [0.0]
        )
        kl_val = schulman_k3_kl_mean([-1.2, -1.1, -1.3], [-1.18, -1.12, -1.27])
        ent_val = max(0.04, h0 - 0.002 * step)
        ent_coef = adaptive_entropy_coef(
            ent_val,
            base=float(rl_cfg["entropy_base_coef"]),
            max_coef=float(rl_cfg["entropy_max_coef"]),
            target_floor=h0 * float(rl_cfg["entropy_floor_ratio_of_h0"]),
        )
        surr = asymmetric_clipped_surrogate_mean(
            [-1.2, -1.1],
            [-1.21, -1.12],
            [adv_sample[0], adv_sample[-1]],
            eps_low=float(rl_cfg["eps_low"]),
            eps_high=float(rl_cfg["eps_high"]),
        )
        verdict = monitor.update(
            StepTelemetry(
                step=step,
                total_loss=surr,
                grad_norm=0.5,
                policy_entropy=ent_val,
                kl_to_parent=kl_val,
                raw_zero_var_frac=filtered.raw_zero_var_frac,
                effective_zero_var_frac=filtered.filtered_out / max(1, filtered.total_groups),
                format_valid_rate=1.0,
                truncation_rate=0.0,
                train_pass_rate=sum(sum(g.passed) for g in raw_groups) / max(1, sum(len(g.passed) for g in raw_groups)),
            )
        )
        assert not verdict.should_abort
        step_logs.append(
            {
                "step": step,
                "valid_groups": len(filtered.valid_groups),
                "kl_k3": round(kl_val, 6),
                "entropy_coef": round(ent_coef, 6),
                "surrogate_loss": round(surr, 6),
            }
        )

    pilot_gate = evaluate_pilot_gate(
        had_hard_abort=False,
        pilot_val_pass_rate=0.80,
        parent_val_pass_rate=0.75,
        rolling_entropy=0.07,
        rolling_kl=0.04,
        format_valid_rate=1.0,
        truncation_rate=0.0,
        pilot_p1_probe_acc=0.86,
        parent_p1_probe_acc=0.86,
    )
    assert pilot_gate.passed

    # 3. Run CPU actors on val_v3r_dev (20 eps) + test serving parity gate (pass unmerged, fail merged)
    dev_subset = val_eps[:20]
    bayes_dev = [run_v3r_episode(ep, ActiveSysIdAnyV3Actor(), sandbox, episode_index=i) for i, ep in enumerate(dev_subset)]
    rand_dev = [run_v3r_episode(ep, RandomAnyV3Actor(base_seed=42), sandbox, episode_index=i) for i, ep in enumerate(dev_subset)]
    assert all(r.replay_exact_match for r in bayes_dev)
    assert all(r.replay_exact_match for r in rand_dev)
    assert all(r.held_out_acc >= 0.9999 for r in bayes_dev)

    parity_ok = evaluate_serving_parity_gate(bayes_dev, merge_adapter=False)
    parity_bad = evaluate_serving_parity_gate(bayes_dev, merge_adapter=True)
    assert parity_ok["passed"] is True
    assert parity_bad["passed"] is False

    # 4. Exercise 6-slot Holm–Bonferroni V3R-Q1..Q5 on synthetic paired fixtures
    def _clone_with_suite(res_list: list[EpisodeResult], suite_name: str, cond: str) -> list[EpisodeResult]:
        out: list[EpisodeResult] = []
        for r in res_list:
            d = r.to_dict()
            d["suite"] = suite_name
            d["condition_id"] = cond
            d["episode_id"] = f"{suite_name}__{r.episode_id}"
            out.append(_episode_result_from_dict(d))
        return out

    syn_results = {
        "V3R-RL": (
            _clone_with_suite(bayes_dev, "diag_in_family", "V3R-RL")
            + _clone_with_suite(bayes_dev, "eval_v3r_id", "V3R-RL")
            + _clone_with_suite(bayes_dev, "diag_mechanism_shift", "V3R-RL")
        ),
        "V3R-SFT": _clone_with_suite(rand_dev, "diag_in_family", "V3R-SFT"),
        "V3R-Base": (
            _clone_with_suite(rand_dev, "diag_in_family", "V3R-Base")
            + _clone_with_suite(rand_dev, "eval_v3r_id", "V3R-Base")
            + _clone_with_suite(rand_dev, "diag_mechanism_shift", "V3R-Base")
        ),
        "random_experiment": _clone_with_suite(rand_dev, "diag_in_family", "random_experiment"),
    }
    holm_rows = evaluate_v3r_confirmatory_family(
        syn_results,
        p1_correct_by_arm={"V3R-RL": [1.0] * 40, "V3R-Base": [1.0] * 40},
        bootstrap_resamples=500,
        permutation_iterations=500,
        seed=42,
    )
    assert len(holm_rows) == 6
    assert all(r["status"] == "computed" for r in holm_rows)

    summary = {
        "mode": "cpu-mock-e2e",
        "status": "passed",
        "frozen_eval_episodes_touched": 0,
        "unseen_eval_episodes_touched": 0,
        "v3r_manifest_fingerprint": v3r_manifest["manifest_fingerprint"],
        "v3_feasibility_manifest_fingerprint": unseen_manifest["manifest_fingerprint"],
        "val_dev_bayes_acc": round(sum(r.held_out_acc for r in bayes_dev) / len(bayes_dev), 6),
        "val_dev_random_acc": round(sum(r.held_out_acc for r in rand_dev) / len(rand_dev), 6),
        "serving_parity_unmerged_passed": parity_ok["passed"],
        "serving_parity_merged_rejected": not parity_bad["passed"],
        "pilot_gate_passed": pilot_gate.passed,
        "rl_mock_steps": step_logs,
        "confirmatory_slots_verified": [r["contrast_id"] for r in holm_rows],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cpu_mock_e2e_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL strictly on newline boundaries (avoids Unicode line-break splitting)."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _extract_sft_pair(rec: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    """Extract (prompt_messages, assistant_response) for either V3-R or P1 SFT records."""
    if "assistant_response" in rec:
        return list(rec["messages"]), str(rec["assistant_response"])
    msgs = list(rec["messages"])
    if msgs and msgs[-1].get("role") == "assistant":
        return msgs[:-1], str(msgs[-1]["content"])
    raise ValueError(f"Unrecognized SFT record schema keys: {sorted(rec.keys())}")


def _load_base_causal_lm(model_cfg: dict[str, Any], torch_mod: Any) -> Any:
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {
        "revision": str(model_cfg["base_revision"]),
        "attn_implementation": str(model_cfg["attn_implementation"]),
        "device_map": "cuda:0" if torch_mod.cuda.is_available() else "auto",
    }
    try:
        return AutoModelForCausalLM.from_pretrained(
            str(model_cfg["base_repo_id"]), dtype=torch_mod.bfloat16, **kwargs
        )
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(
            str(model_cfg["base_repo_id"]), torch_dtype=torch_mod.bfloat16, **kwargs
        )


def _stop_token_ids(tokenizer: Any) -> list[int]:
    ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        ids.add(im_end)
    return sorted(ids)


def run_gpu_sft(
    cfg: dict[str, Any],
    *,
    train_sft_jsonl: Path,
    out_dir: Path,
    p1_replay_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Train Arm 1 (V3R-SFT) unmerged LoRA BF16 adapter strictly on H_train + optional P1 replay."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    _assert_unmerged_peft_contract(cfg)
    _verify_both_manifests(cfg)
    model_cfg = cfg["model"]
    sft_cfg = cfg["sft"]
    lora_cfg = model_cfg["lora"]

    torch.manual_seed(int(sft_cfg["seed"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(sft_cfg["seed"]))

    records = _read_jsonl(train_sft_jsonl)
    if p1_replay_jsonl is not None and p1_replay_jsonl.is_file():
        records.extend(_read_jsonl(p1_replay_jsonl))

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_cfg["base_repo_id"]), revision=str(model_cfg["base_revision"])
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base = _load_base_causal_lm(model_cfg, torch)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg["dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
        modules_to_save=lora_cfg.get("modules_to_save"),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, peft_config)
    model.train()

    def _encode_turn(rec: dict[str, Any]) -> tuple[list[int], list[int]]:
        prompt_msgs, resp_txt = _extract_sft_pair(rec)
        prompt_txt = tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_txt = prompt_txt + resp_txt + (tokenizer.eos_token or "")
        p_ids = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(
            full_txt, add_special_tokens=False, truncation=True, max_length=int(sft_cfg["max_seq_len"])
        )["input_ids"]
        labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[min(len(p_ids), len(f_ids)) :]
        return f_ids, labels

    encoded = [_encode_turn(r) for r in records]
    epochs = int(sft_cfg["epochs"])
    micro_bs = int(sft_cfg["micro_batch_size"])
    grad_accum = int(sft_cfg["grad_accum_steps"])
    total_opt_steps = max(1, (len(encoded) * epochs) // (micro_bs * grad_accum))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(sft_cfg["learning_rate"]),
        weight_decay=float(sft_cfg["weight_decay"]),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_opt_steps * float(sft_cfg["warmup_ratio"]))),
        num_training_steps=total_opt_steps,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(sft_cfg["seed"]))
    telemetry_path = out_dir / "sft_telemetry.jsonl"
    opt_step = 0
    t0 = time.time()

    with telemetry_path.open("w", encoding="utf-8") as flog:
        for epoch in range(1, epochs + 1):
            rng.shuffle(encoded)
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for idx in range(0, len(encoded), micro_bs):
                batch = encoded[idx : idx + micro_bs]
                max_len = max(len(x[0]) for x in batch)
                input_ids = torch.full(
                    (len(batch), max_len), tokenizer.pad_token_id, dtype=torch.long, device=model.device
                )
                attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=model.device)
                labels = torch.full((len(batch), max_len), -100, dtype=torch.long, device=model.device)
                for b_i, (ids, lbl) in enumerate(batch):
                    n = len(ids)
                    input_ids[b_i, :n] = torch.tensor(ids, dtype=torch.long, device=model.device)
                    attn_mask[b_i, :n] = 1
                    labels[b_i, :n] = torch.tensor(lbl, dtype=torch.long, device=model.device)
                outputs = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                loss = outputs.loss / grad_accum
                loss.backward()
                accum_loss += float(outputs.loss.detach().cpu())

                if ((idx // micro_bs) + 1) % grad_accum == 0 or (idx + micro_bs) >= len(encoded):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    opt_step += 1
                    flog.write(
                        json.dumps({"epoch": epoch, "opt_step": opt_step, "loss": round(accum_loss / grad_accum, 6)})
                        + "\n"
                    )
                    flog.flush()
                    accum_loss = 0.0

            ckpt_dir = out_dir / f"checkpoint_epoch_{epoch}"
            model.save_pretrained(ckpt_dir)

    final_dir = out_dir / "adapter_final"
    model.save_pretrained(final_dir)
    weights_sha = _sha256_file(final_dir / "adapter_model.safetensors")
    receipt = {
        "arm": "V3R-SFT",
        "merge_adapter": False,
        "train_records": len(records),
        "epochs": epochs,
        "optimizer_steps": opt_step,
        "adapter_weights_sha256": weights_sha,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "sft_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def run_gpu_rl(
    cfg: dict[str, Any],
    *,
    sft_adapter_dir: Path,
    rl_pool_jsonl: Path,
    sft_replay_jsonl: Path,
    out_dir: Path,
    p1_replay_jsonl: Path | None = None,
    resume_adapter_dir: Path | None = None,
    start_step: int = 1,
    max_updates: int | None = None,
) -> dict[str, Any]:
    """Train Arm 2 (V3R-RL) with dual unmerged PEFT adapters, DAPO+Dr.GRPO+k3 KL, and GuardrailMonitor."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    _assert_unmerged_peft_contract(cfg)
    _verify_both_manifests(cfg)
    sandbox = _build_sandbox(cfg)
    model_cfg = cfg["model"]
    rl_cfg = cfg["rl"]

    torch.manual_seed(int(rl_cfg["seed"]) + max(0, start_step - 1))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(rl_cfg["seed"]) + max(0, start_step - 1))

    rl_prompts = _read_jsonl(rl_pool_jsonl)
    sft_rows = _read_jsonl(sft_replay_jsonl)
    if p1_replay_jsonl is not None and p1_replay_jsonl.is_file():
        sft_rows.extend(_read_jsonl(p1_replay_jsonl))
    rng = random.Random(int(rl_cfg["seed"]) + max(0, start_step - 1))

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_cfg["base_repo_id"]), revision=str(model_cfg["base_revision"])
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    stop_ids = _stop_token_ids(tokenizer)

    base = _load_base_causal_lm(model_cfg, torch)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    init_policy_dir = resume_adapter_dir if resume_adapter_dir is not None else sft_adapter_dir
    model = PeftModel.from_pretrained(base, str(init_policy_dir), adapter_name="policy", is_trainable=True)
    model.load_adapter(str(sft_adapter_dir), adapter_name="ref", is_trainable=False)
    model.set_adapter("policy")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(rl_cfg["learning_rate"]),
        weight_decay=0.0,
    )

    def _logp_and_entropy(
        adapter_name: str,
        full_ids: Any,
        attn_mask: Any,
        prompt_len: int,
        grad: bool,
    ) -> tuple[Any, Any]:
        model.set_adapter(adapter_name)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            logits = model(input_ids=full_ids, attention_mask=attn_mask, use_cache=False).logits[
                :, prompt_len - 1 : -1, :
            ]
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            target = full_ids[:, prompt_len:]
            tok_logp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            probs = torch.exp(log_probs)
            tok_ent = -(probs * log_probs).sum(dim=-1)
        return tok_logp, tok_ent

    # Calibrate initial policy entropy H_0 on 8 training prompts before update 1
    h0_samples: list[float] = []
    model.eval()
    model.set_adapter("ref")
    for pr in rl_prompts[:8]:
        ptxt = tokenizer.apply_chat_template(
            pr["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inp = tokenizer(ptxt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **inp,
                do_sample=True,
                temperature=float(rl_cfg["temperature"]),
                top_p=float(rl_cfg["top_p"]),
                max_new_tokens=min(256, int(rl_cfg["max_new_tokens"])),
                use_cache=True,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
            gmask = (gen != tokenizer.pad_token_id).long()
            _, ent = _logp_and_entropy("ref", gen, gmask, int(inp["input_ids"].shape[1]), grad=False)
            h0_samples.append(float(ent.mean().cpu()))
    h0 = sum(h0_samples) / max(1, len(h0_samples))
    model.set_adapter("policy")

    g_cfg = rl_cfg["guardrails"]
    monitor = GuardrailMonitor(
        GuardrailConfig(
            rolling_window=int(g_cfg["rolling_window"]),
            warmup_updates=int(g_cfg["warmup_updates"]),
            max_consecutive_non_finite=int(g_cfg["max_consecutive_non_finite"]),
            min_rolling_entropy=h0 * float(rl_cfg["entropy_abort_ratio_of_h0"]),
            entropy_abort_consecutive=int(g_cfg["entropy_abort_consecutive"]),
            max_rolling_kl=float(g_cfg["max_rolling_kl"]),
            kl_abort_consecutive=int(g_cfg["kl_abort_consecutive"]),
            max_effective_zero_var_frac=float(g_cfg["max_effective_zero_var_frac"]),
            starvation_abort_consecutive=int(g_cfg["starvation_abort_consecutive"]),
            min_format_valid_rate=float(g_cfg["min_format_valid_rate"]),
            max_truncation_rate=float(g_cfg["max_truncation_rate"]),
            format_abort_consecutive=int(g_cfg["format_abort_consecutive"]),
        )
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = out_dir / "rl_telemetry.jsonl"
    aborted_reason: str | None = None
    rolling_ent = h0
    group_size = int(rl_cfg["group_size"])
    prompts_per_update = int(rl_cfg["prompts_per_update"])
    max_new_tokens = int(rl_cfg["max_new_tokens"])
    t0 = time.time()

    def _rollout_batch(prompts_batch: list[dict[str, Any]]) -> list[tuple[Any, Any, int, RolloutGroup]]:
        model.eval()
        model.set_adapter("policy")
        texts = [
            tokenizer.apply_chat_template(
                pr["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for pr in prompts_batch
        ]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        plen = int(enc["input_ids"].shape[1])
        with torch.no_grad():
            seqs = model.generate(
                **enc,
                num_return_sequences=group_size,
                do_sample=True,
                temperature=float(rl_cfg["temperature"]),
                top_p=float(rl_cfg["top_p"]),
                max_new_tokens=max_new_tokens,
                use_cache=True,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        attn_full = (seqs != tokenizer.pad_token_id).long()
        comp_all = seqs[:, plen:]
        decoded = tokenizer.batch_decode(comp_all, skip_special_tokens=True)
        out_items: list[tuple[Any, Any, int, RolloutGroup]] = []
        for idx, pr in enumerate(prompts_batch):
            s0 = idx * group_size
            s1 = s0 + group_size
            comps = decoded[s0:s1]
            sub_comp = comp_all[s0:s1]
            tok_lens = [int((row != tokenizer.pad_token_id).sum().item()) for row in sub_comp]
            truncs = [ln >= max_new_tokens for ln in tok_lens]
            grp, _ = score_v3r_rl_group(
                pr, comps, truncated_flags=truncs, completion_tokens=tok_lens, sandbox=sandbox
            )
            out_items.append((seqs[s0:s1], attn_full[s0:s1], plen, grp))
        return out_items

    target_end_step = min(int(rl_cfg["total_updates"]), int(max_updates)) if max_updates is not None else int(rl_cfg["total_updates"])
    with telemetry_path.open("a", encoding="utf-8") as flog:
        for step in range(max(1, start_step), target_end_step + 1):
            raw_groups: list[RolloutGroup] = []
            valid_tensors: list[tuple[Any, Any, int, RolloutGroup]] = []

            batch_prompts = [rng.choice(rl_prompts) for _ in range(prompts_per_update)]
            for seqs_g, mask_g, plen, grp in _rollout_batch(batch_prompts):
                raw_groups.append(grp)
                if filter_zero_variance_groups(
                    [grp], filter_binary_zero_var=False, min_reward_std=float(rl_cfg["min_reward_std"])
                ).valid_groups:
                    valid_tensors.append((seqs_g, mask_g, plen, grp))

            # DAPO dynamic resampling (up to 2 refill rounds if zero-variance groups dropped)
            for _ in range(2):
                deficit = prompts_per_update - len(valid_tensors)
                if deficit <= 0:
                    break
                refill = [rng.choice(rl_prompts) for _ in range(deficit)]
                for seqs_g, mask_g, plen, grp in _rollout_batch(refill):
                    raw_groups.append(grp)
                    if (
                        len(valid_tensors) < prompts_per_update
                        and filter_zero_variance_groups(
                            [grp], filter_binary_zero_var=False, min_reward_std=float(rl_cfg["min_reward_std"])
                        ).valid_groups
                    ):
                        valid_tensors.append((seqs_g, mask_g, plen, grp))

            raw_zero_var_frac = (
                sum(1 for g in raw_groups if g.reward_std < float(rl_cfg["min_reward_std"]))
                / max(1, len(raw_groups))
            )
            eff_zero_var_frac = max(0.0, 1.0 - (len(valid_tensors) / max(1, prompts_per_update)))
            ent_coef = adaptive_entropy_coef(
                rolling_ent,
                base=float(rl_cfg["entropy_base_coef"]),
                max_coef=float(rl_cfg["entropy_max_coef"]),
                target_floor=h0 * float(rl_cfg["entropy_floor_ratio_of_h0"]),
            )

            model.train()
            optimizer.zero_grad(set_to_none=True)
            step_losses: list[float] = []
            step_kls: list[float] = []
            step_ents: list[float] = []

            for seqs_g, mask_g, plen, grp in valid_tensors:
                adv_all = torch.tensor(
                    compute_group_advantages(grp.rewards, mode=str(rl_cfg["advantage_mode"])),
                    dtype=torch.float32,
                    device=model.device,
                )
                # Chunk 4 completions at a time to bound logits VRAM cleanly
                chunk_sz = 4
                n_chunks = max(1, math.ceil(group_size / chunk_sz))
                for c0 in range(0, group_size, chunk_sz):
                    c1 = min(group_size, c0 + chunk_sz)
                    sub_s = seqs_g[c0:c1]
                    sub_m = mask_g[c0:c1]
                    sub_adv = adv_all[c0:c1]
                    comp_mask = (sub_s[:, plen:] != tokenizer.pad_token_id).float()
                    with torch.no_grad():
                        logp_old, _ = _logp_and_entropy("policy", sub_s, sub_m, plen, grad=False)
                        logp_ref, _ = _logp_and_entropy("ref", sub_s, sub_m, plen, grad=False)
                    logp_new, tok_ent = _logp_and_entropy("policy", sub_s, sub_m, plen, grad=True)
                    loss, metrics = compute_rl_step_loss_torch(
                        logp_new=logp_new,
                        logp_old=logp_old,
                        logp_ref=logp_ref,
                        token_entropy=tok_ent,
                        advantages=sub_adv,
                        completion_mask=comp_mask,
                        beta_kl=float(rl_cfg["beta_kl"]),
                        entropy_coef=ent_coef,
                        eps_low=float(rl_cfg["eps_low"]),
                        eps_high=float(rl_cfg["eps_high"]),
                    )
                    (loss / max(1, len(valid_tensors) * n_chunks)).backward()
                    step_losses.append(metrics["total_rl_loss"])
                    step_kls.append(metrics["kl_to_parent"])
                    step_ents.append(metrics["policy_entropy"])

            # Interleaved SFT/P1 replay anchor
            if sft_rows and rng.random() < float(rl_cfg["sft_replay_fraction"]):
                model.set_adapter("policy")
                rec = rng.choice(sft_rows)
                p_msgs, r_txt = _extract_sft_pair(rec)
                ptxt = tokenizer.apply_chat_template(
                    p_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                ftxt = ptxt + r_txt + (tokenizer.eos_token or "")
                p_ids = tokenizer(ptxt, add_special_tokens=False)["input_ids"]
                f_ids = tokenizer(ftxt, add_special_tokens=False, truncation=True, max_length=2048)["input_ids"]
                lbl = [-100] * min(len(p_ids), len(f_ids)) + f_ids[min(len(p_ids), len(f_ids)) :]
                sft_loss = model(
                    input_ids=torch.tensor([f_ids], device=model.device),
                    labels=torch.tensor([lbl], device=model.device),
                    use_cache=False,
                ).loss
                (float(rl_cfg["sft_replay_loss_weight"]) * sft_loss).backward()

            grad_norm_val = 0.0
            if step_losses:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], float(rl_cfg["grad_clip"])
                )
                grad_norm_val = float(grad_norm.detach().cpu())
                if math.isfinite(grad_norm_val):
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            mean_kl = sum(step_kls) / max(1, len(step_kls)) if step_kls else 0.0
            mean_ent = sum(step_ents) / max(1, len(step_ents)) if step_ents else rolling_ent
            rolling_ent = 0.8 * rolling_ent + 0.2 * mean_ent
            fmt_rate = sum(sum(g.format_valid) for g in raw_groups) / max(
                1, sum(len(g.format_valid) for g in raw_groups)
            )
            trunc_rate = sum(sum(g.truncated) for g in raw_groups) / max(
                1, sum(len(g.truncated) for g in raw_groups)
            )
            pass_rate = sum(sum(g.passed) for g in raw_groups) / max(
                1, sum(len(g.passed) for g in raw_groups)
            )
            mean_rew = sum(g.reward_mean for g in raw_groups) / max(1, len(raw_groups))

            verdict = monitor.update(
                StepTelemetry(
                    step=step,
                    total_loss=sum(step_losses) / max(1, len(step_losses)) if step_losses else 0.0,
                    grad_norm=grad_norm_val,
                    policy_entropy=mean_ent,
                    kl_to_parent=mean_kl,
                    raw_zero_var_frac=raw_zero_var_frac,
                    effective_zero_var_frac=eff_zero_var_frac,
                    format_valid_rate=fmt_rate,
                    truncation_rate=trunc_rate,
                    train_pass_rate=pass_rate,
                )
            )
            flog.write(
                json.dumps(
                    {
                        "step": step,
                        "valid_groups": len(valid_tensors),
                        "mean_reward": round(mean_rew, 6),
                        "kl_to_sft": round(mean_kl, 6),
                        "policy_entropy": round(mean_ent, 6),
                        "format_valid_rate": round(fmt_rate, 6),
                        "truncation_rate": round(trunc_rate, 6),
                        "abort": verdict.should_abort,
                    }
                )
                + "\n"
            )
            flog.flush()

            if step in {int(s) for s in rl_cfg["checkpoint_steps"]} or step == int(rl_cfg["pilot_gate_step"]):
                model.set_adapter("policy")
                model.save_pretrained(out_dir / f"checkpoint_step_{step}", selected_adapters=["policy"])

            if verdict.should_abort:
                aborted_reason = verdict.reason_code or verdict.message
                break

    final_dir = out_dir / "adapter_final"
    model.set_adapter("policy")
    model.save_pretrained(final_dir, selected_adapters=["policy"])
    weights_sha = _sha256_file(final_dir / "policy" / "adapter_model.safetensors")
    receipt = {
        "arm": "V3R-RL",
        "merge_adapter": False,
        "h0_calibrated_entropy": round(h0, 6),
        "aborted": aborted_reason is not None,
        "abort_reason": aborted_reason,
        "adapter_weights_sha256": weights_sha,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "rl_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def run_gpu_eval_p1(
    cfg: dict[str, Any],
    *,
    arm_name: str,
    adapter_dir: Path | None,
    p1_holdout_jsonl: Path,
    out_dir: Path,
    batch_size: int = 16,
    max_new_tokens: int = 512,
) -> dict[str, Any]:
    """Evaluate Axis 4 (P1 500-item frozen GSM8K/MATH holdout) under unmerged PEFT BF16."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    from axiom_world.core.enums import VerificationStatus
    from axiom_world.verifiers.general import ExactAnswerVerifier

    _assert_unmerged_peft_contract(cfg)
    model_cfg = cfg["model"]
    records = _read_jsonl(p1_holdout_jsonl)

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_cfg["base_repo_id"]), revision=str(model_cfg["base_revision"])
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    stop_ids = _stop_token_ids(tokenizer)

    base = _load_base_causal_lm(model_cfg, torch)
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    else:
        model = base
    model.eval()

    verifier = ExactAnswerVerifier()
    scores: list[float] = []
    item_rows: list[dict[str, Any]] = []
    t0 = time.time()

    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": r["messages"][0]["content"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for r in chunk
        ]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        plen = int(enc["input_ids"].shape[1])
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        decoded = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)
        for pred, rec in zip(decoded, chunk, strict=True):
            gold = (rec.get("metadata") or {}).get("gold_answer")
            verdict = verifier.verify(pred, {"answer": gold})
            passed = verdict.status is VerificationStatus.PASSED
            scores.append(1.0 if passed else 0.0)
            item_rows.append(
                {
                    "id": str(rec.get("id", "")),
                    "gold_answer": gold,
                    "passed": passed,
                    "prediction": pred,
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{arm_name}_p1_traces.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in item_rows) + "\n", encoding="utf-8"
    )
    summary = {
        "arm": arm_name,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "merge_adapter": False,
        "n_items": len(scores),
        "exact_match_acc": round(sum(scores) / max(1, len(scores)), 6),
        "per_item_scores": scores,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / f"{arm_name}_p1_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def run_gpu_eval_arm(
    cfg: dict[str, Any],
    *,
    arm_name: str,
    adapter_dir: Path | None,
    out_dir: Path,
    eval_suites: tuple[str, ...] = ("eval_v3r_id", "diag_in_family", "diag_cost_asymmetric", "diag_mechanism_shift"),
) -> dict[str, Any]:
    """Run mandatory unmerged PEFT BF16 serving parity gate then locked multi-axis evaluation."""
    _assert_unmerged_peft_contract(cfg)
    _, unseen_suites, _ = _verify_both_manifests(cfg)
    sandbox = _build_sandbox(cfg)
    v3r_manifest_path = Path(cfg["data"]["v3r_freeze_manifest_path"])
    val_eps = _load_v3r_split(v3r_manifest_path, "val_v3r_dev")
    eval_id_eps = _load_v3r_split(v3r_manifest_path, "eval_v3r_id")

    model_cfg = cfg["model"]
    gen = HuggingFaceChatGenerator(
        repo_id=str(model_cfg["base_repo_id"]),
        revision=str(model_cfg["base_revision"]),
        adapter_repo_id=str(adapter_dir) if adapter_dir is not None else None,
        dtype=str(model_cfg["dtype"]),
        attn_implementation=str(model_cfg["attn_implementation"]),
        enable_thinking=bool(model_cfg["enable_thinking"]),
        stop_on_first_json=True,
    )
    actor = ExecutableHypothesisLLMActor(
        gen,
        sandbox=sandbox,
        max_new_tokens=1024,
        base_seed=int(cfg["statistics"]["seed"]),
    )

    suite_map: dict[str, list[DiagnosticEpisode]] = {
        "val_v3r_dev": val_eps,
        "eval_v3r_id": eval_id_eps,
        "diag_in_family": unseen_suites["diag_in_family"],
        "diag_cost_asymmetric": unseen_suites["diag_cost_asymmetric"],
        "diag_mechanism_shift": unseen_suites["diag_mechanism_shift"],
    }
    touches_frozen = any(s != "val_v3r_dev" for s in eval_suites)

    # Mandatory pre-eval serving parity gate on val_v3r_dev (n=20) before ANY frozen suite
    if touches_frozen:
        n_parity = int(cfg["serving_parity_gate"]["n_episodes"])
        parity_res = _run_arm_resumable(
            actor,
            val_eps[:n_parity],
            out_dir / "parity_traces" / f"{arm_name}_val_dev.jsonl",
            sandbox,
            arm_name=arm_name,
        )
        parity_gate = evaluate_serving_parity_gate(parity_res, merge_adapter=False)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{arm_name}_serving_parity_gate.json").write_text(
            json.dumps(parity_gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if not parity_gate["passed"]:
            raise RuntimeError(f"Serving parity gate FAILED for {arm_name}: {parity_gate}")
    else:
        parity_gate = {"passed": True, "note": "dev_selection_only_no_frozen_eval_touched"}

    all_eps = [ep for s in eval_suites for ep in suite_map[s]]
    results = _run_arm_resumable(
        actor, all_eps, out_dir / "traces" / f"{arm_name}.jsonl", sandbox, arm_name=arm_name
    )
    summary = summarize_v3r_arm(results, {e.episode_id: e for e in all_eps})
    out_payload = {
        "arm": arm_name,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "merge_adapter": False,
        "serving_parity_gate": parity_gate,
        "all_replays_exact_match": all(r.replay_exact_match for r in results),
        "suites": summary,
    }
    (out_dir / f"{arm_name}_eval_summary.json").write_text(
        json.dumps(out_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return out_payload


def run_aggregate_report(
    cfg: dict[str, Any],
    *,
    traces_dir: Path,
    out_dir: Path,
    p1_scores_json: Path | None = None,
) -> dict[str, Any]:
    """Re-verify 100% CPU replay across all arm trace JSONLs and compute V3R-Q1..Q5."""
    v3r_manifest, unseen_suites, unseen_manifest = _verify_both_manifests(cfg)
    sandbox = _build_sandbox(cfg)
    eval_id_eps = _load_v3r_split(Path(cfg["data"]["v3r_freeze_manifest_path"]), "eval_v3r_id")
    episodes_by_id = {
        ep.episode_id: ep
        for ep in (
            eval_id_eps
            + unseen_suites["diag_in_family"]
            + unseen_suites["diag_cost_asymmetric"]
            + unseen_suites["diag_mechanism_shift"]
        )
    }

    results_by_arm: dict[str, list[EpisodeResult]] = {}
    replay_audit: dict[str, dict[str, Any]] = {}
    for arm_file in sorted(traces_dir.glob("*.jsonl")):
        arm_name = arm_file.stem
        rows = [
            _episode_result_from_dict(json.loads(line))
            for line in arm_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        mismatches = 0
        for r in rows:
            ep = episodes_by_id[r.episode_id]
            ok, _ = replay_verify_v3r_episode(
                episode=ep,
                steps=r.steps,
                predictions=r.predictions,
                confidences=r.confidences,
                surviving_hypotheses=r.surviving_hypotheses,
                surviving_weights=r.surviving_weights,
                logged_held_out_acc=r.held_out_acc,
                logged_brier_score=r.brier_score,
                sandbox=sandbox,
            )
            if not ok:
                mismatches += 1
        results_by_arm[arm_name] = rows
        replay_audit[arm_name] = {"episodes": len(rows), "mismatches": mismatches}

    p1_map = json.loads(p1_scores_json.read_text(encoding="utf-8")) if p1_scores_json else None
    stat_cfg = cfg["statistics"]
    contrasts = evaluate_v3r_confirmatory_family(
        results_by_arm,
        p1_correct_by_arm=p1_map,
        bootstrap_resamples=int(stat_cfg["bootstrap_resamples"]),
        permutation_iterations=int(stat_cfg["permutation_iterations"]),
        holm_alpha=float(stat_cfg["holm_alpha"]),
        seed=int(stat_cfg["seed"]),
    )
    report = {
        "protocol_version": str(cfg["protocol_version"]),
        "v3r_manifest_fingerprint": v3r_manifest["manifest_fingerprint"],
        "v3_feasibility_manifest_fingerprint": unseen_manifest["manifest_fingerprint"],
        "independent_cpu_replay_audit": replay_audit,
        "all_replays_exact_match": all(v["mismatches"] == 0 for v in replay_audit.values()),
        "arm_summaries": {k: summarize_v3r_arm(v, episodes_by_id) for k, v in results_by_arm.items()},
        "primary_confirmatory_contrasts": contrasts,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v3r_unit1_aggregate_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Protocol V3-R Unit 1 pipeline runner.")
    parser.add_argument("--config", type=Path, default=Path("configs/protocols/v3_r/unit1.yaml"))
    parser.add_argument(
        "--mode",
        choices=("cpu-mock-e2e", "gpu-sft", "gpu-rl", "gpu-eval-arm", "gpu-eval-p1", "aggregate-report"),
        default="cpu-mock-e2e",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arm-name", type=str, default="V3R-RL")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--resume-adapter-dir", type=Path, default=None)
    parser.add_argument("--start-step", type=int, default=1)
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument(
        "--eval-suites",
        type=str,
        default="eval_v3r_id,diag_in_family,diag_cost_asymmetric,diag_mechanism_shift",
    )
    parser.add_argument("--train-sft-jsonl", type=Path, default=None)
    parser.add_argument("--rl-pool-jsonl", type=Path, default=None)
    parser.add_argument("--p1-replay-jsonl", type=Path, default=None)
    parser.add_argument("--p1-holdout-jsonl", type=Path, default=None)
    parser.add_argument("--traces-dir", type=Path, default=None)
    parser.add_argument("--p1-scores-json", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.mode == "cpu-mock-e2e":
        res = run_cpu_mock_e2e(cfg, args.out_dir)
    elif args.mode == "gpu-sft":
        if args.train_sft_jsonl is None:
            raise ValueError("--train-sft-jsonl is required for gpu-sft")
        res = run_gpu_sft(
            cfg,
            train_sft_jsonl=args.train_sft_jsonl,
            out_dir=args.out_dir,
            p1_replay_jsonl=args.p1_replay_jsonl,
        )
    elif args.mode == "gpu-rl":
        if args.adapter_dir is None or args.rl_pool_jsonl is None or args.train_sft_jsonl is None:
            raise ValueError("--adapter-dir, --rl-pool-jsonl, and --train-sft-jsonl are required for gpu-rl")
        res = run_gpu_rl(
            cfg,
            sft_adapter_dir=args.adapter_dir,
            rl_pool_jsonl=args.rl_pool_jsonl,
            sft_replay_jsonl=args.train_sft_jsonl,
            out_dir=args.out_dir,
            p1_replay_jsonl=args.p1_replay_jsonl,
            resume_adapter_dir=args.resume_adapter_dir,
            start_step=args.start_step,
            max_updates=args.max_updates,
        )
    elif args.mode == "gpu-eval-arm":
        suites_tuple = tuple(s.strip() for s in args.eval_suites.split(",") if s.strip())
        res = run_gpu_eval_arm(
            cfg,
            arm_name=args.arm_name,
            adapter_dir=args.adapter_dir,
            out_dir=args.out_dir,
            eval_suites=suites_tuple,
        )
    elif args.mode == "gpu-eval-p1":
        if args.p1_holdout_jsonl is None:
            raise ValueError("--p1-holdout-jsonl is required for gpu-eval-p1")
        res = run_gpu_eval_p1(
            cfg,
            arm_name=args.arm_name,
            adapter_dir=args.adapter_dir,
            p1_holdout_jsonl=args.p1_holdout_jsonl,
            out_dir=args.out_dir,
        )
    else:
        if args.traces_dir is None:
            raise ValueError("--traces-dir is required for aggregate-report")
        res = run_aggregate_report(
            cfg,
            traces_dir=args.traces_dir,
            out_dir=args.out_dir,
            p1_scores_json=args.p1_scores_json,
        )
    print(json.dumps(res, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
