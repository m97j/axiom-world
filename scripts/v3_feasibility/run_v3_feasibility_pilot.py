"""CLI runner for Protocol v3 Feasibility Unit 1 (dev dry-run, CPU baselines, and GPU pilot).

Enforces:
- Fail-closed SHA-256 verification of ``data/v3/feasibility_unit1/freeze_manifest.json``.
- Pre-pilot format/truncation/sandbox gate on disjoint ``diag_dev_sanity`` (20 episodes)
  BEFORE touching any of the 240 frozen diagnostic episodes in ``full-pilot`` mode.
- Incremental JSONL checkpointing for resume safety across interrupted GPU sessions.
- 100% independent CPU replay verification of every logged episode trace.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import yaml

from axiom_world.v3_feasibility.actors import (
    DirectLLMActor,
    ExecutableHypothesisLLMActor,
    HuggingFaceChatGenerator,
    SMCHypothesisLLMActor,
)
from axiom_world.v3_feasibility.baselines import (
    ActiveSysIdEigActor,
    DiagnosticActor,
    FixedSequenceActor,
    PrivilegedOracleActor,
    RandomExperimentActor,
)
from axiom_world.v3_feasibility.mechanisms import DiagnosticEpisode
from axiom_world.v3_feasibility.metrics import EpisodeResult, StepTrace
from axiom_world.v3_feasibility.runner import (
    aggregate_pilot_report,
    evaluate_pre_pilot_gate,
    load_frozen_suites,
    run_episode,
)
from axiom_world.v3_feasibility.sandbox import SafeHypothesisSandbox

FROZEN_EVAL_SUITES: tuple[str, ...] = (
    "diag_in_family",
    "diag_cost_asymmetric",
    "diag_mechanism_shift",
)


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
            float(data["syntax_valid_rate"])
            if data.get("syntax_valid_rate") is not None
            else None
        ),
        total_security_violations=int(data["total_security_violations"]),
        parse_valid_all_calls=bool(data["parse_valid_all_calls"]),
        any_truncated=bool(data["any_truncated"]),
        total_prompt_tokens=int(data["total_prompt_tokens"]),
        total_completion_tokens=int(data["total_completion_tokens"]),
        replay_exact_match=bool(data["replay_exact_match"]),
        replay_mismatches=tuple(str(m) for m in data.get("replay_mismatches", ())),
    )


def _run_condition_resumable(
    actor: DiagnosticActor,
    episodes: list[DiagnosticEpisode],
    trace_path: Path,
    sandbox: SafeHypothesisSandbox,
    *,
    tag: str | None = None,
) -> list[EpisodeResult]:
    """Run one condition with per-episode append-only JSONL checkpointing."""
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[str, EpisodeResult] = {}
    if trace_path.exists():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = _episode_result_from_dict(json.loads(line))
                completed[rec.episode_id] = rec

    ordered_results: list[EpisodeResult] = []
    with trace_path.open("a", encoding="utf-8") as fout:
        for idx, ep in enumerate(episodes):
            if ep.episode_id in completed:
                ordered_results.append(completed[ep.episode_id])
                continue
            res = run_episode(ep, actor, sandbox, episode_index=idx)
            fout.write(json.dumps(res.to_dict(), sort_keys=True) + "\n")
            fout.flush()
            ordered_results.append(res)
            if (idx + 1) % 20 == 0 or (idx + 1) == len(episodes):
                label = tag or actor.condition_id
                print(
                    f"[{label}] {idx + 1}/{len(episodes)} "
                    f"(last_acc={res.held_out_acc:.3f}, replay_ok={res.replay_exact_match})",
                    flush=True,
                )
    return ordered_results


def _build_sandbox(cfg: dict[str, Any]) -> SafeHypothesisSandbox:
    sb_cfg = cfg["sandbox"]
    return SafeHypothesisSandbox(
        max_code_chars=int(sb_cfg["max_code_chars"]),
        max_ast_nodes=int(sb_cfg["max_ast_nodes"]),
        max_loop_bound=int(sb_cfg["max_loop_iterations"]),
    )


def _build_cpu_actors(seed: int = 42) -> list[DiagnosticActor]:
    return [
        RandomExperimentActor(base_seed=seed),
        FixedSequenceActor(),
        ActiveSysIdEigActor(),
        PrivilegedOracleActor(),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Protocol v3 Feasibility Unit 1.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/protocols/v3/feasibility_unit1.yaml"),
    )
    parser.add_argument(
        "--mode",
        choices=("cpu-dev-dry-run", "cpu-baselines-frozen", "full-pilot"),
        default="cpu-dev-dry-run",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--skip-transfer-probe",
        action="store_true",
        help="Skip optional AP1-s42-relaxed exploratory transfer probe in full-pilot mode.",
    )
    parser.add_argument(
        "--skip-smc",
        action="store_true",
        help="Skip optional llm_exec_hyp_smc condition if time-capped.",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest_path = Path(cfg["suites"]["freeze_manifest_path"])
    suites, manifest = load_frozen_suites(manifest_path)
    sandbox = _build_sandbox(cfg)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    if args.mode == "cpu-dev-dry-run":
        dev_eps = suites["diag_dev_sanity"]
        episodes_by_id = {ep.episode_id: ep for ep in dev_eps}
        results_by_cond: dict[str, list[EpisodeResult]] = {}
        for actor in _build_cpu_actors(seed=int(cfg["statistics"]["seed"])):
            results_by_cond[actor.condition_id] = _run_condition_resumable(
                actor,
                dev_eps,
                args.out_dir / "traces_dev" / f"{actor.condition_id}.jsonl",
                sandbox,
            )
        report = aggregate_pilot_report(
            results_by_cond,
            episodes_by_id,
            manifest_fingerprint=manifest["manifest_fingerprint"],
            bootstrap_resamples=1000,
            permutation_iterations=1000,
            holm_alpha=float(cfg["statistics"]["holm_alpha"]),
            seed=int(cfg["statistics"]["seed"]),
        )
        report["mode"] = args.mode
        report["elapsed_sec"] = round(time.time() - t_start, 3)
        (args.out_dir / "dev_dry_run_summary.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return

    frozen_episodes = [ep for s in FROZEN_EVAL_SUITES for ep in suites[s]]
    episodes_by_id = {ep.episode_id: ep for ep in frozen_episodes}
    results_by_cond = {}

    # 1. Run deterministic CPU baselines & references
    for actor in _build_cpu_actors(seed=int(cfg["statistics"]["seed"])):
        results_by_cond[actor.condition_id] = _run_condition_resumable(
            actor,
            frozen_episodes,
            args.out_dir / "traces" / f"{actor.condition_id}.jsonl",
            sandbox,
        )

    transfer_report: dict[str, Any] | None = None
    pre_pilot_gate_report: dict[str, Any] | None = None
    condition_elapsed_sec: dict[str, float] = {}
    device_name = "cpu"

    if args.mode == "full-pilot":
        prim = cfg["models"]["primary"]
        primary_gen = HuggingFaceChatGenerator(
            repo_id=str(prim["repo_id"]),
            revision=str(prim["revision"]),
            dtype=str(prim["dtype"]),
            attn_implementation=str(prim["attn_implementation"]),
            enable_thinking=bool(prim["enable_thinking"]),
        )
        llm_actors: list[DiagnosticActor] = [
            DirectLLMActor(
                primary_gen,
                max_new_tokens=int(prim["max_new_tokens"]),
                base_seed=int(cfg["statistics"]["seed"]),
            ),
            ExecutableHypothesisLLMActor(
                primary_gen,
                sandbox=sandbox,
                max_new_tokens=int(prim["max_new_tokens"]),
                base_seed=int(cfg["statistics"]["seed"]),
            ),
        ]
        if not args.skip_smc:
            llm_actors.append(
                SMCHypothesisLLMActor(
                    primary_gen,
                    sandbox=sandbox,
                    num_particles=int(prim["smc_particles"]),
                    temperature=float(prim["smc_temperature"]),
                    top_p=float(prim["smc_top_p"]),
                    ess_threshold_fraction=float(prim["smc_ess_threshold_fraction"]),
                    max_new_tokens=int(prim["max_new_tokens"]),
                    base_seed=int(cfg["statistics"]["seed"]),
                )
            )

        # 2. Mandatory pre-pilot format/truncation/security gate on disjoint diag_dev_sanity
        dev_eps = suites["diag_dev_sanity"]
        dev_results: dict[str, list[EpisodeResult]] = {}
        for actor in llm_actors:
            dev_results[actor.condition_id] = _run_condition_resumable(
                actor,
                dev_eps,
                args.out_dir / "traces_pre_pilot_dev" / f"{actor.condition_id}.jsonl",
                sandbox,
                tag=f"dev_gate:{actor.condition_id}",
            )
        gate_cfg = cfg["pre_pilot_gate"]
        pre_pilot_gate_report = evaluate_pre_pilot_gate(
            dev_results,
            min_parse_valid_rate=float(gate_cfg["min_parse_valid_rate"]),
            max_truncation_rate=float(gate_cfg["max_truncation_rate"]),
            max_sandbox_security_violations=int(gate_cfg["max_sandbox_security_violations"]),
        )
        (args.out_dir / "pre_pilot_gate.json").write_text(
            json.dumps(pre_pilot_gate_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if not pre_pilot_gate_report["passed"]:
            raise RuntimeError(
                "Pre-pilot gate FAILED on diag_dev_sanity; aborting before touching frozen suites: "
                + json.dumps(pre_pilot_gate_report)
            )

        # 3. Frozen 240-episode evaluation for primary LLM conditions
        import torch

        if torch.cuda.is_available():
            device_name = str(torch.cuda.get_device_name(0))
        for actor in llm_actors:
            t_c = time.time()
            results_by_cond[actor.condition_id] = _run_condition_resumable(
                actor,
                frozen_episodes,
                args.out_dir / "traces" / f"{actor.condition_id}.jsonl",
                sandbox,
            )
            condition_elapsed_sec[actor.condition_id] = round(time.time() - t_c, 3)

        # Free primary model VRAM before optional exploratory transfer probe
        del primary_gen

        # 4. Optional exploratory cross-task transfer probe (AP1-s42-relaxed, unmerged PEFT BF16)
        tp_cfg = cfg["models"].get("exploratory_transfer_probe", {})
        if tp_cfg.get("enabled", False) and not args.skip_transfer_probe:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            tp_gen = HuggingFaceChatGenerator(
                repo_id=str(tp_cfg["base_repo_id"]),
                revision=str(tp_cfg["base_revision"]),
                adapter_repo_id=str(tp_cfg["adapter_hf_repo"]),
                adapter_subfolder=str(tp_cfg["adapter_subfolder"]),
                dtype=str(tp_cfg["dtype"]),
                attn_implementation=str(tp_cfg["attn_implementation"]),
                enable_thinking=False,
                stop_on_first_json=True,
            )
            tp_eps = [ep for s in tp_cfg["suite_scope"] for ep in suites[s]]
            tp_ep_map = {ep.episode_id: ep for ep in tp_eps}
            tp_results: dict[str, list[EpisodeResult]] = {}
            for tp_actor in (
                DirectLLMActor(
                    tp_gen,
                    max_new_tokens=int(tp_cfg["max_new_tokens"]),
                    base_seed=int(cfg["statistics"]["seed"]),
                ),
                ExecutableHypothesisLLMActor(
                    tp_gen,
                    sandbox=sandbox,
                    max_new_tokens=int(tp_cfg["max_new_tokens"]),
                    base_seed=int(cfg["statistics"]["seed"]),
                ),
            ):
                tp_results[tp_actor.condition_id] = _run_condition_resumable(
                    tp_actor,
                    tp_eps,
                    args.out_dir / "traces_transfer_probe" / f"{tp_actor.condition_id}.jsonl",
                    sandbox,
                    tag=f"transfer:{tp_actor.condition_id}",
                )
            transfer_report = aggregate_pilot_report(
                tp_results,
                tp_ep_map,
                manifest_fingerprint=manifest["manifest_fingerprint"],
                bootstrap_resamples=int(cfg["statistics"]["bootstrap_resamples"]),
                permutation_iterations=int(cfg["statistics"]["permutation_iterations"]),
                holm_alpha=float(cfg["statistics"]["holm_alpha"]),
                seed=int(cfg["statistics"]["seed"]),
            )
            transfer_report["exploratory_only"] = True
            transfer_report["endpoint_id"] = str(tp_cfg["endpoint_id"])
            transfer_report["merge_adapter"] = False
            (args.out_dir / "transfer_probe_summary.json").write_text(
                json.dumps(transfer_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

    summary = aggregate_pilot_report(
        results_by_cond,
        episodes_by_id,
        manifest_fingerprint=manifest["manifest_fingerprint"],
        bootstrap_resamples=int(cfg["statistics"]["bootstrap_resamples"]),
        permutation_iterations=int(cfg["statistics"]["permutation_iterations"]),
        holm_alpha=float(cfg["statistics"]["holm_alpha"]),
        seed=int(cfg["statistics"]["seed"]),
    )
    summary["mode"] = args.mode
    summary["device_name"] = device_name
    summary["condition_elapsed_sec"] = condition_elapsed_sec
    summary["pre_pilot_gate"] = pre_pilot_gate_report
    summary["transfer_probe_present"] = transfer_report is not None
    summary["elapsed_sec"] = round(time.time() - t_start, 3)

    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
