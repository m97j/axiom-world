#!/usr/bin/env python
"""Confirmatory evaluation, general retention, and unified v2-IT Pareto analysis for v2-AP Unit 1.

Supports ``--dry-run-mock`` on CPU to validate the complete evaluation, independent
CPU replay, AP-Q1..AP-Q5 Holm-Bonferroni confirmatory suite, and unified v2-AP vs.
v2-IT Unit 1 Pareto frontier & break-even query count (N*) pipeline without GPU use.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import yaml

from axiom_world.inference_time.methods import (
    MockActionProposalModel,
    run_best_of_n,
    run_constrained_greedy,
    run_greedy,
    run_legality_pruned_beam,
)
from axiom_world.v2_ap.pareto import (
    ParetoPoint,
    compare_break_even,
    compute_pareto_frontier,
    run_ap_confirmatory_family,
)
from axiom_world.verifiers.general import ExactAnswerVerifier
from axiom_world.verifiers.hybrid import default_playworld_verifier
from axiom_world.worlds.playworld.scenario import ScenarioGenerator


def load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}.")
    return data


def verify_freeze_manifest(path: Path, expected: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Freeze manifest not found: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("manifest_fingerprint") != expected:
        raise RuntimeError(
            f"Freeze manifest fingerprint mismatch: expected {expected}, "
            f"got {manifest.get('manifest_fingerprint')}."
        )
    return manifest


def load_v2_it_anchors(config: dict[str, Any]) -> list[ParetoPoint]:
    block = config["v2_it_pareto_anchors"]
    device = str(block["device"])
    anchors: list[ParetoPoint] = []
    for row in block["anchors"]:
        anchors.append(
            ParetoPoint(
                endpoint_id=str(row["endpoint"]),
                method=str(row["method"]),
                budget=int(row["budget"]),
                train_gpu_hours=float(row["train_gpu_h"]),
                infer_gpu_seconds_per_query=float(row["infer_gpu_s"]),
                pass_rate_all5=float(row["pass_all5"]),
                pass_rate_comp_ood=float(row["pass_comp_ood"]),
                tokens_per_solved=float(row["tokens_per_solved"]),
                device=device,
                track="v2-IT-unit1",
            )
        )
    return anchors


def run_mock_eval_and_pareto(
    config: dict[str, Any],
    *,
    output_dir: Path,
    episodes_per_suite: int = 12,
    p1_episodes: int = 20,
    ap1_total_train_gpu_hours: float = 13.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run CPU dry-run of evaluation, independent CPU replay, AP-Q1..Q5, and Pareto."""
    freeze = verify_freeze_manifest(
        Path(config["data"]["freeze_manifest_path"]),
        str(config["data"]["expected_manifest_fingerprint"]),
    )
    gen = ScenarioGenerator(seed=seed)
    verifier = default_playworld_verifier()
    exact_verifier = ExactAnswerVerifier()
    rng = random.Random(seed)

    suite_defs = [
        ("eval_id", ["movement", "collection", "deposit"]),
        ("eval_template_ood", ["movement", "collection", "deposit"]),
        ("eval_comp_ood", ["movement", "collection", "capacity", "deposit"]),
        ("eval_rule_ood", ["movement", "energy_budget", "collection", "capacity", "deposit"]),
        ("eval_adversarial", ["movement", "capacity", "deposit"]),
    ]

    ap1_model = MockActionProposalModel(illegal_prob=0.12, optimal_prob=0.78)
    b4v2_model = MockActionProposalModel(illegal_prob=0.25, optimal_prob=0.55)
    b6r_model = MockActionProposalModel(illegal_prob=0.35, optimal_prob=0.45)

    ap1_greedy_all5: list[float] = []
    b4v2_greedy_all5: list[float] = []
    b6r_greedy_all5: list[float] = []
    ap1_greedy_comp: list[float] = []
    b4v2_greedy_comp: list[float] = []
    ap1_bon16_all5: list[float] = []
    b6r_bon16_all5: list[float] = []

    ap1_method_passes: dict[tuple[str, int], list[float]] = {
        ("greedy", 1): [],
        ("constrained_greedy", 1): [],
        ("best_of_n", 4): [],
        ("best_of_n", 16): [],
        ("legality_pruned_beam", 4): [],
        ("legality_pruned_beam", 16): [],
    }
    ap1_method_comp: dict[tuple[str, int], list[float]] = {k: [] for k in ap1_method_passes}
    replay_mismatches = 0

    for suite_name, primitives in suite_defs:
        scenarios = gen.generate(f"mock-{suite_name}", primitives, count=episodes_per_suite, size=6)
        for scenario in scenarios:
            scen_dict = scenario.model_dump(mode="json")
            out_ap_g = run_greedy(scenario, ap1_model)
            out_b4_g = run_greedy(scenario, b4v2_model)
            out_b6_g = run_greedy(scenario, b6r_model)
            out_ap_cg = run_constrained_greedy(scenario, ap1_model)
            out_ap_b4 = run_best_of_n(scenario, ap1_model, n=4, rng=rng)
            out_ap_b16 = run_best_of_n(scenario, ap1_model, n=16, rng=rng)
            out_b6_b16 = run_best_of_n(scenario, b6r_model, n=16, rng=rng)
            out_ap_bm4 = run_legality_pruned_beam(scenario, ap1_model, beam_width=4)
            out_ap_bm16 = run_legality_pruned_beam(scenario, ap1_model, beam_width=16)

            for out in (out_ap_g, out_ap_cg, out_ap_b4, out_ap_b16, out_ap_bm4, out_ap_bm16):
                replayed = verifier.verify(out.prediction_text, {"scenario": scen_dict})
                if (replayed.status.value == "passed") != out.passed:
                    replay_mismatches += 1

            ap1_greedy_all5.append(1.0 if out_ap_g.passed else 0.0)
            b4v2_greedy_all5.append(1.0 if out_b4_g.passed else 0.0)
            b6r_greedy_all5.append(1.0 if out_b6_g.passed else 0.0)
            ap1_bon16_all5.append(1.0 if out_ap_b16.passed else 0.0)
            b6r_bon16_all5.append(1.0 if out_b6_b16.passed else 0.0)
            if suite_name == "eval_comp_ood":
                ap1_greedy_comp.append(1.0 if out_ap_g.passed else 0.0)
                b4v2_greedy_comp.append(1.0 if out_b4_g.passed else 0.0)

            for key, out in [
                (("greedy", 1), out_ap_g),
                (("constrained_greedy", 1), out_ap_cg),
                (("best_of_n", 4), out_ap_b4),
                (("best_of_n", 16), out_ap_b16),
                (("legality_pruned_beam", 4), out_ap_bm4),
                (("legality_pruned_beam", 16), out_ap_bm16),
            ]:
                val = 1.0 if out.passed else 0.0
                ap1_method_passes[key].append(val)
                if suite_name == "eval_comp_ood":
                    ap1_method_comp[key].append(val)

    # Synthetic Phase-1 general retention verification via ExactAnswerVerifier
    ap1_p1: list[float] = []
    b4v2_p1: list[float] = []
    for i in range(p1_episodes):
        gold = str(3 * i + 7)
        pred_b4 = f"#### {gold}" if i % 5 != 0 else "#### -1"
        pred_ap = f"#### {gold}" if i % 5 != 0 else "#### -1"
        b4v2_p1.append(1.0 if exact_verifier.verify(pred_b4, {"answer": gold}).status.value == "passed" else 0.0)
        ap1_p1.append(1.0 if exact_verifier.verify(pred_ap, {"answer": gold}).status.value == "passed" else 0.0)

    confirmatory = run_ap_confirmatory_family(
        ap1_greedy_all5=ap1_greedy_all5,
        b6r_greedy_all5=b6r_greedy_all5,
        b4v2_greedy_all5=b4v2_greedy_all5,
        ap1_greedy_comp_ood=ap1_greedy_comp,
        b4v2_greedy_comp_ood=b4v2_greedy_comp,
        ap1_bon16_all5=ap1_bon16_all5,
        b6r_bon16_all5=b6r_bon16_all5,
        ap1_p1_holdout=ap1_p1,
        b4v2_p1_holdout=b4v2_p1,
        resamples=500,
        alpha=float(config["evaluation"]["holm_alpha"]),
        seed=seed,
    )

    synth_latencies = {
        ("greedy", 1): 0.28,
        ("constrained_greedy", 1): 0.21,
        ("best_of_n", 4): 0.47,
        ("best_of_n", 16): 1.59,
        ("legality_pruned_beam", 4): 1.01,
        ("legality_pruned_beam", 16): 3.97,
    }
    ap_points = [
        ParetoPoint(
            endpoint_id="AP1",
            method=m,
            budget=b,
            train_gpu_hours=ap1_total_train_gpu_hours,
            infer_gpu_seconds_per_query=synth_latencies[(m, b)],
            pass_rate_all5=round(sum(vals) / len(vals), 6),
            pass_rate_comp_ood=round(sum(ap1_method_comp[(m, b)]) / len(ap1_method_comp[(m, b)]), 6),
            device="synthetic_cpu_mock",
            track="v2-AP-unit1",
        )
        for (m, b), vals in ap1_method_passes.items()
    ]
    it_anchors = load_v2_it_anchors(config)
    all_points = [*it_anchors, *ap_points]

    frontiers = {
        f"N_{horizon}": [pt.label for pt in compute_pareto_frontier(all_points, query_horizon=horizon)]
        for horizon in (1_000, 10_000, 50_000, 100_000)
    }
    ap1_greedy_pt = next(p for p in ap_points if p.method == "greedy" and p.budget == 1)
    break_even = [
        compare_break_even(ap1_greedy_pt, anchor).to_dict()
        for anchor in it_anchors
        if anchor.endpoint_id == "B4v2" and anchor.method in {"best_of_n", "legality_pruned_beam"}
    ]

    report = {
        "mode": "dry_run_mock_cpu",
        "protocol_version": config["protocol_version"],
        "freeze_manifest_fingerprint": freeze["manifest_fingerprint"],
        "independent_cpu_replay_mismatches": replay_mismatches,
        "all_replays_exact_match": replay_mismatches == 0,
        "confirmatory_holm_family": [c.to_dict() for c in confirmatory],
        "ap1_operating_points": [p.to_dict() for p in ap_points],
        "unified_pareto_frontiers": frontiers,
        "break_even_vs_b4v2_search": break_even,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eval_and_pareto_summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def aggregate_verified_results(
    config: dict[str, Any],
    *,
    inputs_json: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Deterministically aggregate verified GPU evaluation & retention JSON into Pareto + Holm."""
    freeze = verify_freeze_manifest(
        Path(config["data"]["freeze_manifest_path"]),
        str(config["data"]["expected_manifest_fingerprint"]),
    )
    payload = json.loads(inputs_json.read_text(encoding="utf-8"))
    confirmatory = run_ap_confirmatory_family(
        ap1_greedy_all5=payload["ap1_greedy_all5"],
        b6r_greedy_all5=payload["b6r_greedy_all5"],
        b4v2_greedy_all5=payload["b4v2_greedy_all5"],
        ap1_greedy_comp_ood=payload["ap1_greedy_comp_ood"],
        b4v2_greedy_comp_ood=payload["b4v2_greedy_comp_ood"],
        ap1_bon16_all5=payload["ap1_bon16_all5"],
        b6r_bon16_all5=payload["b6r_bon16_all5"],
        ap1_p1_holdout=payload["ap1_p1_holdout"],
        b4v2_p1_holdout=payload["b4v2_p1_holdout"],
        resamples=int(config["evaluation"]["bootstrap_resamples"]),
        alpha=float(config["evaluation"]["holm_alpha"]),
        seed=int(config["seed"]),
    )
    ap_points = [ParetoPoint(**pt) for pt in payload["ap1_operating_points"]]
    it_anchors = load_v2_it_anchors(config)
    all_points = [*it_anchors, *ap_points]
    frontiers = {
        f"N_{horizon}": [pt.label for pt in compute_pareto_frontier(all_points, query_horizon=horizon)]
        for horizon in (1_000, 10_000, 50_000, 100_000)
    }
    ap1_greedy = next(p for p in ap_points if p.method == "greedy" and p.budget == 1)
    break_even = [
        compare_break_even(ap1_greedy, anchor).to_dict()
        for anchor in it_anchors
        if anchor.endpoint_id == "B4v2"
    ]
    report = {
        "mode": "verified_aggregation",
        "protocol_version": config["protocol_version"],
        "freeze_manifest_fingerprint": freeze["manifest_fingerprint"],
        "confirmatory_holm_family": [c.to_dict() for c in confirmatory],
        "ap1_operating_points": [p.to_dict() for p in ap_points],
        "unified_pareto_frontiers": frontiers,
        "break_even_vs_b4v2_search": break_even,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eval_and_pareto_summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/protocols/v2_ap/unit1_playworld_v1.yaml"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run-mock", action="store_true")
    parser.add_argument("--aggregate-from-json", type=Path, default=None)
    parser.add_argument("--episodes-per-suite", type=int, default=12)
    args = parser.parse_args(argv)

    config = load_yaml(args.config)
    if args.dry_run_mock:
        summary = run_mock_eval_and_pareto(
            config,
            output_dir=args.output_dir,
            episodes_per_suite=args.episodes_per_suite,
            seed=int(config["seed"]),
        )
        print(json.dumps(summary, indent=2))
        return 0
    if args.aggregate_from_json is not None:
        summary = aggregate_verified_results(
            config,
            inputs_json=args.aggregate_from_json,
            output_dir=args.output_dir,
        )
        print(json.dumps(summary, indent=2))
        return 0

    raise SystemExit("Pass either --dry-run-mock or --aggregate-from-json <path>.")


if __name__ == "__main__":
    raise SystemExit(main())
