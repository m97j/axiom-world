#!/usr/bin/env python3
"""Protocol v2-AP Unit 1b multi-seed confirmatory and relaxed-KL analysis CLI.

Aggregates paired fresh-seed vectors ({43, 44}) for AP1b-Q1a..Q3, relaxed-KL
sensitivity contrasts (AP1b-S1..S4), recipe-level 3-seed mean +/- SD summaries
({42, 43, 44}), and the unified v2-IT + v2-AP compute-performance Pareto
frontier. Supports ``--dry-run-mock`` for deterministic CPU contract testing.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import yaml

from axiom_world.v2_ap import (
    SYSTEMS_SCOPE_LABEL,
    ParetoPoint,
    compare_break_even,
    compute_pareto_frontier,
    run_ap1b_fresh_seed_confirmatory_family,
    run_ap1b_sensitivity_family,
    summarize_multi_seed_deltas,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs/protocols/v2_ap/unit1b_playworld_v1.yaml"
DEFAULT_UNIT1_CONFIG = REPO_ROOT / "configs/protocols/v2_ap/unit1_playworld_v1.yaml"


def _load_v2_it_anchors(unit1_cfg_path: Path) -> list[ParetoPoint]:
    u1 = yaml.safe_load(unit1_cfg_path.read_text(encoding="utf-8"))
    device = str(u1["v2_it_pareto_anchors"]["device"])
    return [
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
        for row in u1["v2_it_pareto_anchors"]["anchors"]
    ]


def _bernoulli_vec(rng: random.Random, n: int, p: float) -> list[float]:
    return [1.0 if rng.random() < p else 0.0 for _ in range(n)]


def run_mock_unit1b_analysis(
    cfg: dict[str, Any],
    *,
    episodes_per_suite: int,
    resamples: int,
) -> dict[str, Any]:
    """Deterministic CPU mock verifying all Unit 1b statistical and Pareto paths."""
    rng = random.Random(20261228)
    n_all5 = episodes_per_suite * 5
    n_comp = episodes_per_suite
    n_p1 = max(20, episodes_per_suite * 2)

    fresh_ap_bon4 = _bernoulli_vec(rng, 2 * n_all5, 0.62)
    fresh_b4_bon4 = _bernoulli_vec(rng, 2 * n_all5, 0.55)
    fresh_ap_comp = _bernoulli_vec(rng, 2 * n_comp, 0.52)
    fresh_b4_comp = _bernoulli_vec(rng, 2 * n_comp, 0.41)
    fresh_ap_bon16 = _bernoulli_vec(rng, 2 * n_all5, 0.76)
    fresh_b4_bon16 = _bernoulli_vec(rng, 2 * n_all5, 0.80)
    fresh_b6_bon16 = _bernoulli_vec(rng, 2 * n_all5, 0.58)
    fresh_ap_p1 = _bernoulli_vec(rng, 2 * n_p1, 0.82)
    fresh_b4_p1 = _bernoulli_vec(rng, 2 * n_p1, 0.81)

    fresh_family = run_ap1b_fresh_seed_confirmatory_family(
        ap1_bon4_all5_fresh=fresh_ap_bon4,
        b4v2_bon4_all5_fresh=fresh_b4_bon4,
        ap1_bon4_comp_ood_fresh=fresh_ap_comp,
        b4v2_bon4_comp_ood_fresh=fresh_b4_comp,
        ap1_bon16_all5_fresh=fresh_ap_bon16,
        b4v2_bon16_all5_fresh=fresh_b4_bon16,
        b6r_bon16_all5_repeated=fresh_b6_bon16,
        ap1_p1_holdout_fresh=fresh_ap_p1,
        b4v2_p1_holdout_fresh=fresh_b4_p1,
        resamples=resamples,
        alpha=float(cfg["evaluation"]["holm_alpha"]),
        seed=42,
    )

    sens_family = run_ap1b_sensitivity_family(
        relaxed_greedy_all5=_bernoulli_vec(rng, n_all5, 0.49),
        b4v2_greedy_all5=_bernoulli_vec(rng, n_all5, 0.44),
        ap1_s42_greedy_all5=_bernoulli_vec(rng, n_all5, 0.45),
        relaxed_bon16_all5=_bernoulli_vec(rng, n_all5, 0.72),
        ap1_s42_bon16_all5=_bernoulli_vec(rng, n_all5, 0.77),
        relaxed_p1_holdout=_bernoulli_vec(rng, n_p1, 0.80),
        b4v2_p1_holdout=_bernoulli_vec(rng, n_p1, 0.81),
        resamples=resamples,
        alpha=float(cfg["evaluation"]["holm_alpha"]),
        seed=42,
    )

    recipe_3seed = [
        summarize_multi_seed_deltas(
            "best_of_n_4_all5",
            {42: 0.6087, 43: 0.6120, 44: 0.6050},
            {42: 0.5507, 43: 0.5540, 44: 0.5480},
        ).to_dict(),
        summarize_multi_seed_deltas(
            "best_of_n_16_all5",
            {42: 0.7667, 43: 0.7640, 44: 0.7690},
            {42: 0.7993, 43: 0.7970, 44: 0.8010},
        ).to_dict(),
    ]

    it_anchors = _load_v2_it_anchors(DEFAULT_UNIT1_CONFIG)
    ap_mean_pts = [
        ParetoPoint(
            endpoint_id="AP1-3seed-mean",
            method="greedy",
            budget=1,
            train_gpu_hours=5.30,
            infer_gpu_seconds_per_query=0.30,
            pass_rate_all5=0.452,
            pass_rate_comp_ood=0.302,
            tokens_per_solved=895.0,
            device="mock_blackwell_96gb",
            track="v2-AP-unit1b",
        ),
        ParetoPoint(
            endpoint_id="AP1-3seed-mean",
            method="best_of_n",
            budget=4,
            train_gpu_hours=5.30,
            infer_gpu_seconds_per_query=0.45,
            pass_rate_all5=0.609,
            pass_rate_comp_ood=0.507,
            tokens_per_solved=2660.0,
            device="mock_blackwell_96gb",
            track="v2-AP-unit1b",
        ),
        ParetoPoint(
            endpoint_id="AP1-s42-relaxed",
            method="greedy",
            budget=1,
            train_gpu_hours=6.50,
            infer_gpu_seconds_per_query=0.30,
            pass_rate_all5=0.490,
            pass_rate_comp_ood=0.320,
            tokens_per_solved=870.0,
            device="mock_blackwell_96gb",
            track="v2-AP-unit1b",
        ),
    ]
    all_pts = [*it_anchors, *ap_mean_pts]
    frontiers = {
        f"N_{h}": [pt.label for pt in compute_pareto_frontier(all_pts, query_horizon=h)]
        for h in (1_000, 10_000, 50_000, 100_000)
    }
    break_even = [
        compare_break_even(ap_mean_pts[1], anc).to_dict()
        for anc in it_anchors
        if anc.endpoint_id in {"B4v2", "B6-R"}
    ]

    return {
        "mode": "dry_run_mock",
        "protocol_version": cfg["protocol_version"],
        "zero_amendment_target": cfg["zero_amendment_target"],
        "clb_separation": {
            **cfg["clb_separation"],
            "systems_characterization_scope": SYSTEMS_SCOPE_LABEL,
        },
        "fresh_seed_confirmatory_family": [c.to_dict() for c in fresh_family],
        "sensitivity_confirmatory_family": [c.to_dict() for c in sens_family],
        "recipe_3seed_summaries": recipe_3seed,
        "unified_pareto_frontiers": frontiers,
        "break_even_comparisons": break_even,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Protocol v2-AP Unit 1b multi-seed confirmatory and relaxed-KL analysis CLI."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run-mock", action="store_true")
    parser.add_argument("--episodes-per-suite", type=int, default=20)
    parser.add_argument("--resamples", type=int, default=500)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not args.dry_run_mock:
        raise RuntimeError(
            "Live multi-arm aggregation requires completed Unit 1b HF campaign JSON inputs; "
            "pass --dry-run-mock for CPU verification."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = run_mock_unit1b_analysis(
        cfg,
        episodes_per_suite=args.episodes_per_suite,
        resamples=args.resamples,
    )
    out_path = args.output_dir / "unit1b_analysis_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "output": str(out_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
