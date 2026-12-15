#!/usr/bin/env python
"""CLI entrypoint for Protocol v2-IT Unit 1 evaluation and dry-run verification.

Validates the frozen PlayWorld v1 evaluation manifest fingerprint fail-closed
before executing any evaluation loop. Supports ``--dry-run-mock`` on CPU using
synthetic PlayWorld scenarios and ``MockActionProposalModel`` to verify the
complete search, potential, verifier, and compute-ledger pipeline without GPU
allocation. Real model execution fails closed until a verified GPU serving
backend is configured.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import yaml

from axiom_world.inference_time.ledger import (
    EpisodeComputeRecord,
    InferenceComputeLedger,
    TrainingComputeRecord,
)
from axiom_world.inference_time.methods import (
    MockActionProposalModel,
    SearchOutcome,
    run_best_of_n,
    run_constrained_greedy,
    run_greedy,
    run_legality_pruned_beam,
    run_smc,
)
from axiom_world.worlds.playworld.scenario import ScenarioGenerator


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping in config {path}.")
    return loaded


def verify_freeze_manifest(manifest_path: Path, expected_fingerprint: str) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Freeze manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual = manifest.get("manifest_fingerprint")
    if actual != expected_fingerprint:
        raise RuntimeError(
            f"Freeze manifest fingerprint mismatch: expected {expected_fingerprint}, got {actual}."
        )
    return manifest


def _record_outcome(
    ledger: InferenceComputeLedger,
    *,
    episode_id: str,
    suite: str,
    endpoint_id: str,
    outcome: SearchOutcome,
) -> None:
    final_ess = outcome.ess_trace[-1] if outcome.ess_trace else None
    min_ess_frac = (
        min(outcome.ess_trace) / outcome.particle_budget
        if outcome.ess_trace and outcome.particle_budget > 0
        else None
    )
    ledger.record_episode(
        EpisodeComputeRecord(
            episode_id=episode_id,
            suite=suite,
            endpoint_id=endpoint_id,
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
            final_ess=final_ess,
            min_ess_fraction=min_ess_frac,
            resample_count=len(outcome.resample_steps),
        )
    )


def run_mock_dry_run(config: dict[str, Any], episodes: int, seed: int) -> dict[str, Any]:
    """Run an end-to-end CPU dry run across all Unit-1 methods on synthetic tasks."""
    generator = ScenarioGenerator(seed=seed)
    scenarios = generator.generate(
        "dryrun-fam0",
        ["movement", "collection", "deposit"],
        count=episodes,
        size=6,
    )
    backend = MockActionProposalModel(illegal_prob=0.25, optimal_prob=0.55)
    ledger = InferenceComputeLedger()
    ledger.register_training_compute(
        TrainingComputeRecord(
            endpoint_id="mock_endpoint",
            training_gpu_hours=2.5,
            gpu_type="synthetic_cpu_stub",
            notes="Dry-run verification stub only.",
        )
    )
    rng = random.Random(seed)

    for scenario in scenarios:
        outcomes = [
            run_greedy(scenario, backend),
            run_constrained_greedy(scenario, backend),
            run_best_of_n(scenario, backend, n=4, rng=rng),
            run_legality_pruned_beam(scenario, backend, beam_width=4),
            run_smc(scenario, backend, num_particles=4, rng=rng, ess_threshold=0.5),
            run_smc(
                scenario,
                backend,
                num_particles=4,
                rng=rng,
                ess_threshold=0.5,
                use_privileged_bfs=True,
                bfs_beta=0.5,
            ),
        ]
        for outcome in outcomes:
            _record_outcome(
                ledger,
                episode_id=scenario.scenario_id,
                suite="synthetic_dry_run",
                endpoint_id="mock_endpoint",
                outcome=outcome,
            )

    payload = ledger.to_json_dict()
    payload["mode"] = "dry_run_mock"
    payload["protocol_version"] = config["protocol_version"]
    payload["manifest_fingerprint_verified"] = config["data"]["expected_manifest_fingerprint"]
    payload["synthetic_episodes"] = episodes
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Protocol v2-IT Unit 1 runner.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/protocols/v2_it/unit1_playworld_v1.yaml"),
        help="Path to the v2-IT Unit 1 YAML configuration.",
    )
    parser.add_argument(
        "--freeze-manifest",
        type=Path,
        default=None,
        help="Override path to freeze_manifest.json.",
    )
    parser.add_argument(
        "--dry-run-mock",
        action="store_true",
        help="Run CPU synthetic verification using MockActionProposalModel.",
    )
    parser.add_argument(
        "--dry-run-episodes",
        type=int,
        default=8,
        help="Number of synthetic scenarios for --dry-run-mock.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON summary ledger.",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    manifest_path = (
        args.freeze_manifest
        if args.freeze_manifest is not None
        else Path(config["data"]["freeze_manifest_path"])
    )
    verify_freeze_manifest(manifest_path, config["data"]["expected_manifest_fingerprint"])

    if not args.dry_run_mock:
        raise RuntimeError(
            "GPU model serving backend is not attached in this CLI entrypoint. "
            "Pass --dry-run-mock for CPU pipeline verification, or run under an "
            "approved GPU serving harness after passing the serving equivalence gate."
        )

    result = run_mock_dry_run(config, episodes=args.dry_run_episodes, seed=int(config["seed"]))
    encoded = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
