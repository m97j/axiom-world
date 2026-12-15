#!/usr/bin/env python
"""Stage C-1 pre-grid serving equivalence gate for Protocol v2-IT Unit 1.

Verifies that ``modules_to_save`` endpoints (``B4v2``, ``B5``, ``B6-R``) load
with exact adapter SHA-256 hashes and produce matched greedy pass rates and
schema validity between unmerged PEFT BF16 and merged BF16 execution on a
training-family parity subset (zero frozen evaluation suites touched, zero
hyperparameter tuning performed).

Also runs a bounded training-family GPU smoke check across all inference-time
methods to verify runtime stability and throughput before the main grid.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any

from axiom_world.inference_time.hf_backend import (
    DEFAULT_BASE_OPENER_SEED,
    HFPlayWorldBackend,
    ModelLoadConfig,
    load_playworld_model,
)
from axiom_world.inference_time.methods import (
    run_constrained_greedy,
    run_legality_pruned_beam,
)
from axiom_world.inference_time.potentials import TerminalVerifierPotential
from axiom_world.worlds.playworld.spec import Scenario

BASE_REPO_ID = "Qwen/Qwen3-8B-Base"
BASE_REVISION = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"

PINNED_ADAPTERS: dict[str, dict[str, str]] = {
    "B4v2": {
        "repo_id": "m97j/aw-runs-b4",
        "revision": "ef9a32095d5c4ed10fe4ab9b5914b320a89dd024",
        "subdir": "artifacts/final_adapter",
        "sha256": "sha256:5ba729c8dedb25ea4b440ca6e85b49a08c3c62bd973a5223fb319974a59e4f4a",
    },
    "B5": {
        "repo_id": "m97j/aw-runs-b5",
        "revision": "b56aad152c07510c315be91a7801b18ddb674279",
        "subdir": "artifacts/final_adapter",
        "sha256": "sha256:78cce75dc6ed7921a6dd7199b9539e6b626095a1d745d3c4a2bdb4e56784413d",
    },
    "B6-R": {
        "repo_id": "m97j/aw-runs-b6",
        "revision": "4d0b8086728e738c6ad34213fb28471dd0be086a",
        "subdir": "artifacts/final_adapter",
        "sha256": "sha256:a1c4bcadeba0a615dff0a7d55b1f80118ab3f04ea26512f2a271861530c03296",
    },
    "A2v2": {
        "repo_id": "m97j/aw-runs-a2",
        "revision": "19539552bf5439b471f033abd0fcb4276c04eb81",
        "subdir": "artifacts/final_adapter",
        "sha256": "sha256:51d76fd60317a78b521f0c996d90b33b9065679bb7e147078e2a89d338331267",
    },
}


def load_train_parity_scenarios(
    prompts_jsonl: Path,
    *,
    count: int = 300,
    forbidden_family_ids: set[str] | None = None,
) -> list[Scenario]:
    """Load deterministic training-family scenarios strictly disjoint from eval."""
    forbidden = forbidden_family_ids or set()
    scenarios: list[Scenario] = []
    with prompts_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            fam = row.get("scenario_family_id", "")
            if fam in forbidden or fam.startswith("eval_"):
                raise RuntimeError(f"Leakage guard triggered on family {fam!r}.")
            scenarios.append(Scenario.model_validate(row["scenario"]))
            if len(scenarios) >= count:
                break
    if len(scenarios) < count:
        raise RuntimeError(f"Expected {count} training scenarios, found {len(scenarios)}.")
    return scenarios


def evaluate_greedy_mode(
    scenarios: list[Scenario],
    adapter_dir: Path,
    expected_sha256: str,
    *,
    merge_adapter: bool,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run batched greedy decoding under unmerged PEFT or merged BF16."""
    import torch

    cfg = ModelLoadConfig(
        base_repo_id=BASE_REPO_ID,
        base_revision=BASE_REVISION,
        adapter_dir=adapter_dir,
        expected_adapter_sha256=expected_sha256,
        merge_adapter=merge_adapter,
        opener_seed=DEFAULT_BASE_OPENER_SEED,
    )
    model, tokenizer, verified_sha = load_playworld_model(cfg)
    backend = HFPlayWorldBackend(model, tokenizer, opener_seed=DEFAULT_BASE_OPENER_SEED)
    verifier = TerminalVerifierPotential()

    outputs: list[str] = []
    passed_flags: list[bool] = []
    schema_valid_flags: list[bool] = []
    truncated_count = 0
    total_prefill = 0
    total_generated = 0
    t0 = time.perf_counter()

    for start in range(0, len(scenarios), batch_size):
        batch = scenarios[start : start + batch_size]
        gens = backend.generate_greedy_batch(batch)
        for sc, gen in zip(batch, gens, strict=True):
            outputs.append(gen.text)
            total_prefill += gen.prefill_tokens
            total_generated += gen.generated_tokens
            if gen.truncated:
                truncated_count += 1
            score = verifier.score_text(sc, gen.text)
            passed_flags.append(bool(score.metadata.get("passed", False)))
            schema_valid_flags.append(score.reason_code != "malformed_json")

    elapsed = time.perf_counter() - t0
    del backend
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n = len(scenarios)
    return {
        "merge_adapter": merge_adapter,
        "verified_adapter_sha256": verified_sha,
        "episodes": n,
        "passed": sum(passed_flags),
        "pass_rate": sum(passed_flags) / n,
        "schema_valid_rate": sum(schema_valid_flags) / n,
        "truncated": truncated_count,
        "total_prefill_tokens": total_prefill,
        "total_generated_tokens": total_generated,
        "elapsed_seconds": round(elapsed, 3),
        "tokens_per_second": round(total_generated / max(elapsed, 1e-6), 2),
        "outputs": outputs,
        "passed_flags": passed_flags,
    }


def _run_smoke_method(
    label: str,
    backend: HFPlayWorldBackend,
    scenarios: list[Scenario],
    rng: random.Random,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    passed = 0
    total_gen = 0
    total_pre = 0
    total_v = 0
    for sc in scenarios:
        if label == "greedy":
            out = backend.run_gpu_greedy(sc)
        elif label == "constrained_greedy":
            out = run_constrained_greedy(sc, backend)
        elif label == "best_of_n_4":
            out = backend.run_gpu_best_of_n(sc, n=4, seed=42)
        elif label == "legality_pruned_beam_4":
            out = run_legality_pruned_beam(sc, backend, beam_width=4)
        elif label == "smc_4":
            out = backend.run_gpu_smc(sc, num_particles=4, rng=rng)
        elif label == "smc_privileged_bfs_4":
            out = backend.run_gpu_smc(sc, num_particles=4, rng=rng, use_privileged_bfs=True)
        else:
            raise ValueError(f"Unknown smoke method: {label}")
        passed += int(out.passed)
        total_gen += out.generated_tokens
        total_pre += out.prefill_tokens
        total_v += out.verifier_calls
    elapsed = time.perf_counter() - t0
    return {
        "episodes": len(scenarios),
        "passed": passed,
        "pass_rate": round(passed / len(scenarios), 4),
        "total_prefill_tokens": total_pre,
        "total_generated_tokens": total_gen,
        "total_verifier_calls": total_v,
        "elapsed_seconds": round(elapsed, 3),
        "seconds_per_episode": round(elapsed / len(scenarios), 3),
    }


def run_method_smoke_on_b4v2(
    scenarios: list[Scenario],
    adapter_dir: Path,
    expected_sha256: str,
    *,
    merge_adapter: bool,
) -> dict[str, Any]:
    """Run a 12-episode training-family smoke check across all Unit-1 methods."""
    import torch

    cfg = ModelLoadConfig(
        base_repo_id=BASE_REPO_ID,
        base_revision=BASE_REVISION,
        adapter_dir=adapter_dir,
        expected_adapter_sha256=expected_sha256,
        merge_adapter=merge_adapter,
        opener_seed=DEFAULT_BASE_OPENER_SEED,
    )
    model, tokenizer, _ = load_playworld_model(cfg)
    backend = HFPlayWorldBackend(model, tokenizer, opener_seed=DEFAULT_BASE_OPENER_SEED)
    rng = random.Random(42)

    method_labels = [
        "greedy",
        "constrained_greedy",
        "best_of_n_4",
        "legality_pruned_beam_4",
        "smc_4",
        "smc_privileged_bfs_4",
    ]
    method_stats = {
        label: _run_smoke_method(label, backend, scenarios, rng) for label in method_labels
    }

    del backend
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return method_stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage C-1 serving equivalence gate.")
    parser.add_argument("--train-prompts", type=Path, required=True)
    parser.add_argument("--adapters-root", type=Path, required=True)
    parser.add_argument("--freeze-manifest", type=Path, required=True)
    parser.add_argument("--parity-episodes", type=int, default=300)
    parser.add_argument("--smoke-episodes", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-abs-delta", type=float, default=0.01)
    parser.add_argument("--endpoints", nargs="+", default=["B4v2", "B5", "B6-R"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    import torch

    manifest = json.loads(args.freeze_manifest.read_text(encoding="utf-8"))
    forbidden = set(manifest["eval_family_ids"])
    parity_scenarios = load_train_parity_scenarios(
        args.train_prompts, count=args.parity_episodes, forbidden_family_ids=forbidden
    )

    report: dict[str, Any] = {
        "stage": "v2_it_unit1_stage_c1_serving_equivalence_gate",
        "touches_frozen_eval_suites": False,
        "performs_hyperparameter_tuning": False,
        "manifest_fingerprint_checked": manifest["manifest_fingerprint"],
        "parity_episodes": args.parity_episodes,
        "max_abs_pass_rate_delta": args.max_abs_delta,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "endpoints": {},
    }

    all_passed = True
    for ep in args.endpoints:
        meta = PINNED_ADAPTERS[ep]
        adapter_dir = args.adapters_root / ep / meta["subdir"]
        peft_res = evaluate_greedy_mode(
            parity_scenarios, adapter_dir, meta["sha256"], merge_adapter=False, batch_size=args.batch_size
        )
        merged_res = evaluate_greedy_mode(
            parity_scenarios, adapter_dir, meta["sha256"], merge_adapter=True, batch_size=args.batch_size
        )
        exact_text_matches = sum(
            1 for a, b in zip(peft_res["outputs"], merged_res["outputs"], strict=True) if a == b
        )
        pass_matches = sum(
            1 for a, b in zip(peft_res["passed_flags"], merged_res["passed_flags"], strict=True) if a == b
        )
        abs_delta = abs(merged_res["pass_rate"] - peft_res["pass_rate"])
        gate_pass = abs_delta <= args.max_abs_delta
        all_passed = all_passed and gate_pass

        report["endpoints"][ep] = {
            "expected_sha256": meta["sha256"],
            "peft_bf16": {k: v for k, v in peft_res.items() if k not in {"outputs", "passed_flags"}},
            "merged_bf16": {k: v for k, v in merged_res.items() if k not in {"outputs", "passed_flags"}},
            "exact_text_agreement": exact_text_matches / args.parity_episodes,
            "pass_verdict_agreement": pass_matches / args.parity_episodes,
            "abs_pass_rate_delta": round(abs_delta, 6),
            "gate_passed": gate_pass,
        }

    report["all_equivalence_gates_passed"] = all_passed

    if args.smoke_episodes > 0 and "B4v2" in args.endpoints:
        b4_meta = PINNED_ADAPTERS["B4v2"]
        b4_dir = args.adapters_root / "B4v2" / b4_meta["subdir"]
        report["b4v2_method_smoke"] = run_method_smoke_on_b4v2(
            parity_scenarios[: args.smoke_episodes],
            b4_dir,
            b4_meta["sha256"],
            merge_adapter=all_passed,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
