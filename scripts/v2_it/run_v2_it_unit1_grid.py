#!/usr/bin/env python
"""Full pre-registered Protocol v2-IT Unit 1 GPU execution and resume engine.

Executes the complete pre-registered workflow anchored to commit
``eb8badd9ea4bfd70664ab62090cb696e9c0a6e07``:

1. Phase 1 — Serving equivalence gate (300 training-family episodes, PEFT BF16
   vs merged-BF16 on ``B4v2``, ``B5``, ``B6-R``; fail-closed fallback to PEFT
   BF16 if any endpoint exceeds ``|delta| <= 0.01``).
2. Phase 2 — Train-family decoding tuning (``<= 3`` configs:
   ``temperature in {0.6, 0.8, 1.0}`` on 60 disjoint training-family prompts
   using ``B4v2`` ``smc(N=16)``; zero frozen evaluation suites touched).
3. Phase 3 — Full frozen evaluation suite grid (5 suites x 300 episodes,
   fingerprint-gated against ``freeze_manifest.json`` ``sha256:3cdcbc30...``)
   across ``B4v2``, ``B6-R``, ``A2v2``, ``B5``, and ``C2_instruct``, with
   per-cell atomic persistence to private Hugging Face storage and exact
   resume across sessions.
4. Phase 4 — Paired bootstrap (10,000) + sign-flip permutation (10,000) +
   Holm-Bonferroni contrasts (Q1-Q5), joint compute ledger, independent CPU
   replay verification, and immutable completion receipt.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from axiom_world.data.bundle import build_data_bundle
from axiom_world.inference_time.hf_backend import (
    DEFAULT_BASE_OPENER_SEED,
    HFPlayWorldBackend,
    ModelLoadConfig,
    load_playworld_model,
)
from axiom_world.inference_time.ledger import (
    EpisodeComputeRecord,
    InferenceComputeLedger,
    TrainingComputeRecord,
)
from axiom_world.inference_time.methods import SearchOutcome
from axiom_world.inference_time.potentials import TerminalVerifierPotential
from axiom_world.inference_time.stats import (
    PairedContrastResult,
    apply_holm_bonferroni,
    evaluate_paired_contrast,
)
from axiom_world.worlds.playworld.spec import Scenario

REGISTRATION_COMMIT_SHA = "eb8badd9ea4bfd70664ab62090cb696e9c0a6e07"
BASE_REPO_ID = "Qwen/Qwen3-8B-Base"
BASE_REVISION = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
INSTRUCT_REPO_ID = "Qwen/Qwen3-8B"
INSTRUCT_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
EXPECTED_FREEZE_FINGERPRINT = (
    "sha256:3cdcbc30c99e492c45e126cd22feb903219b264f50cbd004ab01b734bd83b3b0"
)

ENDPOINT_SPECS: dict[str, dict[str, Any]] = {
    "B4v2": {
        "base_repo_id": BASE_REPO_ID,
        "base_revision": BASE_REVISION,
        "adapter_repo_id": "m97j/aw-runs-b4",
        "adapter_revision": "ef9a32095d5c4ed10fe4ab9b5914b320a89dd024",
        "adapter_subdir": "artifacts/final_adapter",
        "adapter_sha256": "sha256:5ba729c8dedb25ea4b440ca6e85b49a08c3c62bd973a5223fb319974a59e4f4a",
        "has_modules_to_save": True,
        "opener_seed": DEFAULT_BASE_OPENER_SEED,
        "few_shot_k": 0,
        "training_gpu_hours": 3.5,
    },
    "B6-R": {
        "base_repo_id": BASE_REPO_ID,
        "base_revision": BASE_REVISION,
        "adapter_repo_id": "m97j/aw-runs-b6",
        "adapter_revision": "4d0b8086728e738c6ad34213fb28471dd0be086a",
        "adapter_subdir": "artifacts/final_adapter",
        "adapter_sha256": "sha256:a1c4bcadeba0a615dff0a7d55b1f80118ab3f04ea26512f2a271861530c03296",
        "has_modules_to_save": True,
        "opener_seed": DEFAULT_BASE_OPENER_SEED,
        "few_shot_k": 0,
        "training_gpu_hours": 15.5,
    },
    "A2v2": {
        "base_repo_id": BASE_REPO_ID,
        "base_revision": BASE_REVISION,
        "adapter_repo_id": "m97j/aw-runs-a2",
        "adapter_revision": "19539552bf5439b471f033abd0fcb4276c04eb81",
        "adapter_subdir": "artifacts/final_adapter",
        "adapter_sha256": "sha256:51d76fd60317a78b521f0c996d90b33b9065679bb7e147078e2a89d338331267",
        "has_modules_to_save": False,
        "opener_seed": DEFAULT_BASE_OPENER_SEED,
        "few_shot_k": 0,
        "training_gpu_hours": 1.2,
    },
    "B5": {
        "base_repo_id": BASE_REPO_ID,
        "base_revision": BASE_REVISION,
        "adapter_repo_id": "m97j/aw-runs-b5",
        "adapter_revision": "b56aad152c07510c315be91a7801b18ddb674279",
        "adapter_subdir": "artifacts/final_adapter",
        "adapter_sha256": "sha256:78cce75dc6ed7921a6dd7199b9539e6b626095a1d745d3c4a2bdb4e56784413d",
        "has_modules_to_save": True,
        "opener_seed": DEFAULT_BASE_OPENER_SEED,
        "few_shot_k": 0,
        "training_gpu_hours": 4.5,
    },
    "C2_instruct": {
        "base_repo_id": INSTRUCT_REPO_ID,
        "base_revision": INSTRUCT_REVISION,
        "adapter_repo_id": None,
        "adapter_revision": None,
        "adapter_subdir": None,
        "adapter_sha256": None,
        "has_modules_to_save": False,
        "opener_seed": "",
        "few_shot_k": 3,
        "training_gpu_hours": 0.0,
    },
}

ENDPOINT_ORDER = ("B4v2", "B6-R", "A2v2", "B5", "C2_instruct")
SUITE_ORDER = (
    "eval_id",
    "eval_comp_ood",
    "eval_rule_ood",
    "eval_template_ood",
    "eval_adversarial",
)

CORE_CELLS: tuple[tuple[str, int, bool], ...] = (
    ("greedy", 1, False),
    ("constrained_greedy", 1, False),
    ("best_of_n", 4, False),
    ("best_of_n", 16, False),
    ("legality_pruned_beam", 4, False),
    ("legality_pruned_beam", 16, False),
    ("smc", 4, False),
    ("smc", 16, False),
    ("smc_privileged_bfs", 4, True),
    ("smc_privileged_bfs", 16, True),
)

B4V2_EXTENDED_CELLS: tuple[tuple[str, int, bool], ...] = (
    ("best_of_n", 32, False),
    ("best_of_n", 64, False),
    ("legality_pruned_beam", 32, False),
    ("smc", 32, False),
    ("smc", 64, False),
)


@dataclass(frozen=True)
class GridCellSpec:
    """One atomic 300-episode evaluation unit."""

    endpoint: str
    method: str
    budget: int
    privileged: bool
    suite: str

    @property
    def cell_id(self) -> str:
        return f"{self.endpoint}__{self.method}__n{self.budget}__{self.suite}"


def build_unit1_cell_schedule(
    endpoints: Sequence[str] = ENDPOINT_ORDER,
    suites: Sequence[str] = SUITE_ORDER,
    *,
    include_b4v2_extended: bool = True,
) -> list[GridCellSpec]:
    """Construct the deterministic ordered list of all Unit-1 evaluation cells."""
    cells: list[GridCellSpec] = []
    for endpoint in endpoints:
        method_specs = list(CORE_CELLS)
        if endpoint == "B4v2" and include_b4v2_extended:
            method_specs.extend(B4V2_EXTENDED_CELLS)
        for method, budget, privileged in method_specs:
            for suite in suites:
                cells.append(
                    GridCellSpec(
                        endpoint=endpoint,
                        method=method,
                        budget=budget,
                        privileged=privileged,
                        suite=suite,
                    )
                )
    return cells


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def build_fewshot_exemplars_from_sft(sft_jsonl: Path, count: int = 3) -> tuple[dict[str, str], ...]:
    """Deterministically build frozen C2 few-shot exemplars from train SFT."""
    exemplars: list[dict[str, str]] = []
    with sft_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            messages = json.loads(line)["messages"]
            users = [m["content"] for m in messages if m["role"] == "user"]
            assistants = [m["content"] for m in messages if m["role"] == "assistant"]
            if users and assistants:
                exemplars.append({"prompt": users[-1], "completion": assistants[-1]})
            if len(exemplars) == count:
                break
    if len(exemplars) < count:
        raise RuntimeError(f"Expected {count} exemplars in {sft_jsonl}, got {len(exemplars)}.")
    return tuple(exemplars)


def load_train_slice(
    prompts_jsonl: Path,
    *,
    start: int,
    count: int,
    forbidden_family_ids: set[str],
) -> list[Scenario]:
    """Load a disjoint training-family scenario slice with strict leakage guard."""
    scenarios: list[Scenario] = []
    seen = 0
    with prompts_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            fam = row.get("scenario_family_id", "")
            if fam in forbidden_family_ids or fam.startswith("eval_"):
                raise RuntimeError(f"Train/eval leakage detected: {fam!r}")
            if seen >= start:
                scenarios.append(Scenario.model_validate(row["scenario"]))
                if len(scenarios) >= count:
                    break
            seen += 1
    if len(scenarios) < count:
        raise RuntimeError(f"Insufficient train scenarios: needed {count} from {start}, got {len(scenarios)}.")
    return scenarios


def load_verified_frozen_suites(
    eval_suites_dir: Path,
    freeze_manifest_path: Path,
) -> tuple[dict[str, list[tuple[str, Scenario]]], dict[str, Any]]:
    """Load and SHA-256 verify all five frozen PlayWorld v1 evaluation suites."""
    manifest = json.loads(freeze_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("manifest_fingerprint") != EXPECTED_FREEZE_FINGERPRINT:
        raise RuntimeError(
            f"Freeze manifest fingerprint mismatch: expected {EXPECTED_FREEZE_FINGERPRINT}, "
            f"got {manifest.get('manifest_fingerprint')}"
        )

    suites: dict[str, list[tuple[str, Scenario]]] = {}
    for suite_name, entry in manifest["suites"].items():
        jsonl_path = eval_suites_dir / f"{suite_name}.jsonl"
        if not jsonl_path.is_file():
            raise FileNotFoundError(f"Missing frozen suite file: {jsonl_path}")
        bundle = build_data_bundle(
            jsonl_path,
            "evaluation",
            expected_fingerprint=entry["fingerprint"],
        )
        rows = [(str(rec.id), Scenario.model_validate(rec.scenario)) for rec in bundle.records]
        if len(rows) != int(entry["episodes"]):
            raise RuntimeError(f"Suite {suite_name} count mismatch: expected {entry['episodes']}, got {len(rows)}")
        suites[suite_name] = rows
    return suites, manifest


def _hf_upload_folder(local_dir: Path, repo_id: str, path_in_repo: str, msg: str) -> str | None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    info = api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="model",
        path_in_repo=path_in_repo,
        commit_message=msg,
    )
    return getattr(info, "oid", None)


def _hf_existing_files(repo_id: str) -> set[str]:
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        return set(api.list_repo_files(repo_id, repo_type="model"))
    except Exception:
        return set()


def _hf_download_json(repo_id: str, filename: str) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="model"))
    return json.loads(path.read_text(encoding="utf-8"))


def _outcome_to_trace(
    cell: GridCellSpec,
    ep_id: str,
    out: SearchOutcome,
) -> dict[str, Any]:
    return {
        "episode_id": ep_id,
        "suite": cell.suite,
        "endpoint": cell.endpoint,
        "method": cell.method,
        "budget": cell.budget,
        "privileged": out.privileged,
        "prediction_text": out.prediction_text,
        "passed": out.passed,
        "verifier_score": out.verifier_score,
        "reason_code": out.reason_code,
        "prefill_tokens": out.prefill_tokens,
        "generated_tokens": out.generated_tokens,
        "accelerator_seconds": round(out.accelerator_seconds, 6),
        "verifier_calls": out.verifier_calls,
        "ess_trace": list(out.ess_trace),
        "resample_steps": list(out.resample_steps),
        "active_particles_final": out.active_particles_final,
    }


def _execute_cell_on_backend(
    cell: GridCellSpec,
    episodes: Sequence[tuple[str, Scenario]],
    backend: HFPlayWorldBackend,
    *,
    seed: int = 42,
    greedy_batch_size: int = 16,
    target_batch_size: int = 128,
    target_beam_batch: int = 48,
) -> list[dict[str, Any]]:
    verifier = TerminalVerifierPotential()
    traces: list[dict[str, Any]] = []

    if cell.method == "greedy":
        for start in range(0, len(episodes), greedy_batch_size):
            batch = episodes[start : start + greedy_batch_size]
            gens = backend.generate_greedy_batch([sc for _, sc in batch])
            for (ep_id, sc), gen in zip(batch, gens, strict=True):
                score = verifier.score_text(sc, gen.text)
                traces.append(
                    {
                        "episode_id": ep_id,
                        "suite": cell.suite,
                        "endpoint": cell.endpoint,
                        "method": cell.method,
                        "budget": 1,
                        "privileged": False,
                        "prediction_text": gen.text,
                        "passed": bool(score.metadata.get("passed", False)),
                        "verifier_score": float(score.metadata.get("verifier_score", 0.0)),
                        "reason_code": score.reason_code,
                        "prefill_tokens": gen.prefill_tokens,
                        "generated_tokens": gen.generated_tokens,
                        "accelerator_seconds": round(gen.elapsed_seconds, 6),
                        "verifier_calls": score.verifier_calls,
                        "ess_trace": [],
                        "resample_steps": [],
                        "active_particles_final": 1,
                    }
                )
        return traces

    if cell.method == "constrained_greedy":
        outcomes = backend.run_gpu_beam_batch(
            [sc for _, sc in episodes],
            beam_width=1,
            method_name="constrained_greedy",
            target_batch_beams=target_beam_batch,
            terminal_potential=verifier,
        )
        return [
            _outcome_to_trace(cell, ep_id, out)
            for (ep_id, _), out in zip(episodes, outcomes, strict=True)
        ]

    if cell.method == "legality_pruned_beam":
        outcomes = backend.run_gpu_beam_batch(
            [sc for _, sc in episodes],
            beam_width=cell.budget,
            method_name="legality_pruned_beam",
            target_batch_beams=target_beam_batch,
            terminal_potential=verifier,
        )
        return [
            _outcome_to_trace(cell, ep_id, out)
            for (ep_id, _), out in zip(episodes, outcomes, strict=True)
        ]

    if cell.method == "best_of_n":
        outcomes = backend.run_gpu_best_of_n_batch(
            [sc for _, sc in episodes],
            n=cell.budget,
            seeds=[seed + idx * 1000 for idx in range(len(episodes))],
            target_batch_size=target_batch_size,
            terminal_potential=verifier,
        )
        return [
            _outcome_to_trace(cell, ep_id, out)
            for (ep_id, _), out in zip(episodes, outcomes, strict=True)
        ]

    if cell.method in {"smc", "smc_privileged_bfs"}:
        outcomes = backend.run_gpu_smc_batch(
            [sc for _, sc in episodes],
            num_particles=cell.budget,
            rngs=[random.Random(seed + idx) for idx in range(len(episodes))],
            ess_threshold=0.5,
            use_privileged_bfs=(cell.method == "smc_privileged_bfs"),
            bfs_beta=0.5,
            target_batch_size=target_batch_size,
            terminal_potential=verifier,
        )
        return [
            _outcome_to_trace(cell, ep_id, out)
            for (ep_id, _), out in zip(episodes, outcomes, strict=True)
        ]

    raise ValueError(f"Unsupported method {cell.method!r}")


def summarize_cell_traces(cell: GridCellSpec, traces: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact summary statistics for one completed 300-episode cell."""
    n = len(traces)
    passed = sum(1 for t in traces if t["passed"])
    total_pre = sum(int(t["prefill_tokens"]) for t in traces)
    total_gen = sum(int(t["generated_tokens"]) for t in traces)
    total_tok = total_pre + total_gen
    total_sec = sum(float(t["accelerator_seconds"]) for t in traces)
    total_v = sum(int(t["verifier_calls"]) for t in traces)
    min_ess_fracs = [
        min(t["ess_trace"]) / cell.budget
        for t in traces
        if t.get("ess_trace") and cell.budget > 0
    ]
    return {
        "cell_id": cell.cell_id,
        "endpoint": cell.endpoint,
        "method": cell.method,
        "budget": cell.budget,
        "privileged": cell.privileged,
        "suite": cell.suite,
        "episodes": n,
        "passed_count": passed,
        "pass_rate": round(passed / n, 6),
        "mean_verifier_score": round(sum(float(t["verifier_score"]) for t in traces) / n, 6),
        "total_prefill_tokens": total_pre,
        "total_generated_tokens": total_gen,
        "total_tokens": total_tok,
        "total_accelerator_seconds": round(total_sec, 4),
        "total_verifier_calls": total_v,
        "mean_tokens_per_query": round(total_tok / n, 2),
        "mean_gpu_seconds_per_query": round(total_sec / n, 4),
        "tokens_per_solved_episode": round(total_tok / passed, 2) if passed > 0 else None,
        "gpu_seconds_per_solved_episode": round(total_sec / passed, 4) if passed > 0 else None,
        "mean_min_ess_fraction": (
            round(sum(min_ess_fracs) / len(min_ess_fracs), 4) if min_ess_fracs else None
        ),
    }


def _replay_verify_cell(
    traces_path: Path,
    episodes: Sequence[tuple[str, Scenario]],
) -> dict[str, Any]:
    """Independently replay all 300 predictions against default_playworld_verifier."""
    verifier = TerminalVerifierPotential()
    by_id = dict(episodes)
    checked = 0
    mismatches = 0
    with traces_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            sc = by_id[row["episode_id"]]
            verdict = verifier.score_text(sc, row["prediction_text"])
            replayed_pass = bool(verdict.metadata.get("passed", False))
            if replayed_pass != bool(row["passed"]):
                mismatches += 1
            checked += 1
    return {"checked": checked, "mismatches": mismatches, "replay_exact_match": mismatches == 0}


def compute_primary_contrasts(
    cell_pass_vectors: dict[str, list[float]],
    suites: Sequence[str] = SUITE_ORDER,
) -> dict[str, Any]:
    """Compute pre-registered Q1-Q5 paired contrasts with Holm-Bonferroni."""
    raw_results: list[PairedContrastResult] = []

    def _pair(cid: str, key_a: str, key_b: str) -> None:
        if key_a in cell_pass_vectors and key_b in cell_pass_vectors:
            raw_results.append(
                evaluate_paired_contrast(cid, cell_pass_vectors[key_a], cell_pass_vectors[key_b])
            )

    # Pooled across all 5 suites (1,500 paired episodes) for primary family Q1-Q5
    def _concat(ep: str, method: str, budget: int) -> list[float] | None:
        out: list[float] = []
        for s in suites:
            k = f"{ep}__{method}__n{budget}__{s}"
            if k not in cell_pass_vectors:
                return None
            out.extend(cell_pass_vectors[k])
        return out

    b4_smc16 = _concat("B4v2", "smc", 16)
    b4_bon16 = _concat("B4v2", "best_of_n", 16)
    b4_beam16 = _concat("B4v2", "legality_pruned_beam", 16)
    b4_greedy = _concat("B4v2", "greedy", 1)
    b6_smc16 = _concat("B6-R", "smc", 16)
    b6_greedy = _concat("B6-R", "greedy", 1)
    a2_smc16 = _concat("A2v2", "smc", 16)
    a2_greedy = _concat("A2v2", "greedy", 1)

    if b4_smc16 and b4_bon16:
        raw_results.append(evaluate_paired_contrast("Q1_b4v2_smc16_vs_bon16_all_suites", b4_smc16, b4_bon16))
    if b4_smc16 and b4_beam16:
        raw_results.append(evaluate_paired_contrast("Q2_b4v2_smc16_vs_beam16_all_suites", b4_smc16, b4_beam16))
    if b4_smc16 and b4_greedy:
        raw_results.append(evaluate_paired_contrast("Q3_b4v2_smc16_vs_greedy_all_suites", b4_smc16, b4_greedy))
    if b4_smc16 and b4_greedy and b6_smc16 and b6_greedy:
        gain_b4 = [a - b for a, b in zip(b4_smc16, b4_greedy, strict=True)]
        gain_b6 = [a - b for a, b in zip(b6_smc16, b6_greedy, strict=True)]
        raw_results.append(evaluate_paired_contrast("Q4_smc16_gain_b4v2_vs_b6r_all_suites", gain_b4, gain_b6))
    if b4_smc16 and b4_greedy and a2_smc16 and a2_greedy:
        gain_b4 = [a - b for a, b in zip(b4_smc16, b4_greedy, strict=True)]
        gain_a2 = [a - b for a, b in zip(a2_smc16, a2_greedy, strict=True)]
        raw_results.append(evaluate_paired_contrast("Q5_smc16_gain_b4v2_vs_a2v2_all_suites", gain_b4, gain_a2))

    adjusted = apply_holm_bonferroni(raw_results, alpha=0.05)

    # Also compute per-suite secondary paired contrasts
    per_suite: list[dict[str, Any]] = []
    for s in suites:
        for cid, ka, kb in [
            (f"b4v2_smc16_vs_bon16__{s}", f"B4v2__smc__n16__{s}", f"B4v2__best_of_n__n16__{s}"),
            (f"b4v2_smc16_vs_greedy__{s}", f"B4v2__smc__n16__{s}", f"B4v2__greedy__n1__{s}"),
            (f"b6r_smc16_vs_greedy__{s}", f"B6-R__smc__n16__{s}", f"B6-R__greedy__n1__{s}"),
            (f"a2v2_constrained_vs_greedy__{s}", f"A2v2__constrained_greedy__n1__{s}", f"A2v2__greedy__n1__{s}"),
        ]:
            if ka in cell_pass_vectors and kb in cell_pass_vectors:
                per_suite.append(
                    evaluate_paired_contrast(cid, cell_pass_vectors[ka], cell_pass_vectors[kb]).to_dict()
                )
    _ = _pair
    return {
        "primary_family_holm_bonferroni": [r.to_dict() for r in adjusted],
        "per_suite_secondary": per_suite,
    }


def _evaluate_greedy_parity(
    scenarios: Sequence[Scenario],
    adapter_dir: Path,
    expected_sha256: str,
    *,
    merge_adapter: bool,
    batch_size: int = 16,
) -> dict[str, Any]:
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

    passed_count = 0
    schema_valid = 0
    total_gen = 0
    t0 = time.perf_counter()
    for start in range(0, len(scenarios), batch_size):
        batch = scenarios[start : start + batch_size]
        gens = backend.generate_greedy_batch(batch)
        for sc, gen in zip(batch, gens, strict=True):
            total_gen += gen.generated_tokens
            score = verifier.score_text(sc, gen.text)
            passed_count += int(bool(score.metadata.get("passed", False)))
            schema_valid += int(score.reason_code != "malformed_json")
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
        "passed": passed_count,
        "pass_rate": round(passed_count / n, 6),
        "schema_valid_rate": round(schema_valid / n, 6),
        "total_generated_tokens": total_gen,
        "elapsed_seconds": round(elapsed, 3),
    }


def _write_status(status_path: Path, phase: str, **extra: Any) -> None:
    payload = {"phase": phase, "updated_at_unix": time.time(), **extra}
    status_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run full pre-registered v2-IT Unit 1 GPU campaign.")
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--train-prompts", type=Path, required=True)
    parser.add_argument("--train-sft", type=Path, required=True)
    parser.add_argument("--eval-suites-dir", type=Path, required=True)
    parser.add_argument("--freeze-manifest", type=Path, required=True)
    parser.add_argument("--adapters-root", type=Path, required=True)
    parser.add_argument(
        "--hf-persist-repo",
        required=True,
        help="Target Hugging Face repository ID for per-cell atomic persistence.",
    )
    parser.add_argument("--status-path", type=Path, required=True)
    parser.add_argument("--session-max-hours", type=float, default=22.5)
    parser.add_argument("--parity-episodes", type=int, default=300)
    parser.add_argument("--tuning-episodes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--required-engine-version",
        default="v3_beam32_batch128",
        help="Recompute any non-greedy HF cell whose manifest lacks this serving_engine_version.",
    )
    args = parser.parse_args(argv)

    import torch

    from axiom_world.inference_time.hf_backend import verify_adapter_file_sha256

    session_start = time.time()
    session_deadline = session_start + args.session_max_hours * 3600.0
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    hf_prefix = f"unit1/{args.campaign_id}"

    # Verify frozen evaluation suites fail-closed upfront
    frozen_suites, freeze_manifest = load_verified_frozen_suites(
        args.eval_suites_dir, args.freeze_manifest
    )
    forbidden_families = set(freeze_manifest["eval_family_ids"])
    fewshot_exemplars = build_fewshot_exemplars_from_sft(args.train_sft, count=3)

    # Verify all local adapters SHA-256 fail-closed
    for ep in ("B4v2", "B6-R", "A2v2", "B5"):
        spec = ENDPOINT_SPECS[ep]
        adapter_dir = args.adapters_root / ep / spec["adapter_subdir"]
        verify_adapter_file_sha256(adapter_dir, spec["adapter_sha256"])

    existing_hf = _hf_existing_files(args.hf_persist_repo)
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)

    # -- Phase 1: Serving Equivalence Gate (resumable from HF) ----------------
    phase1_remote = f"{hf_prefix}/phase1/phase1_equivalence_gate.json"
    phase1_local_dir = work / "phase1"
    phase1_local_dir.mkdir(parents=True, exist_ok=True)
    if phase1_remote in existing_hf:
        phase1_report = _hf_download_json(args.hf_persist_repo, phase1_remote)
        (phase1_local_dir / "phase1_equivalence_gate.json").write_text(
            json.dumps(phase1_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    else:
        _write_status(args.status_path, "phase1_equivalence_gate", device=device_name)

        parity_scenarios = load_train_slice(
            args.train_prompts, start=0, count=args.parity_episodes, forbidden_family_ids=forbidden_families
        )
        ep_results: dict[str, Any] = {}
        merge_map: dict[str, bool] = {}
        for ep in ("B4v2", "B5", "B6-R"):
            spec = ENDPOINT_SPECS[ep]
            adir = args.adapters_root / ep / spec["adapter_subdir"]
            peft_res = _evaluate_greedy_parity(parity_scenarios, adir, spec["adapter_sha256"], merge_adapter=False)
            merged_res = _evaluate_greedy_parity(parity_scenarios, adir, spec["adapter_sha256"], merge_adapter=True)
            abs_delta = abs(merged_res["pass_rate"] - peft_res["pass_rate"])
            gate_ok = abs_delta <= 0.01
            merge_map[ep] = gate_ok
            ep_results[ep] = {
                "peft_bf16": peft_res,
                "merged_bf16": merged_res,
                "abs_pass_rate_delta": round(abs_delta, 6),
                "gate_passed": gate_ok,
            }
        merge_map["A2v2"] = False
        merge_map["C2_instruct"] = False
        phase1_report = {
            "registration_commit_sha": REGISTRATION_COMMIT_SHA,
            "device": device_name,
            "parity_episodes": args.parity_episodes,
            "endpoints": ep_results,
            "merge_adapter_approved": merge_map,
            "all_equivalence_gates_passed": all(v["gate_passed"] for v in ep_results.values()),
        }
        (phase1_local_dir / "phase1_equivalence_gate.json").write_text(
            json.dumps(phase1_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _hf_upload_folder(
            phase1_local_dir,
            args.hf_persist_repo,
            f"{hf_prefix}/phase1",
            f"v2-IT Unit 1 Phase 1 equivalence gate ({args.campaign_id})",
        )
        existing_hf = _hf_existing_files(args.hf_persist_repo)

    merge_approved: dict[str, bool] = phase1_report["merge_adapter_approved"]

    # -- Phase 2: Train-Only Tuning (<= 3 configs, resumable from HF) ---------
    phase2_remote = f"{hf_prefix}/phase2/phase2_tuning_decision.json"
    phase2_local_dir = work / "phase2"
    phase2_local_dir.mkdir(parents=True, exist_ok=True)
    if phase2_remote in existing_hf:
        phase2_report = _hf_download_json(args.hf_persist_repo, phase2_remote)
        (phase2_local_dir / "phase2_tuning_decision.json").write_text(
            json.dumps(phase2_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    else:
        _write_status(args.status_path, "phase2_train_tuning", device=device_name)
        tuning_scenarios = load_train_slice(
            args.train_prompts,
            start=args.parity_episodes,
            count=args.tuning_episodes,
            forbidden_family_ids=forbidden_families,
        )
        b4_spec = ENDPOINT_SPECS["B4v2"]
        b4_cfg = ModelLoadConfig(
            base_repo_id=b4_spec["base_repo_id"],
            base_revision=b4_spec["base_revision"],
            adapter_dir=args.adapters_root / "B4v2" / b4_spec["adapter_subdir"],
            expected_adapter_sha256=b4_spec["adapter_sha256"],
            merge_adapter=bool(merge_approved.get("B4v2", False)),
            opener_seed=b4_spec["opener_seed"],
        )
        model, tokenizer, _ = load_playworld_model(b4_cfg)
        tuning_trials: list[dict[str, Any]] = []
        for temp in (0.6, 0.8, 1.0):
            trial_name = f"trial_t{str(temp).replace('.', '_')}.json"
            trial_remote = f"{hf_prefix}/phase2/{trial_name}"
            if trial_remote in existing_hf:
                trial_obj = _hf_download_json(args.hf_persist_repo, trial_remote)
                (phase2_local_dir / trial_name).write_text(
                    json.dumps(trial_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                tuning_trials.append(trial_obj)
                continue

            _write_status(
                args.status_path,
                "phase2_train_tuning",
                device=device_name,
                current_temperature=temp,
                completed_trials=len(tuning_trials),
            )
            backend = HFPlayWorldBackend(
                model,
                tokenizer,
                opener_seed=b4_spec["opener_seed"],
                temperature=temp,
                top_p=0.95,
            )
            passed = 0
            score_sum = 0.0
            t0 = time.perf_counter()
            for idx, sc in enumerate(tuning_scenarios):
                out = backend.run_gpu_smc(sc, num_particles=16, rng=random.Random(args.seed + idx))
                passed += int(out.passed)
                score_sum += out.verifier_score
            elapsed = time.perf_counter() - t0
            trial_obj = {
                "temperature": temp,
                "top_p": 0.95,
                "ess_threshold": 0.5,
                "episodes": len(tuning_scenarios),
                "passed": passed,
                "pass_rate": round(passed / len(tuning_scenarios), 6),
                "mean_score": round(score_sum / len(tuning_scenarios), 6),
                "elapsed_seconds": round(elapsed, 2),
            }
            (phase2_local_dir / trial_name).write_text(
                json.dumps(trial_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            _hf_upload_folder(
                phase2_local_dir,
                args.hf_persist_repo,
                f"{hf_prefix}/phase2",
                f"v2-IT Unit 1 Phase 2 trial T={temp} ({args.campaign_id})",
            )
            existing_hf.add(trial_remote)
            tuning_trials.append(trial_obj)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        best_trial = max(
            tuning_trials,
            key=lambda r: (r["pass_rate"], r["mean_score"], -r["temperature"]),
        )
        phase2_report = {
            "registration_commit_sha": REGISTRATION_COMMIT_SHA,
            "device": device_name,
            "split": "train_families_only",
            "max_configurations_cap": 3,
            "evaluated_configurations": len(tuning_trials),
            "trials": tuning_trials,
            "selected_temperature": best_trial["temperature"],
            "selected_top_p": 0.95,
            "selected_ess_threshold": 0.5,
        }
        (phase2_local_dir / "phase2_tuning_decision.json").write_text(
            json.dumps(phase2_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _hf_upload_folder(
            phase2_local_dir,
            args.hf_persist_repo,
            f"{hf_prefix}/phase2",
            f"v2-IT Unit 1 Phase 2 train-only tuning ({args.campaign_id})",
        )
        existing_hf = _hf_existing_files(args.hf_persist_repo)

    selected_temp = float(phase2_report["selected_temperature"])

    # -- Phase 3: Full Pre-Registered Frozen Evaluation Grid ------------------
    schedule = build_unit1_cell_schedule()
    total_cells = len(schedule)
    completed_cells: dict[str, dict[str, Any]] = {}

    def _cell_needs_run(cell: GridCellSpec) -> bool:
        m_rel = f"{hf_prefix}/cells/{cell.cell_id}/cell_manifest.json"
        if m_rel not in existing_hf:
            return True
        if cell.method != "greedy" and args.required_engine_version:
            manifest = _hf_download_json(args.hf_persist_repo, m_rel)
            if manifest.get("serving_engine_version") != args.required_engine_version:
                return True
        return False

    for endpoint in ENDPOINT_ORDER:
        ep_cells = [c for c in schedule if c.endpoint == endpoint]
        pending_cells = [c for c in ep_cells if _cell_needs_run(c)]
        if not pending_cells:
            continue

        spec = ENDPOINT_SPECS[endpoint]
        adapter_dir = (
            args.adapters_root / endpoint / spec["adapter_subdir"]
            if spec["adapter_subdir"] is not None
            else None
        )
        load_cfg = ModelLoadConfig(
            base_repo_id=spec["base_repo_id"],
            base_revision=spec["base_revision"],
            adapter_dir=adapter_dir,
            expected_adapter_sha256=spec["adapter_sha256"],
            merge_adapter=bool(merge_approved.get(endpoint, False)),
            opener_seed=spec["opener_seed"],
            few_shot_exemplars=fewshot_exemplars if spec["few_shot_k"] > 0 else (),
        )
        _write_status(
            args.status_path,
            "phase3_loading_endpoint",
            endpoint=endpoint,
            completed_cells=len(
                [c for c in schedule if f"{hf_prefix}/cells/{c.cell_id}/cell_manifest.json" in existing_hf]
            ),
            total_cells=total_cells,
            selected_temperature=selected_temp,
        )
        model, tokenizer, verified_sha = load_playworld_model(load_cfg)
        backend = HFPlayWorldBackend(
            model,
            tokenizer,
            opener_seed=spec["opener_seed"],
            few_shot_exemplars=fewshot_exemplars if spec["few_shot_k"] > 0 else (),
            temperature=selected_temp,
            top_p=0.95,
        )

        for cell in pending_cells:
            if time.time() >= session_deadline:
                del backend
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                done_now = len(
                    [c for c in schedule if f"{hf_prefix}/cells/{c.cell_id}/cell_manifest.json" in existing_hf]
                )
                _write_status(
                    args.status_path,
                    "session_boundary_reached",
                    completed_cells=done_now,
                    total_cells=total_cells,
                    next_cell_id=cell.cell_id,
                    device=device_name,
                )
                return 20

            done_now = len(
                [c for c in schedule if f"{hf_prefix}/cells/{c.cell_id}/cell_manifest.json" in existing_hf]
            )
            _write_status(
                args.status_path,
                "phase3_running_cell",
                endpoint=endpoint,
                current_cell_id=cell.cell_id,
                completed_cells=done_now,
                total_cells=total_cells,
                device=device_name,
                selected_temperature=selected_temp,
            )

            episodes = frozen_suites[cell.suite]
            # Scale batch concurrency for multi-shot long-context endpoints (e.g., 3-shot C2_instruct,
            # ~3.6x prompt length) to preserve exact per-episode search semantics without KV-cache OOM.
            is_few_shot = int(spec.get("few_shot_k", 0)) > 0
            ep_target_batch_size = 64 if is_few_shot else 128
            ep_target_beam_batch = 12 if is_few_shot else 48
            traces = _execute_cell_on_backend(
                cell,
                episodes,
                backend,
                seed=args.seed,
                target_batch_size=ep_target_batch_size,
                target_beam_batch=ep_target_beam_batch,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            summary = summarize_cell_traces(cell, traces)

            cell_dir = work / "cells" / cell.cell_id
            cell_dir.mkdir(parents=True, exist_ok=True)
            traces_path = cell_dir / "traces.jsonl"
            with traces_path.open("w", encoding="utf-8") as handle:
                for row in traces:
                    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

            replay_check = _replay_verify_cell(traces_path, episodes)
            if not replay_check["replay_exact_match"]:
                raise RuntimeError(f"Replay verification mismatch on {cell.cell_id}: {replay_check}")

            summary_path = cell_dir / "cell_summary.json"
            summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            manifest_obj = {
                "cell_id": cell.cell_id,
                "registration_commit_sha": REGISTRATION_COMMIT_SHA,
                "campaign_id": args.campaign_id,
                "serving_engine_version": args.required_engine_version or "v2_kv_batch64",
                "effective_target_batch_size": ep_target_batch_size,
                "effective_target_beam_batch": ep_target_beam_batch,
                "device": device_name,
                "endpoint": cell.endpoint,
                "adapter_sha256": verified_sha,
                "merge_adapter": load_cfg.merge_adapter,
                "method": cell.method,
                "budget": cell.budget,
                "privileged": cell.privileged,
                "suite": cell.suite,
                "suite_fingerprint": freeze_manifest["suites"][cell.suite]["fingerprint"],
                "selected_temperature": selected_temp,
                "episode_count": len(traces),
                "traces_sha256": sha256_file(traces_path),
                "summary_sha256": sha256_file(summary_path),
                "independent_replay": replay_check,
            }
            (cell_dir / "cell_manifest.json").write_text(
                json.dumps(manifest_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            commit_oid = _hf_upload_folder(
                cell_dir,
                args.hf_persist_repo,
                f"{hf_prefix}/cells/{cell.cell_id}",
                f"v2-IT Unit 1 cell {cell.cell_id} ({args.campaign_id})",
            )
            completed_cells[cell.cell_id] = {**summary, "hf_commit_oid": commit_oid}
            existing_hf.add(f"{hf_prefix}/cells/{cell.cell_id}/cell_manifest.json")

        del backend
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- Phase 4: Final Aggregation, Paired Statistics & Completion Receipt ---
    _write_status(
        args.status_path,
        "phase4_aggregating_final_report",
        completed_cells=total_cells,
        total_cells=total_cells,
    )
    from huggingface_hub import hf_hub_download

    ledger = InferenceComputeLedger()
    for ep, spec in ENDPOINT_SPECS.items():
        ledger.register_training_compute(
            TrainingComputeRecord(
                endpoint_id=ep,
                training_gpu_hours=float(spec["training_gpu_hours"]),
                gpu_type="v1_G4_recorded_estimate",
                notes="Reported separately beside inference compute per registration §5.2.",
            )
        )

    cell_pass_vectors: dict[str, list[float]] = {}
    all_cell_manifests: dict[str, Any] = {}
    all_cell_summaries: dict[str, Any] = {}

    for cell in schedule:
        c_manifest_rel = f"{hf_prefix}/cells/{cell.cell_id}/cell_manifest.json"
        c_summary_rel = f"{hf_prefix}/cells/{cell.cell_id}/cell_summary.json"
        c_traces_rel = f"{hf_prefix}/cells/{cell.cell_id}/traces.jsonl"
        all_cell_manifests[cell.cell_id] = _hf_download_json(args.hf_persist_repo, c_manifest_rel)
        all_cell_summaries[cell.cell_id] = _hf_download_json(args.hf_persist_repo, c_summary_rel)
        traces_local = Path(
            hf_hub_download(repo_id=args.hf_persist_repo, filename=c_traces_rel, repo_type="model")
        )
        pass_vec: list[float] = []
        with traces_local.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                pass_vec.append(1.0 if row["passed"] else 0.0)
                ess_list = row.get("ess_trace") or []
                ledger.record_episode(
                    EpisodeComputeRecord(
                        episode_id=row["episode_id"],
                        suite=row["suite"],
                        endpoint_id=row["endpoint"],
                        method=row["method"],
                        particle_budget=int(row["budget"]),
                        privileged=bool(row["privileged"]),
                        passed=bool(row["passed"]),
                        verifier_score=float(row["verifier_score"]),
                        reason_code=row["reason_code"],
                        prefill_tokens=int(row["prefill_tokens"]),
                        generated_tokens=int(row["generated_tokens"]),
                        accelerator_seconds=float(row["accelerator_seconds"]),
                        verifier_calls=int(row["verifier_calls"]),
                        final_ess=float(ess_list[-1]) if ess_list else None,
                        min_ess_fraction=(min(ess_list) / int(row["budget"])) if ess_list else None,
                        resample_count=len(row.get("resample_steps") or []),
                    )
                )
        cell_pass_vectors[cell.cell_id] = pass_vec

    contrasts = compute_primary_contrasts(cell_pass_vectors)
    final_dir = work / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    final_report = {
        "protocol_version": "v2-IT-unit1",
        "registration_commit_sha": REGISTRATION_COMMIT_SHA,
        "campaign_id": args.campaign_id,
        "freeze_manifest_fingerprint": EXPECTED_FREEZE_FINGERPRINT,
        "phase1_equivalence_gate": phase1_report,
        "phase2_tuning_decision": phase2_report,
        "total_cells_completed": len(all_cell_summaries),
        "total_cells_expected": total_cells,
        "contrasts": contrasts,
        "compute_ledger": ledger.to_json_dict(),
        "cell_summaries": all_cell_summaries,
    }
    report_path = final_dir / "unit1_final_report.json"
    report_path.write_text(json.dumps(final_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    receipt = {
        "campaign_id": args.campaign_id,
        "registration_commit_sha": REGISTRATION_COMMIT_SHA,
        "full_approved_scope_verified": len(all_cell_summaries) == total_cells,
        "all_replays_exact_match": all(
            m["independent_replay"]["replay_exact_match"] for m in all_cell_manifests.values()
        ),
        "total_cells_verified": len(all_cell_summaries),
        "final_report_sha256": sha256_file(report_path),
        "completed_at_unix": time.time(),
    }
    receipt_path = final_dir / "completion_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    final_commit_oid = _hf_upload_folder(
        final_dir,
        args.hf_persist_repo,
        f"{hf_prefix}/final",
        f"v2-IT Unit 1 final verified report ({args.campaign_id})",
    )
    _write_status(
        args.status_path,
        "campaign_complete_verified_hf",
        campaign_id=args.campaign_id,
        total_cells=total_cells,
        final_report_sha256=receipt["final_report_sha256"],
        completion_receipt_sha256=sha256_file(receipt_path),
        hf_persist_repo=args.hf_persist_repo,
        hf_final_commit_oid=final_commit_oid,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
