"""Deterministically build and SHA-256 freeze Protocol V3-R Unit 1 datasets.

Writes compact git-tracked frozen evaluation/validation suites and manifest to
``data/v3_r/unit1/{val_v3r_dev.jsonl, eval_v3r_id.jsonl, freeze_manifest.json}``
while deterministically generating and SHA-256 pinning ``train_v3r_sft.jsonl``
and ``train_v3r_rl_pool.jsonl`` (strictly from ``H_train``, ``H_train ∩ H_unseen == ∅``).

Also verifies fail-closed that the untouched frozen ``v3-feasibility-unit1``
manifest matches its registered fingerprint and that non-privileged
``ActiveSysIdAnyV3Actor`` achieves 100.0% identification within budget on every
nominal ``val_v3r_dev`` and ``eval_v3r_id`` episode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from axiom_world.v3_feasibility.mechanisms import (
    DiagnosticEpisode,
    fingerprint_episodes,
)
from axiom_world.v3_feasibility.sandbox import SafeHypothesisSandbox
from axiom_world.v3_r.evaluator import ActiveSysIdAnyV3Actor, run_v3r_episode
from axiom_world.v3_r.leakage import (
    assert_records_free_of_unseen_families,
    assert_split_disjointness,
    assert_zero_family_overlap,
)
from axiom_world.v3_r.sft_data import build_rl_prompt_records, build_sft_turns_from_episodes
from axiom_world.v3_r.train_families import (
    TRAIN_FAMILY_NAMES,
    UNSEEN_FAMILY_NAMES,
    build_h_train_episodes,
)


def _sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _serialize_jsonl(rows: list[dict[str, Any]]) -> bytes:
    return ("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n").encode("utf-8")


def _verify_unseen_feasibility_manifest(manifest_path: Path, expected_fp: str) -> str:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen v3-feasibility manifest missing: {manifest_path}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual = str(raw.get("manifest_fingerprint", ""))
    if actual != expected_fp:
        raise RuntimeError(
            f"Untouched v3-feasibility manifest fingerprint mismatch: "
            f"expected {expected_fp}, got {actual}"
        )
    return actual


def load_v3r_frozen_splits(
    manifest_path: Path,
) -> tuple[dict[str, list[DiagnosticEpisode]], dict[str, Any]]:
    """Fail-closed loader verifying every frozen V3-R split file and manifest hash."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"V3-R freeze manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent

    # Verify combined manifest fingerprint
    payload = json.dumps(
        {
            "frozen_eval_suites": manifest["frozen_eval_suites"],
            "deterministic_train_pools": manifest["deterministic_train_pools"],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    expected_fp = _sha256_bytes(payload)
    if manifest.get("manifest_fingerprint") != expected_fp:
        raise RuntimeError(
            f"V3-R manifest_fingerprint mismatch: logged {manifest.get('manifest_fingerprint')}, "
            f"computed {expected_fp}"
        )

    suites: dict[str, list[DiagnosticEpisode]] = {}
    for sname, entry in manifest["frozen_eval_suites"].items():
        fpath = base_dir / str(entry["filename"])
        raw_bytes = fpath.read_bytes()
        if _sha256_bytes(raw_bytes) != entry["file_sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on frozen split {fpath}")
        eps = [
            DiagnosticEpisode.from_dict(json.loads(line))
            for line in raw_bytes.decode("utf-8").splitlines()
            if line.strip()
        ]
        if len(eps) != int(entry["count"]):
            raise RuntimeError(f"Episode count mismatch on {sname}: {len(eps)} != {entry['count']}")
        if fingerprint_episodes(eps) != entry["episodes_fingerprint"]:
            raise RuntimeError(f"Episode fingerprint mismatch on {sname}")
        suites[sname] = eps
    return suites, manifest


def verify_v3r_train_pool_hashes(manifest_path: Path, train_dir: Path) -> dict[str, str]:
    """Verify regenerated train_v3r_sft.jsonl and train_v3r_rl_pool.jsonl match pinned SHA-256."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified: dict[str, str] = {}
    for name, entry in manifest["deterministic_train_pools"].items():
        fpath = train_dir / str(entry["filename"])
        if not fpath.is_file():
            raise FileNotFoundError(f"Training pool file missing: {fpath}")
        actual = _sha256_bytes(fpath.read_bytes())
        if actual != entry["file_sha256"]:
            raise RuntimeError(
                f"Training pool SHA-256 mismatch for {name}: expected {entry['file_sha256']}, got {actual}"
            )
        verified[name] = actual
    return verified


def build_and_freeze_v3r(
    config_path: Path,
    out_dir: Path,
    *,
    train_out_dir: Path | None = None,
) -> dict[str, Any]:
    """Build, verify zero-leakage & Bayesian identifiability, and freeze V3-R Unit 1 datasets."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    counts = data_cfg["counts"]
    seeds = data_cfg["seeds"]
    n_fam = len(TRAIN_FAMILY_NAMES)
    budget = int(data_cfg["experiment_budget_steps"])

    # 1. Fail-closed isolation & untouched v3-feasibility manifest checks
    overlap_report = assert_zero_family_overlap()
    v3_feas_fp = _verify_unseen_feasibility_manifest(
        Path(data_cfg["v3_feasibility_manifest_path"]),
        str(data_cfg["expected_v3_feasibility_manifest_fp"]),
    )

    for key in (
        "train_v3r_sft_turns",
        "train_v3r_rl_prompts",
        "val_v3r_dev_episodes",
        "eval_v3r_id_episodes",
    ):
        if int(counts[key]) % n_fam != 0:
            raise ValueError(f"Count {key}={counts[key]} is not divisible by {n_fam} H_train families")

    # 2. Build strictly disjoint H_train episodes across train / val / eval_id
    sft_episodes = build_h_train_episodes(
        suite_name="train_v3r_sft",
        split_key="train",
        per_family_count=int(counts["train_v3r_sft_turns"]) // n_fam,
        seed=int(seeds["sft_seed"]),
        cost_asymmetric_fraction=0.40,
        mechanism_shift_fraction=0.15,
        experiment_budget=budget,
    )
    rl_episodes = build_h_train_episodes(
        suite_name="train_v3r_rl_pool",
        split_key="train",
        per_family_count=int(counts["train_v3r_rl_prompts"]) // n_fam,
        seed=int(seeds["rl_pool_seed"]),
        cost_asymmetric_fraction=0.40,
        mechanism_shift_fraction=0.15,
        experiment_budget=budget,
    )
    val_episodes = build_h_train_episodes(
        suite_name="val_v3r_dev",
        split_key="val",
        per_family_count=int(counts["val_v3r_dev_episodes"]) // n_fam,
        seed=int(seeds["val_dev_seed"]),
        cost_asymmetric_fraction=0.40,
        mechanism_shift_fraction=0.0,
        experiment_budget=budget,
    )
    eval_id_episodes = build_h_train_episodes(
        suite_name="eval_v3r_id",
        split_key="eval_id",
        per_family_count=int(counts["eval_v3r_id_episodes"]) // n_fam,
        seed=int(seeds["eval_id_seed"]),
        cost_asymmetric_fraction=0.40,
        mechanism_shift_fraction=0.0,
        experiment_budget=budget,
    )

    split_report = assert_split_disjointness(
        sft_episodes + rl_episodes, val_episodes, eval_id_episodes
    )

    # 3. Verify 100.0% non-privileged Bayesian identifiability on every nominal val & eval_id episode
    sb_cfg = cfg["sandbox"]
    sandbox = SafeHypothesisSandbox(
        max_code_chars=int(sb_cfg["max_code_chars"]),
        max_ast_nodes=int(sb_cfg["max_ast_nodes"]),
        max_loop_bound=int(sb_cfg["max_loop_iterations"]),
    )
    bayes_actor = ActiveSysIdAnyV3Actor()
    for label, eps in (("val_v3r_dev", val_episodes), ("eval_v3r_id", eval_id_episodes)):
        for idx, ep in enumerate(eps):
            res = run_v3r_episode(ep, bayes_actor, sandbox, episode_index=idx)
            if not res.replay_exact_match:
                raise RuntimeError(
                    f"Replay verification failed for {label}/{ep.episode_id}: {res.replay_mismatches}"
                )
            if res.held_out_acc < 0.999999:
                raise RuntimeError(
                    f"ActiveSysIdAnyV3Actor failed 100% identification on {label}/{ep.episode_id}: "
                    f"acc={res.held_out_acc:.4f}, state={ep.public_state}, true={ep.true_mechanism_id}"
                )
            if res.mean_eig_cost_regret > 1e-6:
                raise RuntimeError(
                    f"ActiveSysIdAnyV3Actor had non-zero EIG/cost regret on {label}/{ep.episode_id}: "
                    f"{res.mean_eig_cost_regret:.6f}"
                )

    # 4. Build sandbox-verified SFT turns and RL prompt pool strictly from H_train
    sft_turns = build_sft_turns_from_episodes(sft_episodes, sandbox=sandbox, seed=int(seeds["sft_seed"]))
    rl_prompts = build_rl_prompt_records(rl_episodes)
    assert_records_free_of_unseen_families(sft_turns)
    assert_records_free_of_unseen_families(
        [{"messages": r["messages"], "family_id": r["family_id"]} for r in rl_prompts]
    )

    # 5. Write compact git-tracked frozen eval/val suites
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_eval_suites: dict[str, Any] = {}
    for sname, eps in (("val_v3r_dev", val_episodes), ("eval_v3r_id", eval_id_episodes)):
        fname = f"{sname}.jsonl"
        raw_bytes = _serialize_jsonl([ep.to_dict() for ep in eps])
        (out_dir / fname).write_bytes(raw_bytes)
        frozen_eval_suites[sname] = {
            "filename": fname,
            "count": len(eps),
            "file_sha256": _sha256_bytes(raw_bytes),
            "episodes_fingerprint": fingerprint_episodes(eps),
            "families": {fam: sum(1 for e in eps if e.family_id == fam) for fam in TRAIN_FAMILY_NAMES},
            "cost_asymmetric_count": sum(
                1 for e in eps if any(c.cost > 1 for c in e.candidate_interventions)
            ),
        }

    # 6. Serialize & hash deterministic training pools (optionally written to train_out_dir)
    sft_bytes = _serialize_jsonl(sft_turns)
    rl_bytes = _serialize_jsonl(rl_prompts)
    if train_out_dir is not None:
        train_out_dir.mkdir(parents=True, exist_ok=True)
        (train_out_dir / "train_v3r_sft.jsonl").write_bytes(sft_bytes)
        (train_out_dir / "train_v3r_rl_pool.jsonl").write_bytes(rl_bytes)

    deterministic_train_pools: dict[str, Any] = {
        "train_v3r_sft": {
            "filename": "train_v3r_sft.jsonl",
            "count": len(sft_turns),
            "file_sha256": _sha256_bytes(sft_bytes),
            "turn_type_counts": {
                tt: sum(1 for r in sft_turns if r["turn_type"] == tt)
                for tt in sorted({str(r["turn_type"]) for r in sft_turns})
            },
            "families": {fam: sum(1 for r in sft_turns if r["family_id"] == fam) for fam in TRAIN_FAMILY_NAMES},
        },
        "train_v3r_rl_pool": {
            "filename": "train_v3r_rl_pool.jsonl",
            "count": len(rl_prompts),
            "file_sha256": _sha256_bytes(rl_bytes),
            "turn_type_counts": {
                tt: sum(1 for r in rl_prompts if r["turn_type"] == tt)
                for tt in sorted({str(r["turn_type"]) for r in rl_prompts})
            },
            "families": {fam: sum(1 for r in rl_prompts if r["family_id"] == fam) for fam in TRAIN_FAMILY_NAMES},
        },
    }

    combined_payload = json.dumps(
        {
            "frozen_eval_suites": frozen_eval_suites,
            "deterministic_train_pools": deterministic_train_pools,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    manifest: dict[str, Any] = {
        "protocol_version": str(cfg["protocol_version"]),
        "registration_date": str(cfg["registration_date"]),
        "is_v3_completion_claim": False,
        "isolation": dict(cfg["isolation"]),
        "train_families": list(TRAIN_FAMILY_NAMES),
        "unseen_eval_families": list(UNSEEN_FAMILY_NAMES),
        "unseen_v3_feasibility_manifest_fp": v3_feas_fp,
        "zero_leakage_audit": {**overlap_report, **split_report},
        "seeds": {k: int(v) for k, v in seeds.items()},
        "experiment_budget_steps": budget,
        "held_out_probes_per_episode": int(data_cfg["held_out_probes_per_episode"]),
        "frozen_eval_suites": frozen_eval_suites,
        "deterministic_train_pools": deterministic_train_pools,
        "manifest_fingerprint": _sha256_bytes(combined_payload),
    }

    manifest_path = out_dir / "freeze_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Fail-closed readback verification
    loaded_splits, loaded_manifest = load_v3r_frozen_splits(manifest_path)
    assert loaded_manifest["manifest_fingerprint"] == manifest["manifest_fingerprint"]
    assert len(loaded_splits["val_v3r_dev"]) == int(counts["val_v3r_dev_episodes"])
    assert len(loaded_splits["eval_v3r_id"]) == int(counts["eval_v3r_id_episodes"])
    if train_out_dir is not None:
        verify_v3r_train_pool_hashes(manifest_path, train_out_dir)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and SHA-256 freeze V3-R Unit 1 datasets.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/protocols/v3_r/unit1.yaml"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/v3_r/unit1"),
    )
    parser.add_argument(
        "--train-out-dir",
        type=Path,
        default=None,
        help="Optional output directory to materialize deterministic train_v3r_sft.jsonl and train_v3r_rl_pool.jsonl.",
    )
    args = parser.parse_args()
    manifest = build_and_freeze_v3r(args.config, args.out_dir, train_out_dir=args.train_out_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
