#!/usr/bin/env python
"""Build the leakage-gated Protocol v2-AP Unit 1 PlayWorld prompt and SFT replay pool.

Verifies ``data/v1/eval_suites/freeze_manifest.json`` fail-closed before generation
and enforces both family-ID disjointness and the compositional-OOD primitive
exclusion invariant (zero training/validation families combine ``capacity`` and
``deposit``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from axiom_world.data.bundle import write_jsonl
from axiom_world.v2_ap.curriculum import build_diversified_prompt_pool

EXPECTED_FREEZE_FINGERPRINT = (
    "sha256:3cdcbc30c99e492c45e126cd22feb903219b264f50cbd004ab01b734bd83b3b0"
)


def verify_freeze_manifest(path: Path, expected: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Freeze manifest not found: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    actual = manifest.get("manifest_fingerprint")
    if actual != expected:
        raise RuntimeError(
            f"Freeze manifest fingerprint mismatch: expected {expected}, got {actual}."
        )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--train-per-family", type=int, default=240)
    parser.add_argument("--val-per-family", type=int, default=60)
    parser.add_argument(
        "--eval-freeze-manifest",
        type=Path,
        default=Path("data/v1/eval_suites/freeze_manifest.json"),
    )
    parser.add_argument("--expected-fingerprint", default=EXPECTED_FREEZE_FINGERPRINT)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    manifest = verify_freeze_manifest(args.eval_freeze_manifest, args.expected_fingerprint)
    eval_family_ids = set(manifest["eval_family_ids"])

    train_prompts, val_prompts, sft_replay, summary = build_diversified_prompt_pool(
        seed=args.seed,
        train_per_family=args.train_per_family,
        val_per_family=args.val_per_family,
        eval_family_ids=eval_family_ids,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_fp = write_jsonl(args.output_dir / "v2_ap_train_prompts.jsonl", train_prompts)
    val_fp = write_jsonl(args.output_dir / "v2_ap_val_prompts.jsonl", val_prompts)
    sft_fp = write_jsonl(args.output_dir / "v2_ap_sft_replay.jsonl", sft_replay)

    pool_manifest = {
        **summary,
        "eval_freeze_manifest_fingerprint": args.expected_fingerprint,
        "train_prompts_fingerprint": train_fp,
        "val_prompts_fingerprint": val_fp,
        "sft_replay_fingerprint": sft_fp,
    }
    (args.output_dir / "pool_manifest.json").write_text(
        json.dumps(pool_manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(pool_manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
