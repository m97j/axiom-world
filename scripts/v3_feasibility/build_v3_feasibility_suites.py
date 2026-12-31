"""Deterministically build and SHA-256 freeze Protocol v3 Feasibility Unit 1 suites.

Writes ``data/v3/feasibility_unit1/{diag_in_family,diag_cost_asymmetric,
diag_mechanism_shift,diag_dev_sanity}.jsonl`` and ``freeze_manifest.json``
directly from ``configs/protocols/v3/feasibility_unit1.yaml``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from axiom_world.v3_feasibility.mechanisms import (
    FAMILY_NAMES,
    build_diagnostic_suites,
    fingerprint_episodes,
)
from axiom_world.v3_feasibility.runner import load_frozen_suites


def _sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def build_and_freeze(config_path: Path, out_dir: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    suites_cfg = cfg["suites"]
    counts = suites_cfg["counts"]
    n_fam = len(FAMILY_NAMES)

    for sname in ("diag_in_family", "diag_cost_asymmetric", "diag_mechanism_shift", "diag_dev_sanity"):
        if int(counts[sname]) % n_fam != 0:
            raise ValueError(f"Suite count {sname}={counts[sname]} is not divisible by {n_fam} families")

    suites = build_diagnostic_suites(
        builder_seed=int(suites_cfg["builder_seed"]),
        dev_sanity_seed=int(suites_cfg["dev_sanity_seed"]),
        in_family_per_family=int(counts["diag_in_family"]) // n_fam,
        cost_asym_per_family=int(counts["diag_cost_asymmetric"]) // n_fam,
        shift_per_family=int(counts["diag_mechanism_shift"]) // n_fam,
        dev_per_family=int(counts["diag_dev_sanity"]) // n_fam,
        experiment_budget=int(suites_cfg["experiment_budget_steps"]),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    suite_entries: dict[str, Any] = {}
    for sname, episodes in suites.items():
        fname = f"{sname}.jsonl"
        fpath = out_dir / fname
        content = (
            "\n".join(json.dumps(ep.to_dict(), sort_keys=True) for ep in episodes) + "\n"
        ).encode("utf-8")
        fpath.write_bytes(content)
        suite_entries[sname] = {
            "filename": fname,
            "count": len(episodes),
            "file_sha256": _sha256_bytes(content),
            "episodes_fingerprint": fingerprint_episodes(episodes),
            "families": {
                fam: sum(1 for ep in episodes if ep.family_id == fam) for fam in FAMILY_NAMES
            },
        }

    combined_payload = json.dumps(suite_entries, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    manifest: dict[str, Any] = {
        "protocol_version": str(cfg["protocol_version"]),
        "registration_date": str(cfg["registration_date"]),
        "is_v3_completion_claim": False,
        "isolation": dict(cfg["isolation"]),
        "builder_seed": int(suites_cfg["builder_seed"]),
        "dev_sanity_seed": int(suites_cfg["dev_sanity_seed"]),
        "experiment_budget_steps": int(suites_cfg["experiment_budget_steps"]),
        "held_out_probes_per_episode": int(suites_cfg["held_out_probes_per_episode"]),
        "mechanism_families": list(FAMILY_NAMES),
        "suites": suite_entries,
        "manifest_fingerprint": _sha256_bytes(combined_payload),
    }

    manifest_path = out_dir / "freeze_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Fail-closed readback verification
    loaded_suites, loaded_manifest = load_frozen_suites(manifest_path)
    assert loaded_manifest["manifest_fingerprint"] == manifest["manifest_fingerprint"]
    assert sum(len(v) for v in loaded_suites.values()) == sum(int(counts[k]) for k in counts)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and freeze §13 v3 feasibility suites.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/protocols/v3/feasibility_unit1.yaml"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/v3/feasibility_unit1"),
    )
    args = parser.parse_args()
    manifest = build_and_freeze(args.config, args.out_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
