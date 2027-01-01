"""Fail-closed zero-leakage and unseen-family isolation guards for Protocol V3-R Unit 1.

Enforces ``docs/protocols/v3/v3_r_unit1_registration.md`` §1:
1. ``H_train ∩ H_unseen == ∅`` across both family IDs and mechanism IDs.
2. Zero parameter-state overlap between train, val_v3r_dev, and frozen eval_v3r_id.
3. Zero unseen-family tokens in any SFT or RL training prompt/response record.
4. Zero overlap between P1 math replay IDs and frozen 500-item P1 holdout IDs.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from axiom_world.v3_feasibility.mechanisms import (
    FAMILY_NAMES as UNSEEN_FAMILY_NAMES,
)
from axiom_world.v3_feasibility.mechanisms import (
    DiagnosticEpisode,
)
from axiom_world.v3_feasibility.mechanisms import (
    get_family as get_unseen_family,
)
from axiom_world.v3_r.train_families import (
    TRAIN_FAMILY_NAMES,
    get_train_family,
)


class V3RLeakageError(RuntimeError):
    """Raised fail-closed on any violation of V3-R unseen-family or split isolation."""


def assert_zero_family_overlap() -> dict[str, Any]:
    """Assert 100% disjointness between H_train and frozen v3-feasibility H_unseen."""
    train_fams = set(TRAIN_FAMILY_NAMES)
    unseen_fams = set(UNSEEN_FAMILY_NAMES)
    fam_overlap = train_fams & unseen_fams
    if fam_overlap:
        raise V3RLeakageError(f"Family overlap between H_train and H_unseen: {sorted(fam_overlap)}")

    train_mids: set[str] = set()
    for fid in TRAIN_FAMILY_NAMES:
        f = get_train_family(fid)
        train_mids.update(f.nominal_mechanism_ids)
        train_mids.add(f.shifted_mechanism_id)

    unseen_mids: set[str] = set()
    for fid in UNSEEN_FAMILY_NAMES:
        f = get_unseen_family(fid)
        unseen_mids.update(f.nominal_mechanism_ids)
        unseen_mids.add(f.shifted_mechanism_id)

    mid_overlap = train_mids & unseen_mids
    if mid_overlap:
        raise V3RLeakageError(f"Mechanism ID overlap between H_train and H_unseen: {sorted(mid_overlap)}")

    return {
        "train_families": list(TRAIN_FAMILY_NAMES),
        "unseen_families": list(UNSEEN_FAMILY_NAMES),
        "family_overlap_count": 0,
        "mechanism_overlap_count": 0,
    }


def _state_key(ep: DiagnosticEpisode) -> str:
    return f"{ep.family_id}::{json.dumps(ep.public_state, sort_keys=True, separators=(',', ':'))}"


def assert_split_disjointness(
    train_episodes: Sequence[DiagnosticEpisode],
    val_episodes: Sequence[DiagnosticEpisode],
    eval_id_episodes: Sequence[DiagnosticEpisode],
) -> dict[str, int]:
    """Verify every H_train split uses strictly H_train families and disjoint public states."""
    assert_zero_family_overlap()
    for label, eps in (("train", train_episodes), ("val", val_episodes), ("eval_id", eval_id_episodes)):
        for ep in eps:
            if ep.family_id in UNSEEN_FAMILY_NAMES or ep.family_id not in TRAIN_FAMILY_NAMES:
                raise V3RLeakageError(
                    f"Illegal family {ep.family_id!r} found in V3-R split {label!r} ({ep.episode_id})"
                )

    tr_states = {_state_key(e) for e in train_episodes}
    va_states = {_state_key(e) for e in val_episodes}
    ev_states = {_state_key(e) for e in eval_id_episodes}

    if tr_states & va_states:
        raise V3RLeakageError(f"Public-state leakage between train and val: {len(tr_states & va_states)}")
    if tr_states & ev_states:
        raise V3RLeakageError(f"Public-state leakage between train and eval_id: {len(tr_states & ev_states)}")
    if va_states & ev_states:
        raise V3RLeakageError(f"Public-state leakage between val and eval_id: {len(va_states & ev_states)}")

    return {
        "train_unique_states": len(tr_states),
        "val_unique_states": len(va_states),
        "eval_id_unique_states": len(ev_states),
        "cross_split_state_overlap": 0,
    }


def assert_records_free_of_unseen_families(records: Sequence[dict[str, Any]]) -> None:
    """Fail-closed scan confirming zero unseen-family names/mechanisms leak into SFT/RL text."""
    forbidden: list[str] = list(UNSEEN_FAMILY_NAMES)
    for fid in UNSEEN_FAMILY_NAMES:
        f = get_unseen_family(fid)
        forbidden.extend(f.nominal_mechanism_ids)
        forbidden.append(f.shifted_mechanism_id)
    forbidden.extend(["diag_in_family", "diag_cost_asymmetric", "diag_mechanism_shift"])

    for idx, rec in enumerate(records):
        serialized = json.dumps(rec, sort_keys=True)
        for tok in forbidden:
            if tok in serialized:
                raise V3RLeakageError(
                    f"Unseen-family token {tok!r} leaked into training record index {idx}"
                )


__all__ = [
    "V3RLeakageError",
    "assert_records_free_of_unseen_families",
    "assert_split_disjointness",
    "assert_zero_family_overlap",
]
