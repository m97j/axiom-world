"""Leakage-gated prompt pool construction and parent pass-rate curriculum for v2-AP Unit 1.

Enforces two fail-closed invariants from ``docs/protocols/v2/v2_ap_unit1_registration.md`` §3:
1. Family-ID disjointness against ``data/v1/eval_suites/freeze_manifest.json``.
2. Compositional-OOD primitive exclusion: no v2-AP training or validation family
   may combine both ``capacity`` and ``deposit``, preserving ``eval_comp_ood`` as
   genuine compositional out-of-distribution evaluation.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from axiom_world.core.errors import AxiomError
from axiom_world.data.records import EvaluationRecord, Message, Provenance, SFTRecord
from axiom_world.worlds.playworld.oracle import solve
from axiom_world.worlds.playworld.scenario import ScenarioGenerator
from axiom_world.worlds.playworld.spec import Scenario

FORBIDDEN_COMP_OOD_PAIR: frozenset[str] = frozenset({"capacity", "deposit"})

# Diversified training families spanning valid v1 training primitive combinations
# across varied grid sizes without ever combining `capacity` and `deposit`.
TRAIN_AP_FAMILIES: dict[str, tuple[list[str], int]] = {
    "train-ap-fam0": (["movement", "collection", "deposit"], 5),
    "train-ap-fam1": (["movement", "collection", "deposit"], 6),
    "train-ap-fam2": (["movement", "collection", "deposit"], 7),
    "train-ap-fam3": (["movement", "collection", "capacity"], 5),
    "train-ap-fam4": (["movement", "collection", "capacity"], 6),
    "train-ap-fam5": (["movement", "collection", "capacity"], 7),
    "train-ap-fam6": (["movement", "energy_budget", "collection", "deposit"], 6),
    "train-ap-fam7": (["movement", "energy_budget", "collection", "deposit"], 7),
    "train-ap-fam8": (["movement", "collection"], 6),
    "train-ap-fam9": (["movement", "capacity"], 6),
}

VAL_AP_FAMILIES: dict[str, tuple[list[str], int]] = {
    "train-ap-val-fam0": (["movement", "collection", "deposit"], 6),
    "train-ap-val-fam1": (["movement", "collection", "capacity"], 6),
    "train-ap-val-fam2": (["movement", "energy_budget", "collection", "deposit"], 6),
    "train-ap-val-fam3": (["movement", "collection"], 6),
    "train-ap-val-fam4": (["movement", "collection", "deposit"], 7),
}

PROMPT_TEMPLATE = (
    "You control an agent in a grid world.\n"
    "World spec (JSON): {spec}\n"
    "Initial state (JSON): {state}\n"
    "Goal (JSON): {goal}\n"
    "Respond with ONLY a JSON object: "
    '{{"actions": [{{"type": "MOVE|COLLECT|REST|DEPOSIT|WAIT", ...}}], '
    '"final_state": {{"location": "...", "energy": N}}}}'
)


class DifficultyBand(StrEnum):
    TRIVIAL = "trivial"
    EASY_FRONTIER = "easy_frontier"
    CORE_FRONTIER = "core_frontier"
    HARD_ZERO = "hard_zero"


@dataclass(frozen=True)
class CalibratedPrompt:
    """Training prompt annotated with frozen parent empirical pass rate."""

    record_id: str
    family_id: str
    prompt_text: str
    scenario_json: str
    parent_passes: int
    calibration_rollouts: int
    parent_pass_rate: float
    band: DifficultyBand
    oracle_target: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["band"] = self.band.value
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalibratedPrompt:
        return cls(
            record_id=str(data["record_id"]),
            family_id=str(data["family_id"]),
            prompt_text=str(data["prompt_text"]),
            scenario_json=str(data["scenario_json"]),
            parent_passes=int(data["parent_passes"]),
            calibration_rollouts=int(data["calibration_rollouts"]),
            parent_pass_rate=float(data["parent_pass_rate"]),
            band=DifficultyBand(str(data["band"])),
            oracle_target=(
                str(data["oracle_target"]) if data.get("oracle_target") is not None else None
            ),
        )


@dataclass(frozen=True)
class CurriculumStage:
    """One pre-registered stage of the parent-pass-rate curriculum."""

    name: str
    end_fraction: float
    weights: Mapping[DifficultyBand, float]


DEFAULT_CURRICULUM_STAGES: tuple[CurriculumStage, ...] = (
    CurriculumStage(
        name="stage1_stabilize",
        end_fraction=0.35,
        weights={
            DifficultyBand.EASY_FRONTIER: 0.40,
            DifficultyBand.CORE_FRONTIER: 0.55,
            DifficultyBand.HARD_ZERO: 0.05,
            DifficultyBand.TRIVIAL: 0.00,
        },
    ),
    CurriculumStage(
        name="stage2_frontier_push",
        end_fraction=0.75,
        weights={
            DifficultyBand.EASY_FRONTIER: 0.15,
            DifficultyBand.CORE_FRONTIER: 0.65,
            DifficultyBand.HARD_ZERO: 0.20,
            DifficultyBand.TRIVIAL: 0.00,
        },
    ),
    CurriculumStage(
        name="stage3_consolidate",
        end_fraction=1.00,
        weights={
            DifficultyBand.EASY_FRONTIER: 0.10,
            DifficultyBand.CORE_FRONTIER: 0.55,
            DifficultyBand.HARD_ZERO: 0.30,
            DifficultyBand.TRIVIAL: 0.05,
        },
    ),
)


def assert_no_leakage(
    family_specs: Mapping[str, tuple[Sequence[str], int]],
    eval_family_ids: set[str],
    *,
    forbid_pair: frozenset[str] = FORBIDDEN_COMP_OOD_PAIR,
) -> None:
    """Fail closed if any family overlaps frozen eval IDs or leaks comp-OOD primitives."""
    overlap = set(family_specs) & eval_family_ids
    if overlap:
        raise AxiomError(f"Leakage gate failed: family IDs overlap frozen eval: {sorted(overlap)}")
    violating = [
        fam for fam, (prims, _size) in family_specs.items() if forbid_pair.issubset(set(prims))
    ]
    if violating:
        raise AxiomError(
            "Compositional-OOD leakage gate failed: training/validation families "
            f"combine forbidden primitives {sorted(forbid_pair)}: {sorted(violating)}"
        )


def format_scenario_prompt(scenario: Scenario) -> str:
    return PROMPT_TEMPLATE.format(
        spec=scenario.spec.model_dump_json(),
        state=scenario.initial_state.model_dump_json(),
        goal=scenario.goal.model_dump_json(),
    )


def format_oracle_target(scenario: Scenario) -> str | None:
    solution = solve(scenario)
    if not solution.solvable or solution.final_state is None:
        return None
    return json.dumps(
        {
            "actions": [a.model_dump(exclude_none=True) for a in solution.actions],
            "final_state": {
                "location": solution.final_state.location,
                "energy": solution.final_state.energy,
            },
        },
        sort_keys=True,
    )


def assign_difficulty_band(pass_rate: float) -> DifficultyBand:
    """Map empirical parent pass rate in [0, 1] into a pre-registered difficulty band."""
    if not 0.0 <= pass_rate <= 1.0:
        raise ValueError(f"pass_rate must lie in [0, 1], got {pass_rate}.")
    if pass_rate >= 1.0 - 1e-9:
        return DifficultyBand.TRIVIAL
    if pass_rate >= 0.625 - 1e-9:
        return DifficultyBand.EASY_FRONTIER
    if pass_rate > 0.0 + 1e-9:
        return DifficultyBand.CORE_FRONTIER
    return DifficultyBand.HARD_ZERO


def build_diversified_prompt_pool(
    *,
    seed: int = 20261228,
    train_per_family: int = 240,
    val_per_family: int = 60,
    eval_family_ids: set[str] | None = None,
    train_families: Mapping[str, tuple[list[str], int]] = TRAIN_AP_FAMILIES,
    val_families: Mapping[str, tuple[list[str], int]] = VAL_AP_FAMILIES,
) -> tuple[list[EvaluationRecord], list[EvaluationRecord], list[SFTRecord], dict[str, Any]]:
    """Build deterministic BFS-solvable v2-AP train prompts, val prompts, and SFT replay."""
    checked_eval = set(eval_family_ids or ())
    combined = {**train_families, **val_families}
    if set(train_families) & set(val_families):
        raise AxiomError("Train and validation families must be disjoint.")
    assert_no_leakage(combined, checked_eval)

    gen = ScenarioGenerator(seed=seed)
    train_prompts: list[EvaluationRecord] = []
    val_prompts: list[EvaluationRecord] = []
    sft_replay: list[SFTRecord] = []
    unsolvable = 0

    def _populate(
        families: Mapping[str, tuple[list[str], int]],
        target_count: int,
        prompt_out: list[EvaluationRecord],
        collect_sft: bool,
    ) -> None:
        nonlocal unsolvable
        for fam_id, (primitives, size) in families.items():
            # Oversample slightly so solvable count hits target_count deterministically.
            candidates = gen.generate(fam_id, list(primitives), count=int(target_count * 1.4) + 8, size=size)
            kept = 0
            for scenario in candidates:
                if kept >= target_count:
                    break
                target = format_oracle_target(scenario)
                if target is None:
                    unsolvable += 1
                    continue
                prompt_text = format_scenario_prompt(scenario)
                provenance = Provenance(
                    source_type="synthetic",
                    source_id=f"v2-ap-oracle-bfs-seed{seed}",
                )
                prompt_out.append(
                    EvaluationRecord(
                        id=f"ap-prompt-{scenario.scenario_id}",
                        suite="eval_id",
                        scenario=scenario.model_dump(mode="json"),
                        prompt=[Message(role="user", content=prompt_text)],
                        scenario_family_id=fam_id,
                        provenance=provenance,
                    )
                )
                if collect_sft:
                    sft_replay.append(
                        SFTRecord(
                            id=f"ap-sft-{scenario.scenario_id}",
                            messages=[
                                Message(role="user", content=prompt_text),
                                Message(role="assistant", content=target),
                            ],
                            provenance=provenance,
                            scenario_family_id=fam_id,
                            metadata={"grid_size": size},
                        )
                    )
                kept += 1

    _populate(train_families, train_per_family, train_prompts, collect_sft=True)
    _populate(val_families, val_per_family, val_prompts, collect_sft=False)

    summary = {
        "seed": seed,
        "train_prompts": len(train_prompts),
        "val_prompts": len(val_prompts),
        "sft_replay_records": len(sft_replay),
        "unsolvable_skipped": unsolvable,
        "train_families": sorted(train_families),
        "val_families": sorted(val_families),
        "eval_families_checked": sorted(checked_eval),
        "comp_ood_pair_forbidden": sorted(FORBIDDEN_COMP_OOD_PAIR),
    }
    return train_prompts, val_prompts, sft_replay, summary


class CurriculumScheduler:
    """Deterministic 3-stage sampler over parent-pass-rate calibrated prompts."""

    def __init__(
        self,
        prompts: Sequence[CalibratedPrompt],
        *,
        total_updates: int = 200,
        stages: Sequence[CurriculumStage] = DEFAULT_CURRICULUM_STAGES,
        seed: int = 42,
    ) -> None:
        if not prompts:
            raise ValueError("CurriculumScheduler requires at least one calibrated prompt.")
        if total_updates < 1:
            raise ValueError("total_updates must be >= 1.")
        self._total_updates = total_updates
        self._stages = tuple(stages)
        self._rng = random.Random(seed)
        self._by_band: dict[DifficultyBand, list[CalibratedPrompt]] = defaultdict(list)
        for item in prompts:
            self._by_band[item.band].append(item)

    @property
    def band_counts(self) -> dict[str, int]:
        return {band.value: len(self._by_band[band]) for band in DifficultyBand}

    def stage_for_step(self, step: int) -> CurriculumStage:
        progress = max(0.0, min(1.0, step / self._total_updates))
        for stage in self._stages:
            if progress <= stage.end_fraction + 1e-12:
                return stage
        return self._stages[-1]

    def effective_weights(self, step: int) -> dict[DifficultyBand, float]:
        stage = self.stage_for_step(step)
        available = {
            band: float(stage.weights.get(band, 0.0))
            for band in DifficultyBand
            if self._by_band[band]
        }
        total = sum(available.values())
        if total > 0.0:
            return {band: w / total for band, w in available.items() if w > 0.0}
        # Fallback if every weighted band in this stage is empty on a tiny pool:
        # sample uniformly across whichever bands are populated.
        non_empty = [band for band in DifficultyBand if self._by_band[band]]
        return {band: 1.0 / len(non_empty) for band in non_empty}

    def sample_batch(self, step: int, batch_size: int) -> list[CalibratedPrompt]:
        """Sample ``batch_size`` calibrated prompts according to the active stage."""
        weights = self.effective_weights(step)
        bands = list(weights.keys())
        probs = [weights[b] for b in bands]
        selected: list[CalibratedPrompt] = []
        for _ in range(batch_size):
            band = self._rng.choices(bands, weights=probs, k=1)[0]
            pool = self._by_band[band]
            selected.append(self._rng.choice(pool))
        return selected

    def sample_one(self, step: int, *, exclude_ids: set[str] | None = None) -> CalibratedPrompt:
        """Sample a single prompt for dynamic resampling of zero-variance groups."""
        excluded = exclude_ids or set()
        for _ in range(8):
            candidate = self.sample_batch(step, 1)[0]
            if candidate.record_id not in excluded:
                return candidate
        return self.sample_batch(step, 1)[0]
