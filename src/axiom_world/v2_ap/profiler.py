"""Secondary single-GPU systems profiler for Protocol v2-AP Unit 1 (roadmap §8).

Every exported record carries explicit scope tags:
- ``systems_characterization_scope = "secondary_single_gpu_only"``
- ``is_clb_distributed_rl = False``

Measurements characterize single-GPU rollout throughput, peak VRAM, and verifier
latency share; they are never reported as efficacy claims or distributed CLB RL.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

SYSTEMS_SCOPE_LABEL = "secondary_single_gpu_only"


@dataclass(frozen=True)
class StepSystemsRecord:
    """Wall-clock phase breakdown and VRAM telemetry for one RL update step."""

    step: int
    episodes_generated: int
    rollout_tokens_generated: int
    rollout_gen_seconds: float
    verifier_seconds: float
    ref_logprob_seconds: float
    policy_backward_seconds: float
    sft_replay_seconds: float
    total_step_seconds: float
    peak_vram_gb: float
    allocated_vram_gb: float

    @property
    def rollout_tokens_per_s(self) -> float:
        return (
            self.rollout_tokens_generated / self.rollout_gen_seconds
            if self.rollout_gen_seconds > 0.0
            else 0.0
        )

    @property
    def episodes_per_s(self) -> float:
        return (
            self.episodes_generated / self.total_step_seconds
            if self.total_step_seconds > 0.0
            else 0.0
        )

    @property
    def verifier_time_share(self) -> float:
        return (
            self.verifier_seconds / self.total_step_seconds
            if self.total_step_seconds > 0.0
            else 0.0
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["rollout_tokens_per_s"] = round(self.rollout_tokens_per_s, 3)
        payload["episodes_per_s"] = round(self.episodes_per_s, 4)
        payload["verifier_time_share"] = round(self.verifier_time_share, 6)
        return payload


class SingleGpuSystemsProfiler:
    """Aggregates per-step rollout/training systems metrics under roadmap §8 rules."""

    def __init__(self, *, gpu_name: str, backend_label: str = "peft_hf_bf16_unmerged") -> None:
        self._gpu_name = gpu_name
        self._backend_label = backend_label
        self._records: list[StepSystemsRecord] = []

    def record(self, item: StepSystemsRecord) -> None:
        self._records.append(item)

    @property
    def records(self) -> tuple[StepSystemsRecord, ...]:
        return tuple(self._records)

    def summarize(self) -> dict[str, Any]:
        n = len(self._records)
        if n == 0:
            return {
                "systems_characterization_scope": SYSTEMS_SCOPE_LABEL,
                "is_clb_distributed_rl": False,
                "gpu_name": self._gpu_name,
                "backend_label": self._backend_label,
                "steps_profiled": 0,
            }

        total_episodes = sum(r.episodes_generated for r in self._records)
        total_tokens = sum(r.rollout_tokens_generated for r in self._records)
        total_gen_s = sum(r.rollout_gen_seconds for r in self._records)
        total_ver_s = sum(r.verifier_seconds for r in self._records)
        total_ref_s = sum(r.ref_logprob_seconds for r in self._records)
        total_bwd_s = sum(r.policy_backward_seconds for r in self._records)
        total_sft_s = sum(r.sft_replay_seconds for r in self._records)
        total_wall_s = sum(r.total_step_seconds for r in self._records)
        max_peak_vram = max(r.peak_vram_gb for r in self._records)
        mean_alloc_vram = sum(r.allocated_vram_gb for r in self._records) / n

        denom_wall = max(total_wall_s, 1e-9)
        return {
            "systems_characterization_scope": SYSTEMS_SCOPE_LABEL,
            "is_clb_distributed_rl": False,
            "gpu_name": self._gpu_name,
            "backend_label": self._backend_label,
            "steps_profiled": n,
            "total_episodes_generated": total_episodes,
            "total_rollout_tokens": total_tokens,
            "total_wall_gpu_hours": round(total_wall_s / 3600.0, 5),
            "mean_step_seconds": round(total_wall_s / n, 4),
            "rollout_tokens_per_s": round(total_tokens / max(total_gen_s, 1e-9), 3),
            "episodes_per_s": round(total_episodes / denom_wall, 4),
            "phase_time_shares": {
                "rollout_generation": round(total_gen_s / denom_wall, 5),
                "cpu_verifier_scoring": round(total_ver_s / denom_wall, 5),
                "ref_adapter_logprob": round(total_ref_s / denom_wall, 5),
                "policy_backward_step": round(total_bwd_s / denom_wall, 5),
                "sft_replay_step": round(total_sft_s / denom_wall, 5),
            },
            "peak_vram_gb": round(max_peak_vram, 3),
            "mean_allocated_vram_gb": round(mean_alloc_vram, 3),
        }
