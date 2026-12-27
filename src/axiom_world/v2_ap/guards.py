"""Pre-registered divergence/collapse guardrails, pilot gate, and checkpoint selection.

Implements every quantitative stop rule from ``docs/protocols/v2/v2_ap_unit1_registration.md`` §5.
All thresholds are checked deterministically on CPU with zero frozen-suite access.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class StepTelemetry:
    """Per-optimizer-step training diagnostics logged for guardrail monitoring."""

    step: int
    total_loss: float
    grad_norm: float
    policy_entropy: float
    kl_to_parent: float
    raw_zero_var_frac: float
    effective_zero_var_frac: float
    format_valid_rate: float
    truncation_rate: float
    train_pass_rate: float
    sft_replay_loss: float | None = None

    @property
    def is_finite(self) -> bool:
        values = [
            self.total_loss,
            self.grad_norm,
            self.policy_entropy,
            self.kl_to_parent,
        ]
        if self.sft_replay_loss is not None:
            values.append(self.sft_replay_loss)
        return all(math.isfinite(v) for v in values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GuardrailConfig:
    """Exact pre-registered abort thresholds (v2-AP Unit 1 §5.1)."""

    rolling_window: int = 20
    warmup_updates: int = 10
    max_consecutive_non_finite: int = 3
    min_rolling_entropy: float = 0.025
    entropy_abort_consecutive: int = 20
    max_rolling_kl: float = 0.35
    kl_abort_consecutive: int = 15
    max_effective_zero_var_frac: float = 0.65
    starvation_abort_consecutive: int = 30
    min_format_valid_rate: float = 0.85
    max_truncation_rate: float = 0.10
    format_abort_consecutive: int = 15


@dataclass(frozen=True)
class GuardrailDecision:
    should_abort: bool
    reason_code: str | None
    message: str
    rolling_snapshot: dict[str, float]


class GuardrailMonitor:
    """Stateful rolling-window monitor enforcing pre-registered RL stop rules."""

    def __init__(self, config: GuardrailConfig | None = None) -> None:
        self._cfg = config or GuardrailConfig()
        w = self._cfg.rolling_window
        self._entropy: deque[float] = deque(maxlen=w)
        self._kl: deque[float] = deque(maxlen=w)
        self._eff_zero_var: deque[float] = deque(maxlen=w)
        self._format_valid: deque[float] = deque(maxlen=w)
        self._truncation: deque[float] = deque(maxlen=w)

        self._non_finite_streak = 0
        self._entropy_low_streak = 0
        self._kl_high_streak = 0
        self._starvation_streak = 0
        self._format_bad_streak = 0

    def _mean(self, buf: deque[float]) -> float:
        return sum(buf) / len(buf) if buf else 0.0

    def snapshot(self) -> dict[str, float]:
        return {
            "rolling_entropy": round(self._mean(self._entropy), 6),
            "rolling_kl": round(self._mean(self._kl), 6),
            "rolling_effective_zero_var_frac": round(self._mean(self._eff_zero_var), 6),
            "rolling_format_valid_rate": round(self._mean(self._format_valid), 6),
            "rolling_truncation_rate": round(self._mean(self._truncation), 6),
        }

    def update(self, telemetry: StepTelemetry) -> GuardrailDecision:
        """Record one optimizer step and return whether a hard abort triggered."""
        if not telemetry.is_finite:
            self._non_finite_streak += 1
            hit = self._non_finite_streak >= self._cfg.max_consecutive_non_finite
            return GuardrailDecision(
                should_abort=hit,
                reason_code="NON_FINITE_ABORT" if hit else None,
                message=(
                    f"Reached {self._non_finite_streak} consecutive non-finite steps "
                    f"at step {telemetry.step}."
                    if hit
                    else "Non-finite step recorded (below abort threshold)."
                ),
                rolling_snapshot=self.snapshot(),
            )

        self._non_finite_streak = 0
        self._entropy.append(telemetry.policy_entropy)
        self._kl.append(telemetry.kl_to_parent)
        self._eff_zero_var.append(telemetry.effective_zero_var_frac)
        self._format_valid.append(telemetry.format_valid_rate)
        self._truncation.append(telemetry.truncation_rate)

        snap = self.snapshot()
        if telemetry.step <= self._cfg.warmup_updates:
            return GuardrailDecision(False, None, "warmup", snap)

        self._entropy_low_streak = (
            self._entropy_low_streak + 1
            if snap["rolling_entropy"] < self._cfg.min_rolling_entropy
            else 0
        )
        self._kl_high_streak = (
            self._kl_high_streak + 1 if snap["rolling_kl"] > self._cfg.max_rolling_kl else 0
        )
        self._starvation_streak = (
            self._starvation_streak + 1
            if snap["rolling_effective_zero_var_frac"] > self._cfg.max_effective_zero_var_frac
            else 0
        )
        format_bad = (
            snap["rolling_format_valid_rate"] < self._cfg.min_format_valid_rate
            or snap["rolling_truncation_rate"] > self._cfg.max_truncation_rate
        )
        self._format_bad_streak = self._format_bad_streak + 1 if format_bad else 0

        checks: list[tuple[bool, str, str]] = [
            (
                self._entropy_low_streak >= self._cfg.entropy_abort_consecutive,
                "ENTROPY_COLLAPSE_ABORT",
                f"Rolling entropy {snap['rolling_entropy']:.4f} < "
                f"{self._cfg.min_rolling_entropy} for {self._entropy_low_streak} updates.",
            ),
            (
                self._kl_high_streak >= self._cfg.kl_abort_consecutive,
                "KL_DIVERGENCE_ABORT",
                f"Rolling KL {snap['rolling_kl']:.4f} > {self._cfg.max_rolling_kl} "
                f"for {self._kl_high_streak} updates.",
            ),
            (
                self._starvation_streak >= self._cfg.starvation_abort_consecutive,
                "STARVATION_ABORT",
                f"Rolling effective zero-var fraction "
                f"{snap['rolling_effective_zero_var_frac']:.4f} > "
                f"{self._cfg.max_effective_zero_var_frac} for {self._starvation_streak} updates.",
            ),
            (
                self._format_bad_streak >= self._cfg.format_abort_consecutive,
                "FORMAT_COLLAPSE_ABORT",
                f"Format/truncation guardrail breached "
                f"(format={snap['rolling_format_valid_rate']:.4f}, "
                f"trunc={snap['rolling_truncation_rate']:.4f}) "
                f"for {self._format_bad_streak} updates.",
            ),
        ]
        for triggered, code, msg in checks:
            if triggered:
                return GuardrailDecision(True, code, msg, snap)
        return GuardrailDecision(False, None, "ok", snap)


@dataclass(frozen=True)
class PilotGateResult:
    passed: bool
    failed_checks: tuple[str, ...]
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "failed_checks": list(self.failed_checks),
            "metrics": dict(self.metrics),
        }


def evaluate_pilot_gate(
    *,
    had_hard_abort: bool,
    pilot_val_pass_rate: float,
    parent_val_pass_rate: float,
    rolling_entropy: float,
    rolling_kl: float,
    format_valid_rate: float,
    truncation_rate: float,
    pilot_p1_probe_acc: float,
    parent_p1_probe_acc: float,
    max_val_pass_drop: float = 0.02,
    min_entropy: float = 0.04,
    max_entropy: float = 0.40,
    max_kl: float = 0.20,
    min_format_valid_rate: float = 0.95,
    max_truncation_rate: float = 0.02,
    max_p1_probe_drop: float = 0.04,
) -> PilotGateResult:
    """Evaluate all six pre-registered Pilot Gate checks at update 40."""
    failures: list[str] = []
    if had_hard_abort:
        failures.append("hard_abort_triggered")
    if pilot_val_pass_rate < parent_val_pass_rate - max_val_pass_drop - 1e-12:
        failures.append(
            f"val_pass_drop({pilot_val_pass_rate:.4f} < {parent_val_pass_rate - max_val_pass_drop:.4f})"
        )
    if not (min_entropy <= rolling_entropy <= max_entropy):
        failures.append(f"entropy_out_of_band({rolling_entropy:.4f} not in [{min_entropy}, {max_entropy}])")
    if rolling_kl > max_kl + 1e-12:
        failures.append(f"kl_exceeded({rolling_kl:.4f} > {max_kl})")
    if format_valid_rate < min_format_valid_rate - 1e-12:
        failures.append(f"format_valid_low({format_valid_rate:.4f} < {min_format_valid_rate})")
    if truncation_rate > max_truncation_rate + 1e-12:
        failures.append(f"truncation_high({truncation_rate:.4f} > {max_truncation_rate})")
    if pilot_p1_probe_acc < parent_p1_probe_acc - max_p1_probe_drop - 1e-12:
        failures.append(
            f"p1_probe_drop({pilot_p1_probe_acc:.4f} < {parent_p1_probe_acc - max_p1_probe_drop:.4f})"
        )

    return PilotGateResult(
        passed=len(failures) == 0,
        failed_checks=tuple(failures),
        metrics={
            "pilot_val_pass_rate": pilot_val_pass_rate,
            "parent_val_pass_rate": parent_val_pass_rate,
            "rolling_entropy": rolling_entropy,
            "rolling_kl": rolling_kl,
            "format_valid_rate": format_valid_rate,
            "truncation_rate": truncation_rate,
            "pilot_p1_probe_acc": pilot_p1_probe_acc,
            "parent_p1_probe_acc": parent_p1_probe_acc,
        },
    )


@dataclass(frozen=True)
class CheckpointCandidate:
    """Validation metrics for one saved checkpoint (zero frozen-suite metrics)."""

    checkpoint_id: str
    update_step: int
    val_pass_rate: float
    p1_probe_acc: float
    truncation_rate: float
    adapter_sha256: str = ""


def select_best_checkpoint(
    candidates: Sequence[CheckpointCandidate],
    *,
    parent_p1_probe_acc: float,
    max_p1_probe_drop: float = 0.03,
    max_truncation_rate: float = 0.02,
) -> CheckpointCandidate | None:
    """Select highest ``val_pass_rate`` checkpoint meeting retention & termination gates."""
    eligible = [
        c
        for c in candidates
        if (
            c.p1_probe_acc >= parent_p1_probe_acc - max_p1_probe_drop - 1e-12
            and c.truncation_rate <= max_truncation_rate + 1e-12
        )
    ]
    if not eligible:
        return None
    # Tie-break deterministically by higher p1_probe_acc, then earlier update_step.
    return max(eligible, key=lambda c: (c.val_pass_rate, c.p1_probe_acc, -c.update_step))
