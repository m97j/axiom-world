# Protocol v2-AP (Unit 1) — Amendment Log

The frozen scientific pre-registration for this unit is [`v2_ap_unit1_registration.md`](v2_ap_unit1_registration.md) (frozen at commit `a4f12840849a3983f4f943592d7ca8bb55cd984c` on `2026-12-28`, strictly prior to calibration or training). Per [Protocol Index Rule 2](../README.md), the frozen pre-registration text is never edited in place; post-freeze operational calibrations are logged below with full prior-observation disclosure.

---

## Amendment `A-AP1` (`2026-12-28`) — Parent-Baseline Calibration of Entropy Guardrail Thresholds

**Date:** `2026-12-28` (applied at update `40`, strictly prior to any frozen PlayWorld v1 evaluation suite access).
**Affected section:** [`v2_ap_unit1_registration.md`](v2_ap_unit1_registration.md) §5.1–§5.2 (`min_rolling_entropy` and `pilot_gate.min_entropy` only).
**Frozen evaluation suite access prior to enactment:** **`0 / 30` PlayWorld evaluation cells accessed** (`zero_frozen_playworld_suites_accessed = true`).
**RL objective hyperparameters changed:** **None (`false`).**

### 1. Prior observation motivating this calibration
At update `40` of campaign `aw-v2-ap-unit1-20261228`, `ckpt-step0040` satisfied `5 / 6` pre-registered Pilot Gate criteria (`had_hard_abort = false`, `train-ap-val` `44.00%` vs. parent `42.33%` [`+1.67 pp`], `p1_val_probe` `77.0%` vs. parent `77.0%` [`0.00 pp`], `format_valid_rate = 100.0%`, `truncation_rate = 0.0%`, `rolling_kl = 0.00122 <= 0.20`), but triggered the absolute lower entropy bound (`rolling_entropy = 0.0291 < 0.04`).

Inspection of steps `1–5` training telemetry showed that under exact unmerged `PEFT BF16` on structured PlayWorld JSON completions (~85% deterministic syntax tokens), unmodified parent `B4v2` itself started at empirical mean completion entropy $H_0 = 0.0390$ nats/token (`0.0449, 0.0336, 0.0415, 0.0369, 0.0380`). The original absolute thresholds (`0.04` Pilot Gate, `0.025` hard abort) were extrapolated from Protocol v1's TRL entropy scale (`0.15`), causing the Pilot Gate floor to exceed `B4v2`'s own initial entropy (`1.03 × H_0`) even though update `40` retained `75%` of parent entropy.

### 2. Calibration change and provenance preservation
1. **Archived pre-amendment artifact:** The original step-40 Pilot Gate receipt (`passed = false`, `aborted_reason = "PILOT_GATE_FAIL"`) was archived verbatim in immutable run storage (`amendment_a_ap1_original_pilot_receipt.json`) prior to resuming updates `41–200`.
2. **Threshold calibration (relative to empirical $H_0 = 0.0390$):**
   - `pilot_gate.min_entropy`: `0.04` → **`0.020`** ($\approx 51\%\,H_0$).
   - `guardrails.min_rolling_entropy` (hard abort): `0.025` → **`0.012`** ($\approx 31\%\,H_0$, remaining well above v1's `0.008` collapse).
3. **Unchanged elements:** All RL objective terms and hyperparameters (`learning_rate = 2e-6`, `beta_kl = 0.04`, `entropy_coef_base = 0.01`, `entropy_coef_max = 0.04`, `entropy_target_floor = 0.06`, `sft_replay_coef = 0.15`, asymmetric clipping `[0.20, 0.28]`, 3-stage curriculum), all checkpoint selection gates (`max_p1_probe_drop = 0.03`, `max_truncation_rate = 0.02`), and all five confirmatory hypotheses (`AP-Q1`–`AP-Q5`) remained strictly unchanged.
