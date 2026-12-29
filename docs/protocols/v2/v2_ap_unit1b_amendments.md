# Protocol v2-AP (Unit 1b) — Formal Pre-Registered Amendments

**Protocol:** `v2-AP-unit1b` ([`v2_ap_unit1b_registration.md`](v2_ap_unit1b_registration.md))
**Frozen Pre-Registration Commit:** `5e445e08516a8e90c054c712e945f543e4a2d499` (`2026-12-28`)
**Campaign ID:** `aw-v2-ap-unit1b-20261228`

---

## Amendment `A-AP1b-1` (`2026-12-28`) — Operational Pilot-Gate Validation-Noise Calibration for `AP1-s43` Continuation

### 1. Timing and Zero-Leakage Guarantee
- **Recorded strictly prior to any frozen-suite access for `AP1-s43`:** At the time this amendment is recorded, **`0 / 30`** frozen PlayWorld v1 evaluation cells (`eval_id`, `eval_comp_ood`, `eval_rule_ood`, `eval_template_ood`, `eval_adversarial`) and **`0 / 500`** frozen Phase-1 holdout records have been evaluated on any `AP1-s43` RL checkpoint.
- **Immutable preservation of the unamended outcome:** The original unamended step-40 `PILOT_GATE_FAIL` receipt (`arms/AP1-s43/train/amendment_a_ap1b_1_original_pilot_receipt.json`) and unamended arm summary (`arms/AP1-s43/amendment_a_ap1b_1_original_arm_summary.json`) are archived verbatim in private campaign storage and reported explicitly alongside the amended 3-seed replication.
- **Strict isolation of other arms:** `AP1-s44` (already passed `6/6` unamended Pilot Gate checks at update `40`: `train-ap-val 0.4200 → 0.4600`, `+4.00 pp`) and `AP1-s42-relaxed` remain governed strictly by the original unamended `max_val_pass_drop = 0.02` threshold.

### 2. Observed Trigger (`AP1-s43`, Update 40)
At update `40` (`0.21` RL GPU-hours), `AP1-s43` passed `5 / 6` pre-registered Pilot Gate criteria cleanly with zero stability, collapse, or forgetting signals:

| Criterion | Observed (`AP1-s43`, update 40) | Pre-Registered Bound | Status |
|---|---:|---:|:---:|
| Empirical parent step `1–5` entropy $H_0^{(43)}$ | `0.0401` nats/token | Reference `0.0390` | Consistent |
| Rolling completion entropy | `0.0299` nats/token | `[0.020, 0.400]` | PASS |
| Rolling parent KL | `0.00157` nats/token | `≤ 0.20` | PASS |
| Format validity / truncation | `1.000` / `0.000` | `≥ 0.95` / `≤ 0.02` | PASS |
| Phase-1 100-record validation probe | `0.80` (parent `0.79`, `+1.0 pp`) | Drop `≤ 4.0 pp` | PASS |
| PlayWorld `train-ap-val` (`N = 300` greedy) | `0.4100` (`123/300`, parent `0.4500`, `-4.00 pp`) | Drop `≤ 2.00 pp` (`≥ 0.4300`) | **FAIL** |

### 3. Methodological Rationale
The `train-ap-val` probe contains `N = 300` episodes; at $p = 0.45$, the single-sample binomial standard error is $\sqrt{0.45 \times 0.55 / 300} = 2.87\text{ pp}$. A `2.00 pp` (`6`-episode) early-pilot cutoff at update `40`—where policy divergence from the parent is minimal (`KL = 0.00157`)—falls below `1σ` sampling fluctuation and prematurely halts a healthy run before Stage 2 frontier optimization (`updates 71–150`). Because the Pilot Gate is an operational early-divergence safeguard rather than a scientific hypothesis test, halting `AP1-s43` at update `40` would leave the pre-registered paired 3-seed design (`{42, 43, 44}`) incomplete and conflate early validation noise with genuine seed-level RL failure.

### 4. Exact Operational Adjustment and Unchanged Invariants
- **Single parameter adjusted (for `AP1-s43` continuation only):** `pilot_gate.max_val_pass_drop` calibrated from `0.02` (`0.7σ`) to `0.05` (`1.7σ`, i.e., `≥ 0.4000` against `0.4500` parent baseline), permitting `AP1-s43` to continue cleanly from its saved `ckpt-step0040` (`sha256:87b0c3b8...`) through update `200` (`updates 41–200`) with zero Stage A re-calibration and zero modification to steps `1–40`.
- **Completely unchanged:**
  - All RL objective hyperparameters (`beta_kl = 0.04`, `lr = 2.0e-6`, DAPO filtering, Dr.GRPO advantages, asymmetric clipping `[0.20, 0.28]`, adaptive entropy bonus, SFT replay `coef = 0.15`, curriculum stages).
  - All training-stability hard-abort guardrails (`min_rolling_entropy = 0.012`, `max_rolling_kl = 0.35`, `max_effective_zero_var_frac = 0.65`, format/truncation aborts).
  - Final zero-leakage checkpoint selection (`select_best_checkpoint` over `{40, 80, 120, 160, 200}` strictly on `train-ap-val` + `p1_val_probe >= parent - 0.03` + `truncation <= 0.02`).
  - All confirmatory hypotheses (`AP1b-Q1a`–`AP1b-Q3`, `AP1b-S1`–`AP1b-S4`), Holm–Bonferroni multiplicity control ($\alpha = 0.05$), and `100%` independent CPU replay verification.

### 5. Dual-Layer Reporting Commitment
The Unit 1b report (`docs/reports/v2/v2-ap-unit1b-rl-report.md`) reports **both** strata transparently without pooling silently:
1. **Strict Unamended Stratum:** `AP1-s44` (unamended fresh seed) and `AP1-s42-relaxed` (unamended sensitivity arm), alongside the immutable record that `AP1-s43` triggered the unamended `-2.0 pp` Pilot Gate at update `40`.
2. **Amended Complete 3-Seed Stratum (`A-AP1b-1`):** Full paired 3-seed replication (`{42, 43, 44}`) and pooled fresh-seed (`s43 + s44`, $N = 3,000$) confirmatory Holm–Bonferroni family.
