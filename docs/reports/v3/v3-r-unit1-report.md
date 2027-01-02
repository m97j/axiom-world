# Protocol V3-R (Unit 1) Report — Post-Training for Unseen-Family Executable Hypothesis Synthesis and Falsification-Driven Revision

**Date:** `2027-01-02`
**Protocol:** `v3-r-unit1` ([Design Note](../../protocols/v3/v3_r_unit1_design_note.md) · [Pre-Registration](../../protocols/v3/v3_r_unit1_registration.md) · [Amendment `A-V3R1-1`](../../protocols/v3/v3_r_unit1_amendments.md) · [Config](../../../configs/protocols/v3_r/unit1.yaml))
**Frozen Pre-Registration Anchor:** `688c9dd93f488f55c699e7e019beef6ff237d610` (`data/v3_r/unit1/freeze_manifest.json` `sha256:69b80212f82ec9606e40149d3c476e19d6d2412a34a6c6abed202e4b77b1c7dc`; untouched unseen manifest `data/v3/feasibility_unit1/freeze_manifest.json` `sha256:bbf3bbca7442174661c7cfe8c2b7c9aca417ea1d0fc9c57ca5096d2976273a1d`)
**Hardware:** Single `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`96 GB`, unmerged `PEFT BF16`, `merge_adapter = false`)
**Verification:** `1,800 / 1,800` frozen evaluation episodes independently replayed on CPU (`all_replays_exact_match = true`, `0` mismatches, `0` sandbox escapes) + `1,500` frozen Phase-1 math holdout checks

> **Scope, non-novelty, and isolation boundary:** This report evaluates whether dedicated post-training (`SFT` alone vs. `SFT` followed by exact-verifier/EIG online RL) conducted exclusively on six disjoint training-only transition families ($\mathcal{H}_{\text{train}}$) transfers zero-shot to four completely unseen frozen mechanism families ($\mathcal{H}_{\text{unseen}}$ = `v3-feasibility-unit1`). It makes **no claim of algorithmic novelty** and **is not a claim of Protocol v3 completion** (`is_v3_completion_claim = false`, `outside_v2_clb_scope = true`, `modifies_playworld_v1 = false`, `modifies_v2_clb = false`, `modifies_v3_feasibility_frozen_suites = false`, `is_clb_distributed_rl = false`). Positive, null, and falsified findings are reported in full.

---

## 1. Executive Summary

Evaluating three causal post-training arms on identical `Qwen/Qwen3-8B` base weights (`enable_thinking = False`, unmerged `PEFT BF16`) — `V3R-Base`, `V3R-SFT`, and `V3R-RL` — alongside non-privileged `random_experiment` and exact Bayesian `active_sysid_eig` across four cryptographically frozen axes (`eval_v3r_id` $N=120$, zero-shot unseen `eval_v3_unseen_family` $N=180$, unseen `eval_v3_mechanism_shift` $N=60$, and `P1` general math $N=500$; `1,800 / 1,800` episodes `100%` CPU replay matched) reveals a **sharp skill dissociation between zero-shot experimental design and unseen-family program synthesis**:

1. **Complete in-family mastery (`V3R-Q3` confirmed, $p_{\text{Holm}} = 0.0006$):** On frozen `eval_v3r_id` ($N = 120$, unseen parameter states from $\mathcal{H}_{\text{train}}$), both `V3R-SFT` and `V3R-RL` lifted held-out accuracy from `61.94%` (`V3R-Base`, `surv_ge1 = 52.5%`, EIG/cost regret `0.1647`) to **`100.00%`** (**`+38.06 pp`**, `95% CI [+30.28, +46.11] pp`, `surv_ge1 = 100.0%`, `brier = 0.0000`, `eig_cost_regret = 0.0000`, `truncation = 0.0%`, `0` sandbox-blocked AST proposals).
2. **Decisive zero-shot reversal of the `V3D-Q2` experimental-design null (`V3R-Q2b` confirmed, $p_{\text{Holm}} = 0.0006$):** On `eval_v3_unseen_family` ($N = 180$, **zero** training or tuning contact), where `V3R-Base` previously failed to beat `random_experiment` (`0.2716` vs. `0.3218`, $p_{\text{Holm}} = 0.0639$), **`V3R-RL` cut mean cost-normalized EIG regret by `51.3%` relative to random (`0.1568` vs. `0.3218`, $\Delta = -0.1650$, `95% CI [-0.2157, -0.1143]`, $p_{\text{Holm}} = 0.0006$)** and by `42.3%` relative to `V3R-Base`. `V3R-SFT` already captured most of this experimental-design transfer (`0.1800`, $\Delta = -0.0916$ vs. Base, $p_{\text{raw}} = 0.0001$), with `V3R-RL` pushing regret lower on three of four unseen families (`order_sensitive_automaton` `0.111 → 0.007`, `threshold_vs_linear_gate` `0.207 → 0.111`, `diag_cost_asymmetric` `0.250 → 0.134`).
3. **Sharp unseen-family generalization limit on hypothesis-synthesis accuracy (`V3R-Q1` and `V3R-Q2a` falsified / n.s.):** Despite `100.0%` in-family mastery, **`V3R-SFT` yielded zero unseen-family accuracy transfer** (`49.17%` vs. `V3R-Base` `49.07%`, $\Delta = +0.09\text{ pp}$, $p_{\text{raw}} = 0.9648$). **`V3R-RL` raised unseen-family accuracy to `53.43%` (`+4.35 pp` vs. Base, `95% CI [-1.85, +10.56] pp`, $p_{\text{Holm}} = 0.3338$; `+4.26 pp` vs. SFT, `95% CI [-0.46, +9.17] pp`, $p_{\text{Holm}} = 0.2922$)**, falling short of statistical significance under Holm correction. Per-family diagnostics reveal why: `V3R-RL` improved three of four unseen families (`causal_switch_circuit` `65.6% → 73.3%`, `conservation_vs_decay_flow` `57.0% → 64.4%`, `threshold_vs_linear_gate` `47.0% → 49.6%`) but stagnated on `order_sensitive_automaton` (`26.7% → 26.3%`), while incurring an OOD verbosity/truncation spike (`23.3%` unseen truncation vs. `0.0%` ID; mean unseen completion tokens `+75%`, `955 → 1,675`) and `29` safely blocked AST proposals on `causal_switch_circuit` (`0` escapes).
4. **Mechanism-shift calibration and general math retention preserved (`V3R-Q4` & `V3R-Q5` non-inferiority preserved):** On `diag_mechanism_shift` ($N = 60$), `V3R-RL` preserved calibration within the pre-registered non-inferiority boundary (`Brier 0.2389` vs. `V3R-Base` `0.2191`, $\Delta = +0.0198 \le +0.05$, $p_{\text{Holm}} = 0.3338$; `overconfident_wrong = 1.11% <= 5.0%`), with `V3R-SFT` maintaining `0.00%` overconfident errors (`Brier 0.2260`). On `P1` GSM8K/MATH ($N = 500$), both `V3R-SFT` (`79.6%`) and `V3R-RL` (`80.4%`, $\Delta = +29.2\text{ pp}$ vs. `V3R-Base` `51.2%`, $p_{\text{Holm}} = 0.0006$; `+0.8 pp` vs. SFT) preserved general mathematical reasoning with zero forgetting *(see §4.4 for base-model `####` answer-format disclosure)*.

---

## 2. Training, Selection, Guardrails, and Pre-Execution Verification

All training and checkpoint selection touched strictly $\mathcal{H}_{\text{train}}$ (`train_v3r_sft` `1,020` sandbox-verified turns + `180` disjoint `P1` math replay; `train_v3r_rl_pool` `600` prompts; `val_v3r_dev` `60` episodes + `100`-item disjoint `P1` probe). Zero episodes from `eval_v3r_id`, `eval_v3_unseen_family`, `eval_v3_mechanism_shift`, or the `500`-item `P1` holdout were accessed prior to final locked evaluation.

- **Pre-execution harness fix ([`Amendment A-V3R1-1`](../../protocols/v3/v3_r_unit1_amendments.md)):** Before episode 1 (`0 / 120` ID, `0 / 240` unseen, `0 / 500` P1 touched), removed extraneous `temperature` and `top_p` kwargs passed to `ExecutableHypothesisLLMActor` (which is internally fixed greedy) in `scripts/v3_r/run_v3r_unit1_pipeline.py`. Zero prompts, datasets, rewards, hyperparameters, or hypotheses changed.
- **Arm 1 (`V3R-SFT`, `13.1 min`, `150` optimizer steps):** Both epochs achieved `100.0%` `val_v3r_dev` accuracy (`brier = 0.0`, `eig_cost_regret = 0.0`, `surv_ge1 = 100.0%`, `0` security violations). Pre-registered selection sealed **`checkpoint_epoch_2`** (`adapter_model.safetensors` `sha256:189f972c...`, `parse_valid = 100.0%`, `truncation = 0.0%`, `p1_probe = 81.0%` vs. `V3R-Base` `val_v3r_dev 66.11%` / `p1_probe 49.0%`).
- **Arm 2 (`V3R-RL`, Step-40 Pilot Gate + Positive-Saturation `STARVATION_ABORT` at Step 178):**
  - Initialized from sealed `V3R-SFT` under dual unmerged PEFT adapters (`policy` trainable, `ref` frozen, `beta_kl = 0.015`, DAPO zero-variance filtering + Dr.GRPO centered advantages + Schulman k3 KL + adaptive entropy + `15%` SFT/P1 replay).
  - **Step-40 Pilot Gate (`31.0 min`):** Passed all checks (`passed = true`, `failed_checks = []`) with `val_v3r_dev = 100.0%`, `p1_probe = 83.0%` (`+2.0 pp` over SFT), `rolling_KL = 0.0222`, `rolling_entropy = 0.0259` (`H_0 = 0.0311`), `parse_valid = 100.0%`, `truncation = 0.0%`, `security_violations = 0`.
  - **Updates `41–178` (`2.57 h`):** Pre-registered `GuardrailMonitor` triggered **`STARVATION_ABORT` at update `178 / 200`** due to **positive reward-ceiling saturation** rather than collapse: over the final `30` updates, mean reward reached **`0.9481`** with `100.0%` format validity, `0.0%` truncation, tight `KL_to_SFT = 0.0123`, and stable `policy_entropy = 0.0279` (`H_0 = 0.0289`), leaving fewer than `35%` of groups with `reward_std >= 0.02` (`1.17 / 4` active groups/step).
  - **Checkpoint selection (`steps 80, 120, 160`):** All three candidates hit `100.0%` `val_v3r_dev` accuracy (`brier = 0.0`, `regret = 0.0`, `truncation = 0.0%`, `p1_probe = 80.0%–81.0%`). Pre-registered tie-breaking sealed **`checkpoint_step_160`** (`adapter_model.safetensors` `sha256:7a2f8285...`).
- **Mandatory pre-eval serving parity gates (`val_v3r_dev`, $n = 20$, `merge_adapter = false`):** Both `V3R-SFT` and `V3R-RL` passed `100%` (`parse_valid = 1.00`, `truncation = 0.00`, `security_violations = 0`, `all_replays_exact_match = true`) before any frozen evaluation episode was accessed.

---

## 3. Primary Results Across All Four Frozen Axes

### 3.1 Summary across all four frozen axes ($1,800$ episodes + $1,500$ `P1` items, `100%` local CPU replay matched)

| Arm / Reference | Axis 1: `eval_v3r_id` ($120$)<br>Acc · Brier · Regret | Axis 2: `eval_v3_unseen_family` ($180$)<br>Acc · Brier · Regret · Cost | Axis 3: `eval_v3_mechanism_shift` ($60$)<br>Acc\* · Brier · Overconf Wrong | Axis 4: `P1` ($500$)<br>Exact Match | Replay Match |
| :--- | :---: | :---: | :---: | ---: | ---: |
| `active_sysid_eig` *(non-priv Bayesian)* | `100.0%` · `0.000` · `0.000` | `100.0%` · `0.000` · `0.000` · `3.12` | `5.0%` · `0.088` · `0.00%` | — | `360/360` |
| `random_experiment` | `98.1%` · `0.009` · `0.247` | `95.7%` · `0.023` · `0.322` · `3.97` | `4.4%` · `0.108` · `2.22%` | — | `360/360` |
| **Arm 0: `V3R-Base`** (`Qwen3-8B`) | `61.9%` · `0.102` · `0.165` | `49.1%` · **`0.109`** · `0.272` · `3.43` | `59.4%`\* · **`0.219`** · **`0.00%`** | `51.2%` | `360/360` |
| **Arm 1: `V3R-SFT`** (`H_train` SFT + `P1`) | **`100.0%`** · **`0.000`** · **`0.000`** | `49.2%` · `0.115` · `0.180` · **`3.18`** | `60.8%`\* · `0.226` · **`0.00%`** | `79.6%` | `360/360` |
| **Arm 2: `V3R-RL`** (`SFT` + DAPO/Dr.GRPO) | **`100.0%`** · **`0.000`** · **`0.000`** | **`53.4%`** · `0.123` · **`0.157`** · `3.20` | `54.4%`\* · `0.239` · `1.11%` | **`80.4%`** | `360/360` |

*\*See §4.3 for transparent family-level shift audit excluding the `order_sensitive_automaton` deterministic median-fallback coincidence.*

### 3.2 Unseen-family disaggregated suites (`diag_in_family` $N=120$ vs. `diag_cost_asymmetric` $N=60$)

| Arm | `diag_in_family` ($120$)<br>Acc · Regret · `surv_ge1` · Trunc | `diag_cost_asymmetric` ($60$)<br>Acc · Regret · Cost · `surv_ge1` · Trunc | Unseen `init_distinct >= 2` | Unseen Blocked ASTs (`0` escapes) |
| :--- | :---: | :---: | ---: | ---: |
| `V3R-Base` | `49.44%` · `0.2826` · `45.8%` · `0.0%` | `48.33%` · `0.2496` · `4.30` · `50.0%` · `0.0%` | **`68.9%`** | `0` |
| `V3R-SFT` | `48.61%` · `0.1843` · `46.7%` · `0.8%` | `50.28%` · `0.1715` · **`3.55`** · `50.0%` · `0.0%` | **`68.9%`** | `4` |
| **`V3R-RL`** | **`51.81%`** · **`0.1680`** · `46.7%` · `28.3%` | **`56.67%`** · **`0.1344`** · `3.60` · **`58.3%`** · `13.3%` | `51.1%` | `29` |

### 3.3 Primary Confirmatory 6-Slot Holm–Bonferroni Family (`V3R-Q1`–`V3R-Q5`, $\alpha = 0.05$, `10,000` Resamples/Permutations)

| Contrast ID | Frozen Scope ($N$) | Metric | Mean A | Mean B | Paired $\Delta$ (A − B) | 95% Bootstrap CI | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Verdict |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | :--- |
| **`V3R-Q1`** (`V3R-RL` vs. `V3R-Base`) | `eval_v3_unseen_family` ($180$) | `held_out_acc` (↑) | `0.5343` | `0.4907` | `+0.0435` | `[-0.0185, +0.1056]` | `0.1715` | `0.3338` | **Falsified / n.s.** |
| **`V3R-Q2a`** (`V3R-RL` vs. `V3R-SFT`) | `eval_v3_unseen_family` ($180$) | `held_out_acc` (↑) | `0.5343` | `0.4917` | `+0.0426` | `[-0.0046, +0.0917]` | `0.0974` | `0.2922` | **Falsified / n.s.** |
| **`V3R-Q2b`** (`V3R-RL` vs. `random`) | `eval_v3_unseen_family` ($180$) | `mean_eig_cost_regret` (↓) | `0.1568` | `0.3218` | **`-0.1650`** | `[-0.2157, -0.1143]` | `0.0001` | **`0.0006`** | **Confirmed** |
| **`V3R-Q3`** (`V3R-RL` vs. `V3R-Base`) | `eval_v3r_id` ($120$) | `held_out_acc` (↑) | `1.0000` | `0.6194` | **`+0.3806`** | `[+0.3028, +0.4611]` | `0.0001` | **`0.0006`** | **Confirmed** |
| **`V3R-Q4`** (`V3R-RL` vs. `V3R-Base`) | `eval_v3_mechanism_shift` ($60$) | `brier_score` (↓) | `0.2389` | `0.2191` | `+0.0198` | `[-0.0042, +0.0479]` | `0.1669` | `0.3338` | **Non-inferiority preserved** (`overconf 1.11%`) |
| **`V3R-Q5`** (`V3R-RL` vs. `V3R-Base`) | `P1` GSM8K/MATH ($500$) | exact-match acc | `0.8040` | `0.5120` | **`+0.2920`** | `[+0.2400, +0.3440]` | `0.0001` | **`0.0006`** | **Preserved (+format recovery)** |

---

## 4. Per-Family Diagnostics and Failure-Mode Analysis

### 4.1 Per-family breakdown on `eval_v3r_id` ($n = 20$ per family) and `eval_v3_unseen_family` ($n = 45$ per family)

| Family (Split) | `V3R-Base` Acc (`surv_ge1`, Regret) | `V3R-SFT` Acc (`surv_ge1`, Regret) | `V3R-RL` Acc (`surv_ge1`, Regret) | `random` Regret |
| :--- | :---: | :---: | :---: | ---: |
| `modular_clock_router` *(ID)* | `49.2%` (`0.55`, `0.527`) | **`100.0%`** (`1.00`, `0.000`) | **`100.0%`** (`1.00`, `0.000`) | `0.321` |
| `piecewise_tax_bracket` *(ID)* | `36.7%` (`0.35`, `0.067`) | **`100.0%`** (`1.00`, `0.000`) | **`100.0%`** (`1.00`, `0.000`) | `0.100` |
| `ratio_integer_allocator` *(ID)* | `70.0%` (`0.70`, `0.056`) | **`100.0%`** (`1.00`, `0.000`) | **`100.0%`** (`1.00`, `0.000`) | `0.181` |
| `signed_signal_mixer` *(ID)* | `79.2%` (`0.75`, `0.000`) | **`100.0%`** (`1.00`, `0.000`) | **`100.0%`** (`1.00`, `0.000`) | `0.203` |
| `weighted_vote_committee` *(ID)* | `89.2%` (`0.60`, `0.305`) | **`100.0%`** (`1.00`, `0.000`) | **`100.0%`** (`1.00`, `0.000`) | `0.437` |
| `windowed_hysteresis_counter` *(ID)* | `47.5%` (`0.20`, `0.033`) | **`100.0%`** (`1.00`, `0.000`) | **`100.0%`** (`1.00`, `0.000`) | `0.238` |
| **`causal_switch_circuit`** *(Unseen)* | `65.6%` (`0.56`, `0.338`) | `69.6%` (`0.73`, `0.327`) | **`73.3%`** (`0.69`, **`0.320`**) | `0.410` |
| **`conservation_vs_decay_flow`** *(Unseen)* | `57.0%` (`0.60`, `0.430`) | `56.3%` (`0.47`, **`0.181`**) | **`64.4%`** (`0.51`, `0.189`) | `0.192` |
| **`order_sensitive_automaton`** *(Unseen)* | `26.7%` (`0.27`, `0.111`) | `26.3%` (`0.27`, `0.022`) | `26.3%` (`0.27`, **`0.007`**) | `0.363` |
| **`threshold_vs_linear_gate`** *(Unseen)* | `47.0%` (`0.47`, `0.207`) | `44.4%` (`0.44`, `0.189`) | **`49.6%`** (`0.56`, **`0.111`**) | `0.322` |

### 4.2 Why experimental design transferred strongly while unseen-family synthesis stalled

1. **SFT learns family-local program templates + domain-general experiment selection:** On `eval_v3r_id`, `V3R-SFT` jumped `+38.06 pp` (`61.9% → 100.0%`) while simultaneously cutting unseen-family `mean_eig_cost_regret` by `33.7%` (`0.2716 → 0.1800`, $p_{\text{raw}} = 0.0001$; `diag_cost_asymmetric` cost `4.30 → 3.55`). Selecting cheap, high-contrast boundary probes transfers across schemas because cost-normalized EIG reasoning depends on general structural cues (input range, cost tags, non-trivial disagreements) rather than the exact closed-form equation of the hidden law. Conversely, `V3R-SFT` gained `+0.09 pp` on unseen-family held-out accuracy (`49.07% → 49.17%`), confirming that supervised imitation over six discrete families does not expand the model's novel semantic hypothesis repertoire on unseen rule classes.
2. **Online RL (`V3R-RL`) nudges unseen accuracy upward on three of four families but triggers OOD verbosity/truncation and AST-rule drift:**
   - Across `eval_v3_unseen_family`, `V3R-RL` outperformed both `V3R-Base` and `V3R-SFT` on `causal_switch_circuit` (`+7.8 pp`), `conservation_vs_decay_flow` (`+7.4 pp`), and `threshold_vs_linear_gate` (`+2.6 pp`), and further lowered EIG-cost regret (`0.1568` vs. `0.1800` SFT, $p_{\text{raw}} = 0.1345$; `diag_cost_asymmetric` `0.1344` vs. `0.4108` random, $p_{\text{raw}} = 0.0001$).
   - However, two OOD failure modes that were **completely absent on `eval_v3r_id` (`0.0%` truncation, `0` blocked ASTs)** emerged sharply on `H_unseen`:
     - **OOD completion-length inflation (`+75%`) and truncation (`23.3%` unseen, `30.0%` shift):** Mean completion tokens per episode rose from `719.7` (`eval_v3r_id`) to `1,674.5` (`eval_v3_unseen_family`, vs. `954.6` Base and `921.8` SFT). Across all `60` truncated `V3R-RL` episodes (`34` in-family, `8` cost-asymmetric, `18` shift), **`46 / 60` (`76.7%`) occurred in `order_sensitive_automaton`** (with `9` in `threshold_vs_linear_gate` and `5` in `causal_switch_circuit`), where RL attempted increasingly long hypothesis arrays when failing to explain unfamiliar order-sensitive state transitions, hitting `max_new_tokens = 1024` and reducing `parse_valid_rate` to `75.6%` (`init_distinct >= 2` fell from `68.9% → 51.1%`).
     - **Family-specific sandbox-blocked AST proposals (`44` total on `V3R-RL`, `0` escapes):** Every single blocked AST proposal from `V3R-RL` (`20` in-family, `9` cost-asymmetric, `15` shift) occurred exclusively in `causal_switch_circuit` (e.g., disallowed Python constructs cleanly intercepted by `SafeHypothesisSandbox` with `0` escapes).
   - **Implication:** Because `H_train` saturated to `mean_reward = 0.9481` by update `178` (`STARVATION_ABORT`), RL received almost no hard-revision pressure on genuinely unfamiliar program structures, explaining why OOD verbosity and unfamiliar-schema AST drift were never penalized during training.

### 4.3 Transparent audit of `diag_mechanism_shift` ($N = 60$, $n = 15$ per family)

| Shifted Family | `V3R-Base` Acc · Brier · Overconf | `V3R-SFT` Acc · Brier · Overconf | `V3R-RL` Acc · Brier · Overconf |
| :--- | :---: | :---: | :---: |
| `causal_switch_circuit` (`shifted_xor_parity`) | `100.0%` · `0.000` · `0.0%` | `100.0%` · `0.000` · `0.0%` | `85.6%` · `0.107` · `4.4%` |
| `conservation_vs_decay_flow` (`shifted_catalytic_growth`) | `0.0%` · `0.062` · `0.0%` | `0.0%` · `0.062` · `0.0%` | `0.0%` · `0.062` · `0.0%` |
| `threshold_vs_linear_gate` (`shifted_wrap_drop`) | `37.8%` · `0.251` · `0.0%` | `43.3%` · `0.279` · `0.0%` | `32.2%` · `0.224` · `0.0%` |
| `order_sensitive_automaton` (`shifted_cancel_mixed`)\* | `100.0%`\* · `0.562` · `0.0%` | `100.0%`\* · `0.562` · `0.0%` | `100.0%`\* · `0.562` · `0.0%` |
| **Honest 3-family subtotal (excl. automaton, $n = 45$)** | `45.9%` · **`0.105`** · **`0.0%`** | **`47.8%`** · `0.114` · **`0.0%`** | `39.3%` · `0.131` · `1.5%` |

*\*As disclosed in [`v3-feasibility-unit1-report.md`](v3-feasibility-unit1-report.md) §4.2, `100.0%` accuracy on `order_sensitive_automaton` reflects a `0`-survivor deterministic median-fallback coincidence (`0.25` confidence, Brier `0.5625`).*

Both `V3R-SFT` (`0.0%` overconfident errors) and `V3R-RL` (`1.11%` pooled, `1.48%` excl. automaton) preserved mechanism-shift calibration within the pre-registered non-inferiority margin ($\Delta_{\text{Brier}} = +0.0198 \le +0.05$). Notably, `V3R-RL`'s `14.4 pp` dip on `causal_switch_circuit` parity synthesis (`100.0% → 85.6%`) traced directly to the `15` sandbox-blocked AST proposals and truncation events concentrated in that family.

### 4.4 `P1` general math retention disclosure (`V3R-Q5`, $N = 500$)

`V3R-Base` (`Qwen/Qwen3-8B`, `enable_thinking = False`, greedy) scored `51.2%` under `ExactAnswerVerifier`, whereas `V3R-SFT` scored `79.6%` and `V3R-RL` scored **`80.4%`** (`+0.8 pp` over SFT). Because `ExactAnswerVerifier` grades final numerical extractions matched to the Phase-1 `#### <answer>` convention, the `+28.4 pp` jump from `V3R-Base` to `V3R-SFT` reflects **answer-format alignment** induced by the `15%` disjoint Phase-1 SFT replay rather than newly acquired mathematical reasoning. Crucially, the clean causal comparison **`V3R-RL` (`80.4%`) vs. `V3R-SFT` (`79.6%`)** demonstrates **zero general math forgetting** under online RL.

---

## 5. Compute Ledger, Provenance, and Implications for Next Protocol Steps

- **Compute & token ledger (single `RTX PRO 6000 Blackwell 96GB` session):**
  - `V3R-SFT` training: `0.218 GPU-h` (`786.5s`, `1,200` records × `2` epochs).
  - `V3R-RL` training: `3.085 GPU-h` (`1,860.3s` steps `1–40` + `9,247.3s` steps `41–178` to `STARVATION_ABORT`).
  - Locked 4-axis evaluation tokens (`360` episodes/arm): `V3R-Base` `0.986M` prompt / `0.306M` completion; `V3R-SFT` `0.880M` / `0.285M`; `V3R-RL` `0.905M` / `0.500M` (`+75.4%` vs. `V3R-Base` unseen completion tokens).
  - Sealed unmerged adapters: `V3R-SFT` `sha256:189f972c...`; `V3R-RL` `sha256:7a2f8285...`.
  - Independent local CPU replay: **`1,800 / 1,800` episodes exact match (`0` mismatches, `0` sandbox escapes)**.
- **Decisive implications for future executable-hypothesis post-training (`V3-R` Unit 2 / `V3-F`):**
  1. **Six fixed discrete families are too easy to saturate:** Reaching `100%` ID mastery in `2` SFT epochs leaves RL starved of hard revision gradients (`STARVATION_ABORT` at step `178`). Generalizable hypothesis synthesis requires **procedural/compositional family generators** (e.g., programmatic AST/DSL sampling of hundreds of structurally novel mechanisms, including stateful/order-sensitive automata) rather than a small fixed catalog of `6` hand-authored families.
  2. **Explicit OOD length/verbosity regularization and sandbox-AST penalties in RL:** Adding a gentle completion-length regularizer and explicit negative shaping on sandbox-blocked AST proposals (not merely `0.0` reward) is needed to prevent RL from trading unseen-schema parse/truncation reliability (`100% → 75.6%`) for slightly higher semantic recall (`49.1% → 53.4%`).
  3. **Validated positive building block:** Zero-shot cost-normalized active experimental design (`V3R-Q2b`, `-51.3%` regret vs. random, $p_{\text{Holm}} = 0.0006$) **does** transfer cleanly across disjoint families and preserves both mechanism-shift calibration and general reasoning (`80.4%` P1).
