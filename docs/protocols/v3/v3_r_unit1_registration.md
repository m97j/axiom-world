# Protocol V3-R (Unit 1) — Pre-Registration Draft: Dedicated Post-Training for Unseen-Family Executable Hypothesis Synthesis and Falsification-Driven Revision

**Status:** Pre-registration draft (`2027-01-01`, to be frozen in git strictly prior to any GPU allocation, SFT/RL training, or frozen-suite evaluation; zero-amendment target).
**Track:** `V3-R` Executable World Representation ([`docs/roadmap.md`](../../roadmap.md) §9, §10, §11, §13).
**Companion Design Note:** [`v3_r_unit1_design_note.md`](v3_r_unit1_design_note.md).
**Configuration File:** [`configs/protocols/v3_r/unit1.yaml`](../../../configs/protocols/v3_r/unit1.yaml).
**Implementation Package:** `src/axiom_world/v3_r/` (`scripts/v3_r/build_v3r_unit1_datasets.py`, `scripts/v3_r/run_v3r_unit1_pipeline.py`).

> **Scope, non-novelty, and strict isolation contract:** This protocol evaluates whether dedicated post-training (`SFT` alone vs. `SFT` + regularized exact-verifier/EIG online RL) on six training-only transition families ($\mathcal{H}_{\text{train}}$) improves executable hypothesis synthesis, falsification-driven revision, and cost-effective experimentation zero-shot on four completely unseen frozen mechanism families ($\mathcal{H}_{\text{unseen}}$ = `v3-feasibility-unit1`). It makes **no claim of algorithmic novelty** and **is not a claim of full Protocol v3 completion** (`outside_v2_clb_scope = true`, `modifies_playworld_v1 = false`, `modifies_v2_clb = false`, `modifies_v3_feasibility_frozen_suites = false`, `is_clb_distributed_rl = false`, `is_v3_completion_claim = false`).

---

## 1. Zero-Leakage Family Partition and Four Frozen Evaluation Axes

### 1.1 Disjoint training vs. unseen families (`Zero-Leak Unseen-Family OOD`)
- **Training-only families ($\mathcal{H}_{\text{train}}$, `6` families in `src/axiom_world/v3_r/train_families.py`):** `modular_clock_router`, `piecewise_tax_bracket`, `signed_signal_mixer`, `windowed_hysteresis_counter`, `weighted_vote_committee`, `ratio_integer_allocator`.
- **Held-out unseen evaluation families ($\mathcal{H}_{\text{unseen}}$, `4` families frozen in `data/v3/feasibility_unit1/freeze_manifest.json` `sha256:bbf3bbca7442174661c7cfe8c2b7c9aca417ea1d0fc9c57ca5096d2976273a1d`):** `threshold_vs_linear_gate`, `causal_switch_circuit`, `conservation_vs_decay_flow`, `order_sensitive_automaton`.
- **Fail-closed leakage gate (`assert_v3r_zero_leakage`):** Asserts `H_train ∩ H_unseen == ∅`, disjoint mechanism IDs, disjoint parameter states between `train`, `val_v3r_dev`, and `eval_v3r_id`, and zero overlap between Phase-1 math replay examples and the frozen 500-item `P1` holdout.

### 1.2 Frozen datasets and SHA-256 anchoring (`data/v3_r/unit1/freeze_manifest.json`)

- **V3-R Unit 1 combined `manifest_fingerprint`:** `sha256:69b80212f82ec9606e40149d3c476e19d6d2412a34a6c6abed202e4b77b1c7dc`
- **Untouched `v3-feasibility-unit1` `manifest_fingerprint`:** `sha256:bbf3bbca7442174661c7cfe8c2b7c9aca417ea1d0fc9c57ca5096d2976273a1d`
- **Zero-leakage audit (`data/v3_r/unit1/freeze_manifest.json`):** `family_overlap_count = 0`, `mechanism_overlap_count = 0`, `cross_split_state_overlap = 0` (`258` train states, `58` dev states, `92` frozen ID states — 100% disjoint).

| Split / Frozen Axis | Source Families | Episodes / Records | SHA-256 / Role & Leakage Boundary |
| :--- | :--- | ---: | :--- |
| **`train_v3r_sft`** *(deterministic pool)* | $\mathcal{H}_{\text{train}}$ (`6` families) | `1,020` verified `H_train` turns (`432` synth + `432` rev + `156` shift) + `15%` disjoint `P1` math replay | `sha256:5ec7c7265b73...` · Supervised training for Arm 1 (`V3R-SFT`) and replay pool for Arm 2 (`V3R-RL`). Zero `H_unseen` episodes. |
| **`train_v3r_rl_pool`** *(deterministic pool)* | $\mathcal{H}_{\text{train}}$ (`6` families) | `600` RL prompts (`300` initial synthesis/EIG + `210` counterexample revision + `90` `H_train` shift calibration) | `sha256:d120b8884b8b...` · Online RL rollout pool for Arm 2 (`V3R-RL`). Disjoint seeds/params from `val_v3r_dev` and `eval_v3r_id`. |
| **`val_v3r_dev`** *(frozen in git)* | $\mathcal{H}_{\text{train}}$ (`6` families) | `60` episodes (`10` per family; `24` cost-asymmetric) | `sha256:09b8b5887995...` · Checkpoint selection, Step-40 Pilot Gate, and pre-eval serving-parity gate ONLY. |
| **Axis 1: `eval_v3r_id`** *(frozen in git)* | $\mathcal{H}_{\text{train}}$ (`6` families) | **`120`** episodes (`20` per family: `12` uniform + `8` cost-asymmetric `{1, 2, 4}`) | `sha256:c9fd341e8f7a...` · Frozen in-family generalization (`V3R-Q3`). Never accessed during training or checkpoint selection. |
| **Axis 2: `eval_v3_unseen_family`** *(frozen, existing)* | $\mathcal{H}_{\text{unseen}}$ (`4` families) | **`180`** episodes (`diag_in_family 120` + `diag_cost_asymmetric 60` from `data/v3/feasibility_unit1/`) | `sha256:f9d9890f0e6c...` / `sha256:b051fd61f60f...` · **Primary 100% zero-shot unseen-family OOD test (`V3R-Q1`, `V3R-Q2a`, `V3R-Q2b`)**. Never touched prior to final locked evaluation. |
| **Axis 3: `eval_v3_mechanism_shift`** *(frozen, existing)* | $\mathcal{H}_{\text{unseen}}$ shifted (`4` families) | **`60`** episodes (`diag_mechanism_shift` from `data/v3/feasibility_unit1/`) | `sha256:acc262a5dbf8...` · Out-of-family mechanism-shift calibration & overconfident-wrong preservation (`V3R-Q4`). |
| **Axis 4: `P1` general math holdout** *(frozen, existing)* | GSM8K (`300`) + MATH (`200`) | **`500`** problems | General mathematical reasoning retention (`V3R-Q5`; exact v1 / `v2-AP` contract). |

---

## 2. Causal 3-Arm Design, Training Hyperparameters, and Guardrails

All arms share identical base weights **`Qwen/Qwen3-8B`** (revision `b968826d9c46dd6066d109eabc6255188de91218`, `bfloat16`, `sdpa`, `enable_thinking = False`), identical actor harness (`ExecutableHypothesisLLMActor` from `src/axiom_world/v3_feasibility/actors.py`), and strictly **unmerged `PEFT BF16` (`merge_adapter = False`)**:

1. **Arm 0 (`V3R-Base`):** Unmodified `Qwen/Qwen3-8B`. Reuses/cross-verifies existing `8c3eb22` frozen traces on `eval_v3_unseen_family` (`49.07%`, Brier `0.1087`, regret `0.2716`) and `eval_v3_mechanism_shift` (`Brier 0.2191`, `0.0%` overconfident wrong), and runs matched inference on `eval_v3r_id` (`120`) and `P1` (`500`).
2. **Arm 1 (`V3R-SFT`):** LoRA (`r = 16`, `alpha = 32`, `dropout = 0.05`, target modules `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`, `modules_to_save = null`) trained on `train_v3r_sft` (`2` epochs, effective batch size `16`, `lr = 1.0e-4`, cosine schedule with `5%` warmup, `max_seq_len = 2048`, `seed = 42`, completion-only loss masking). Checkpoint selected strictly by highest `val_v3r_dev` held-out accuracy subject to `truncation_rate <= 0.02` and `p1_probe_drop <= 0.03`.
3. **Arm 2 (`V3R-RL`):** Initialized from sealed `V3R-SFT` LoRA adapter (anchor reference = frozen `V3R-SFT`), trained for **`200` optimizer updates** (`batch_prompts = 4`, group size `G = 8` rollouts/prompt at `temperature = 0.7`, `top_p = 0.95`, `max_new_tokens = 1024`, `lr = 2.0e-5`, `grad_clip = 1.0`, `seed = 42`):
   - **Objective (`axiom_world.v2_ap.objective`):** DAPO dynamic zero-variance group filtering (`min_reward_std = 0.02`), Dr.GRPO unbiased centered advantages (`centered_unbiased`), asymmetric clip-higher (`eps_low = 0.20`, `eps_high = 0.28`), exact non-negative **Schulman k3 KL** (`beta_kl = 0.015`), adaptive entropy regularization (`base = 0.005`, `max = 0.02`, floor calibrated to `0.50 * H_0` measured on `V3R-SFT` prior to update `1`), and interleaved **`15%` SFT + P1 replay** (`loss_weight = 0.20`, disjoint from P1 holdout).
   - **Reward (`src/axiom_world/v3_r/rewards.py`):** 100% deterministic CPU AST sandbox + exact `H_train` Bayesian EIG reward ($R \in [0, 1]$) with hard format/security zeroing and anti-lookup/constant guards (zero learned reward models).
   - **Pre-registered abort guardrails (`GuardrailMonitor`) & Step-40 Pilot Gate:**
     - Hard abort on `3` consecutive non-finite steps, `20` consecutive updates below `0.25 * H_0` entropy, `15` consecutive updates above `KL > 0.35`, `30` consecutive updates with `effective_zero_var > 0.65`, or `15` consecutive updates with `format_valid < 0.85` / `truncation > 0.10`.
     - Step-40 Pilot Gate on `val_v3r_dev` (`n = 60`) + disjoint `100`-item `P1` dev probe: requires `no hard abort`, `val_acc >= sft_val_acc - 0.03`, `KL <= 0.25`, `format_valid >= 0.92`, `truncation <= 0.03`, `security_violations == 0`, and `p1_probe_drop <= 0.04`.
     - Checkpoint selection (`updates 80, 120, 160, 200`): highest `val_v3r_dev` held-out accuracy subject to `truncation <= 0.02` and `p1_probe_drop <= 0.03` (zero frozen-eval access).
   - **Mandatory Pre-Eval Serving Parity Gate:** Before touching any frozen evaluation axis, both `V3R-SFT` and `V3R-RL` pass a `20`-episode unmerged `PEFT BF16` determinism/parity check on `val_v3r_dev` (`0` sandbox escapes, exact replay match `100%`).

---

## 3. Primary Confirmatory Holm–Bonferroni Family (`V3R-Q1`–`V3R-Q5`, $\alpha = 0.05$)

All primary contrasts use `10,000`-resample paired bootstrap `95%` confidence intervals and `10,000`-iteration two-sided paired sign-flip permutation tests (`seed = 42`), adjusted across all **6 primary slots** (`V3R-Q1`, `V3R-Q2a`, `V3R-Q2b`, `V3R-Q3`, `V3R-Q4`, `V3R-Q5`) via step-down Holm–Bonferroni at family-wise $\alpha = 0.05$:

| Contrast ID | Frozen Axis & Paired $N$ | Paired Comparison (A vs. B) | Metric & Direction | Pre-Registered Verdict / Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **`V3R-Q1`** | `eval_v3_unseen_family` ($180$) | `V3R-RL` vs. `V3R-Base` | `held_out_acc` (↑) | **Unseen-family OOD transfer:** $\Delta > 0$, $p_{\text{Holm}} < 0.05$. Falsified if $\Delta \le 0$ or n.s. |
| **`V3R-Q2a`** | `eval_v3_unseen_family` ($180$) | `V3R-RL` vs. `V3R-SFT` | `held_out_acc` (↑) | **Pure online RL gain over SFT (unseen families):** $\Delta > 0$, $p_{\text{Holm}} < 0.05$. Falsified if SFT accounts for the entire gain. |
| **`V3R-Q2b`** | `eval_v3_unseen_family` ($180$) | `V3R-RL` vs. `random_experiment` | `mean_eig_cost_regret` (↓) | **Reversal of `V3D-Q2` EIG-regret null:** $\Delta < 0$, $p_{\text{Holm}} < 0.05$ (secondary paired delta vs. `V3R-SFT` reported alongside). |
| **`V3R-Q3`** | `eval_v3r_id` ($120$) | `V3R-RL` vs. `V3R-Base` | `held_out_acc` (↑) | **In-family mastery & coverage recovery:** $\Delta > 0$, $p_{\text{Holm}} < 0.05$ (secondary `surv_ge1` recovery reported). |
| **`V3R-Q4`** | `eval_v3_mechanism_shift` ($60$) | `V3R-RL` vs. `V3R-Base` | `brier_score` (↓) | **Mechanism-shift calibration preservation:** Non-inferior if $\Delta_{\text{Brier}} \le +0.05$ and `overconfident_wrong_rate <= 0.05`; superiority tested at $p_{\text{Holm}} < 0.05$. |
| **`V3R-Q5`** | `P1` GSM8K/MATH ($500$) | `V3R-RL` vs. `V3R-Base` | exact-match accuracy | **General math retention preservation:** Non-inferior if $\Delta \ge -0.030$ (`<= 3.0 pp` drop); two-sided Holm test checks any significant drift. |

### Secondary exploratory contrasts (explicitly labelled exploratory, unadjusted CIs)
1. **`V3R-SFT` vs. `V3R-Base`** across all four frozen axes (isolating SFT-only OOD transfer, `surv_ge1`, and Brier shift).
2. **`V3R-RL` vs. `V3R-SFT` on `eval_v3_unseen_family` `mean_eig_cost_regret` and `diag_cost_asymmetric` total cost**.
3. **Residual gap to `active_sysid_eig` (`100.0%`)** on both `eval_v3r_id` and `eval_v3_unseen_family`, broken down per mechanism family.
4. **Honest `diag_mechanism_shift` audit** excluding `order_sensitive_automaton` median-fallback coincidence (matching `v3-feasibility-unit1` §4.2).
5. **Compute & throughput ledger** (training GPU-hours for `V3R-SFT` and `V3R-RL`, rollout generation vs. CPU sandbox reward share, peak VRAM, and total inference tokens).

---

## 4. Independent CPU Replay Verification and Provenance Requirements

1. **100% independent CPU replay:** Every frozen evaluation episode across `V3R-Base`, `V3R-SFT`, and `V3R-RL` (`eval_v3r_id` + `eval_v3_unseen_family` + `eval_v3_mechanism_shift` = `360` episodes per trained arm, plus `P1` exact-answer verification) is independently replayed on a separate local CPU host against the authoritative hidden simulators and `SafeHypothesisSandbox`, requiring `all_replays_exact_match = true` (`0` mismatches, `0` sandbox escapes).
2. **Adapter SHA-256 lineage:** Sealed `V3R-SFT` and `V3R-RL` `adapter_model.safetensors` files are SHA-256 anchored in the campaign completion receipt and persisted durably before runtime release.
3. **Negative-result commitment:** If `V3R-SFT` or `V3R-RL` improves only `eval_v3r_id` while failing to transfer zero-shot to `eval_v3_unseen_family` (or regresses mechanism-shift calibration), that negative finding will be published in full as decisive evidence on the generalization limits of discrete-family hypothesis post-training.
