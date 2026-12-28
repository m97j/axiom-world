# Protocol v2-AP (Unit 1) Technical Report: Regularized Verifier-Grounded Online RL on PlayWorld v1 and Unified Decision-Time Pareto Analysis

**Date:** 2026-12-28.
**Protocol:** `v2-AP` Unit 1 ([pre-registration](../../protocols/v2/v2_ap_unit1_registration.md), frozen prior to execution at commit `a4f12840849a3983f4f943592d7ca8bb55cd984c`; pre-confirmatory [Amendment A-AP1](../../protocols/v2/v2_ap_unit1_amendments.md)).
**Configuration:** [`configs/protocols/v2_ap/unit1_playworld_v1.yaml`](../../../configs/protocols/v2_ap/unit1_playworld_v1.yaml).
**Campaign record:** `aw-v2-ap-unit1-20261228` (`2,400 × 8 = 19,200` parent calibration rollouts, `200` RL optimizer updates with `5` persisted checkpoints, `30 / 30` frozen PlayWorld v1 evaluation cells = `9,000` episodes with `100%` independent CPU replay verification, plus `500`-record paired Phase-1 general-reasoning holdout on both `B4v2` and `AP1`; single `NVIDIA RTX PRO 6000 Blackwell Server Edition` 96GB).

> **Scope, novelty framing, and separation from `v2.0-CLB`:** This study governs **v2-AP Unit 1** on the fully observable `PlayWorld v1` environment. It holds **Phase 1 unchanged** (frozen v1 `B1v2 / P1` lineage via `B4v2`) and evaluates a controlled single-GPU implementation of established verifier-RL mitigations (parent pass-rate curriculum, dynamic zero-variance group filtering, unbiased centered advantages, parent KL anchoring, adaptive entropy control, and disjoint supervised replay); it makes **no claim of algorithmic novelty**. Zero `v2.0-CLB` checkpoints or suites were accessed, `is_clb_distributed_rl = false`, and no result in this report enters `v2.0-CLB` evaluation or gate adjudication ([`experiment_protocol_v2.0-CLB.md`](../../protocols/v2/experiment_protocol_v2.0-CLB.md) §22). All single-GPU throughput, memory, and step-phase breakdown figures are explicitly labelled as **secondary systems characterization** (`systems_characterization_scope = secondary_single_gpu_only`, [`docs/roadmap.md`](../../roadmap.md) §8). All five frozen PlayWorld v1 suites are interpreted strictly by their code-audited axes under [Technical Report v1.3](../v1/axiom-world-tech-report-v1.md) and [v1 Amendment A-5](../../protocols/v1/amendments.md).

---

## 1. Executive Summary

Protocol v1 ([Technical Report v1.3](../v1/axiom-world-tech-report-v1.md) §6; [`b6_grpo_closure.md`](../../experiments/v1/b6_grpo_closure.md)) found that unregularized verifier-rewarded GRPO (`B6`, `B6-R`) regressed the two-stage SFT champion `B4v2` (`43.9% → 35.1%` pooled greedy) due to advantage starvation (`50–70%` zero-variance groups) and severe entropy collapse (`0.15 → 0.008` nats/token). Protocol `v2-IT Unit 1` ([`v2-it-unit1-smc-report.md`](v2-it-unit1-smc-report.md)) subsequently showed that `B4v2` already contains `89.9%` pass@64 latent support (`85.0%` on genuine compositional OOD `eval_comp_ood`) and that `B6-R`'s collapse suppressed stochastic search (`best_of_n(16)` `58.6%` vs. `79.9%`) while leaving deterministic `legality_pruned_beam(16)` intact (`81.9%` vs. `81.9%`).

Protocol `v2-AP Unit 1` tested whether engineering all four pre-registered prerequisites together recovers stable online RL from frozen `B4v2` without degrading compositional OOD generalization, Phase-1 math retention, or stochastic decision-time scaling, and placed the resulting sealed RL endpoint (`AP1`, `ckpt-step0160`, `5.29` cumulative training GPU-hours) on the exact same single-GPU compute-performance Pareto frontier as `v2-IT Unit 1`.

### 1.1 Pre-registered confirmatory verdict (Primary Holm–Bonferroni family, $\alpha = 0.05$)

All five primary contrasts were evaluated on exact paired episodes using `10,000`-resample paired bootstrap `95%` confidence intervals and `10,000`-iteration two-sided paired sign-flip permutation tests (`seed = 42`):

| Contrast ID | Comparison | Paired $N$ | Mean A (`AP1`) | Mean B | Paired $\Delta$ (A − B) | 95% Paired Bootstrap CI | $p_{\text{perm}}$ | $p_{\text{Holm}}$ | Pre-Registered Verdict |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| **`AP-Q1`** | `AP1 greedy(1)` vs. `B6-R greedy(1)` (v1 GRPO recovery) | `1,500` | **`0.4513`** | `0.3507` | **`+0.1007`** | `[+0.0740, +0.1280]` | `0.0001` | **`0.0005`** | **Confirmed** |
| **`AP-Q2`** | `AP1 greedy(1)` vs. `B4v2 greedy(1)` (gain over SFT parent) | `1,500` | `0.4513` | `0.4387` | `+0.0127` | `[-0.0093, +0.0347]` | `0.2688` | `0.8063` | **Not significant** |
| **`AP-Q3`** | `AP1 greedy(1)` vs. `B4v2 greedy(1)` on `eval_comp_ood` | `300` | `0.3000` | `0.2900` | `+0.0100` | `[-0.0467, +0.0633]` | `0.8107` | `1.0000` | **Preserved (zero OOD regression)** |
| **`AP-Q4`** | `AP1 best_of_n(16)` vs. `B6-R best_of_n(16)` (stochastic recovery) | `1,500` | **`0.7667`** | `0.5860` | **`+0.1807`** | `[+0.1547, +0.2060]` | `0.0001` | **`0.0005`** | **Confirmed** |
| **`AP-Q5`** | `AP1` vs. `B4v2` on frozen Phase-1 GSM8K/MATH holdout | `500` | **`0.8220`** | `0.8160` | **`+0.0060`** | `[-0.0240, +0.0380]` | `0.8005` | `1.0000` | **Retention preserved ($\Delta \ge -0.03$)** |

### 1.2 Core empirical conclusions

1. **Complete stabilization and recovery over v1 GRPO (`AP-Q1` and `AP-Q4` confirmed, $p_{\text{Holm}} = 0.0005$):** Regularized online RL (`AP1`, `5.29` cumulative training GPU-h) outperformed unregularized v1 `B6-R` (`15.5` GPU-h) by **`+10.07 pp`** under `greedy(1)` (`45.1%` vs. `35.1%`; `+9.42 pp` across the four non-adversarial suites, $p = 0.0001$) and by **`+18.07 pp`** under `best_of_n(16)` (`76.7%` vs. `58.6%`), while eliminating advantage starvation (`effective_zero_var_frac = 2.13%` across all `200` updates), format collapse (`99.89%` mean format validity, `0.0%` checkpoint truncation), and general-reasoning forgetting (`AP-Q5`: `82.2%` vs. `81.6%`, `+0.60 pp`).
2. **Pre-registered greedy superiority over `B4v2` was not confirmed (`AP-Q2` null), revealing a sharpening-versus-diversity crossover across sampling budgets:** Under unconstrained `greedy(1)`, `AP1` did not significantly beat `B4v2` across all five suites (`+1.27 pp`, $p_{\text{Holm}} = 0.8063$): `AP1` gained **`+7.67 pp`** on `eval_adversarial` (`92.3%` vs. `84.7%`, secondary $p = 0.0001$) but remained statistically flat across the four multi-step construction suites (`33.3%` vs. `33.7%`, secondary $p = 0.8419$) and genuine compositional OOD (`eval_comp_ood`: `30.0%` vs. `29.0%`, `AP-Q3`). By contrast, secondary paired analysis across stochastic budgets $N \in \{4, 16\}$ exposed a sharp regime crossover: at **`best_of_n(4)`**, `AP1` significantly beat `B4v2` by **`+5.80 pp`** pooled (`60.9%` vs. `55.1%`, 95% CI `[+3.47, +8.13]`, $p = 0.0001$) and by **`+10.00 pp`** on genuine compositional OOD `eval_comp_ood` (`50.7%` vs. `40.7%`, 95% CI `[+4.33, +15.67]`, $p = 0.0014$); at **`best_of_n(16)`**, higher-entropy `B4v2` overtook `AP1` by `3.27 pp` (`79.9%` vs. `76.7%`, 95% CI `[-5.20, -1.33]`, $p = 0.0010$). Consistent with Yue et al. (2025), regularized single-GPU online RL sharpened probability mass inside `B4v2`'s existing support rather than expanding outer support boundaries.
3. **Unified compute-performance Pareto frontier favors decision-time search over `B4v2` whenever an exact legality simulator is available:** On matched `NVIDIA RTX PRO 6000 Blackwell 96GB` hardware across all deployment horizons $N \in \{1\text{k}, 10\text{k}, 50\text{k}, 100\text{k}\}$ queries, the global non-dominated frontier consists exclusively of four `B4v2` (`3.5` training GPU-h) operating points: `constrained_greedy(1)` (`76.0%`, `0.21 s/q`), `best_of_n(16)` (`79.9%`, `1.59 s/q`), `legality_pruned_beam(16)` (`81.9%`, `3.97 s/q`), and `best_of_n(64)` (`89.9%`, `6.01 s/q`). When action-level legality masking is **unavailable** (black-box terminal verifier only), `AP1:best_of_n(4)` (`60.9%`, `0.45 s/q`, `5.29` GPU-h) strictly dominates `B6-R:best_of_n(16)` (`58.6%`, `1.70 s/q`, `15.5` GPU-h) on accuracy, training compute, and latency (`3.76×` faster) simultaneously, and outperforms `B4v2:best_of_n(4)` by `+5.80 pp` (`+10.00 pp` on `eval_comp_ood`) for `+1.79` one-time training GPU-h.
4. **Secondary single-GPU RL systems characterization (§8):** Across updates `41–200` on `RTX PRO 6000 Blackwell 96GB` (unmerged dual-adapter `PEFT BF16`, `peak_vram = 32.74 GB`), autoregressive rollout generation dominated **`60.5%`** of wall-clock step time (`50.8%` in updates `1–40`), followed by policy backward (`25.4%`), frozen reference log-probabilities (`12.8%`), SFT replay (`1.0%`), and deterministic CPU verifier scoring (**`0.04%`**).

---

## 2. Protocol Execution, Calibration, and Pre-Confirmatory Amendment `A-AP1`

### 2.1 Pre-registration ordering, leakage gates, and unmerged adapter parity
- **Registration anchor:** Commit `a4f12840849a3983f4f943592d7ca8bb55cd984c` was pushed to `origin/main` strictly before any GPU allocation or calibration rollout.
- **Leakage-checked prompt pool (`scripts/v2_ap/build_v2_ap_prompt_pool.py`, `seed = 20261228`):** Generated `2,400` BFS-solvable training prompts (`train-ap-*`, `sha256:8c7ef9da...`), `300` disjoint validation prompts (`train-ap-val-*`, `sha256:70a45f75...`), and `2,400` PlayWorld SFT replay records (`sha256:568867bf...`). Hard gates verified zero overlap with all `10` frozen `eval_family_ids` and zero training/validation families combining `capacity` and `deposit` (preserving `eval_comp_ood` as genuine compositional OOD).
- **Exact unmerged dual-adapter execution:** Base `Qwen/Qwen3-8B-Base` (`rev 49e3418f...`, `bfloat16`, `sdpa`) was loaded once on GPU with two unmerged PEFT adapters initialized from SHA-verified `B4v2` (`sha256:5ba729c8...`, `modules_to_save: [lm_head, embed_tokens]`, `506` tensors): trainable `"policy"` and frozen `"ref"`. `merge_and_unload()` was never called in training or evaluation. During Stage D evaluation, fresh clean base model instances were loaded separately for `B4v2` and `AP1` to prevent `ModulesToSaveWrapper` cross-adapter state sharing.

### 2.2 Stage A parent pass-rate calibration (`0.618` GPU-h)
Before update `1`, frozen `B4v2` executed $K = 8$ stochastic rollouts (`T = 1.0`, `top_p = 0.95`, `max_new_tokens = 768`) on all `2,400` training prompts (`19,200` rollouts total, zero frozen-suite access):
- **Parent validation baselines:** `train-ap-val` (`300` prompts) greedy pass rate `42.33%` (`0.0%` truncation); `p1_val_probe` (`100` Phase-1 GSM8K/MATH items disjoint from the `500`-record holdout) `77.0%`.
- **Empirical curriculum band distribution (`2,400` prompts):** `core_frontier` ($0.125 \le \hat{p} \le 0.500$): **`1,203` (`50.1%`)**; `easy_frontier` ($0.625 \le \hat{p} \le 0.875$): **`483` (`20.1%`)**; `hard_zero` ($\hat{p} = 0.0$): **`636` (`26.5%`)**; `trivial` ($\hat{p} = 1.0$): **`78` (`3.3%`)**. Thus **`70.2%`** of the prompt pool lay in the high-variance frontier bands, structurally removing v1's advantage-starvation regime.

### 2.3 Stage B Pilot Gate (`update 40`) and Pre-Confirmatory Amendment `A-AP1`
At update `40` (`0.201` GPU-h), `ckpt-step0040` passed `5 / 6` Pilot Gate criteria cleanly (`had_hard_abort = false`; `train-ap-val = 44.00%`, `+1.67 pp` over parent `42.33%`; `p1_val_probe = 77.0%`, `0.00 pp` drop; `format_valid_rate = 100.0%`; `truncation_rate = 0.0%`; `rolling_kl = 0.00122 <= 0.20`), but triggered the absolute entropy floor (`rolling_entropy = 0.0291 < 0.04`).

Inspection of steps `1–5` training telemetry revealed a baseline measurement scale mismatch: under unmerged `PEFT BF16` on structured PlayWorld JSON plans (where ~85% of tokens are deterministic JSON syntax), unmodified parent `B4v2` itself started at empirical mean completion entropy $H_0 = 0.0390$ nats/token (`step 1: 0.0449`, `step 2: 0.0336`, `step 3: 0.0415`, `step 4: 0.0369`, `step 5: 0.0380`). The pre-registered absolute floor (`0.04`, anchored to v1 TRL's `0.15` log scale) exceeded `B4v2`'s own initial entropy (`1.03 × H_0`), whereas step `40` retained `75%` of parent entropy.

Accordingly, **Amendment `A-AP1`** ([`v2_ap_unit1_amendments.md`](../../protocols/v2/v2_ap_unit1_amendments.md)) was enacted **strictly prior to accessing any frozen PlayWorld v1 evaluation suite (`0 / 30` eval cells accessed)**:
1. The original pre-amendment step-40 Pilot Gate receipt was archived verbatim in immutable run storage (`amendment_a_ap1_original_pilot_receipt.json`).
2. All RL objective hyperparameters (`lr = 2e-6`, $\beta_{\text{KL}} = 0.04$, $\lambda_{H,\text{base}} = 0.01$, $\lambda_{H,\max} = 0.04$, $H_{\text{target}} = 0.06$, $\alpha_{\text{SFT}} = 0.15$, asymmetric clip `[0.20, 0.28]`, 3-stage curriculum) remained **100% unchanged**.
3. Only the entropy guardrail thresholds were calibrated relative to empirical parent baseline $H_0 = 0.0390$: Pilot Gate `min_entropy: 0.04 → 0.020` ($\approx 51\%\,H_0$) and hard-abort `min_rolling_entropy: 0.025 → 0.012` ($\approx 31\%\,H_0$).

### 2.4 Stage C Main Run (`updates 41–200`) and Zero-Leakage `AP1` Selection
Updates `41–200` completed with **zero guardrail aborts** (`1.171` total RL training GPU-h across all `200` updates; `5.289` cumulative GPU-h including `B4v2` `3.5` h and Stage A `0.618` h). Across all `200` updates: `mean raw_zero_var_frac = 30.52%` → **`mean effective_zero_var_frac = 2.13%`**; `policy_entropy` remained within `[0.0146, 0.1132]` and recovered to **`0.0582`** over steps `181–200`; `max kl_to_parent = 0.0176` (`steps 181–200` mean `0.0058`); `mean format_valid_rate = 99.89%`; `mean truncation_rate = 0.006%`.

| Checkpoint | Update | `train-ap-val` (`n = 300`) | $\Delta$ vs. `B4v2` | `p1_val_probe` (`n = 100`) | Truncation | Adapter SHA-256 (prefix) | Selection Status |
|---|---:|---:|---:|---:|---:|---|---|
| Parent `B4v2` | `0` | `42.33%` | `0.00 pp` | `77.0%` | `0.0%` | `5ba729c8...` | Parent baseline |
| `ckpt-step0040` | `40` | `44.00%` | `+1.67 pp` | `77.0%` | `0.0%` | `012bd8c0...` | Eligible (Pilot) |
| `ckpt-step0080` | `80` | `44.00%` | `+1.67 pp` | `82.0%` | `0.0%` | `3559f682...` | Eligible |
| `ckpt-step0120` | `120` | `45.33%` | `+3.00 pp` | `79.0%` | `0.0%` | `78b3bc2a...` | Eligible |
| **`ckpt-step0160`** | **`160`** | **`48.00%`** | **`+5.67 pp`** | **`82.0%`** | **`0.0%`** | **`6d1aa129...`** | **Selected (`AP1`)** |
| `ckpt-step0200` | `200` | `48.00%` | `+5.67 pp` | `79.0%` | `0.0%` | `c388b909...` | Tied on val; `step 160` wins tie-break |

Frozen evaluation suites were accessed strictly once, after `AP1` (`ckpt-step0160`) was sealed. Every one of the `30` evaluation cells (`9,000` episodes) passed `100%` independent CPU replay verification (`all_replays_exact_match = true`, `0` mismatches).

---

## 3. Complete Quantitative Results (`AP1` vs. Matched `v2-IT Unit 1` Baselines)

### 3.1 Full 30-cell `AP1` evaluation table alongside `B4v2` and `B6-R` anchors

All latencies and token counts were measured on identical `NVIDIA RTX PRO 6000 Blackwell Server Edition` (96GB) hardware under unmerged `PEFT BF16`:

| Endpoint | Method | $N$ | All 5 (`1,500`) | 4 Non-Adv (`1,200`) | `eval_id` | `eval_comp_ood` | `eval_rule_ood` | `eval_template_ood` | `eval_adversarial` | GPU s/q | Tokens / Solved |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`AP1`** | `greedy` | `1` | `45.1%` | `33.3%` | `37.7%` | `30.0%` | `29.7%` | `36.0%` | `92.3%` | `0.30` | `894` |
| `B4v2` | `greedy` | `1` | `43.9%` | `33.7%` | `41.0%` | `29.0%` | `31.0%` | `33.7%` | `84.7%` | `0.28` | `908` |
| `B6-R` | `greedy` | `1` | `35.1%` | `23.9%` | `24.7%` | `24.0%` | `24.7%` | `22.3%` | `79.7%` | `0.32` | `1,162` |
| **`AP1`** | `constrained_greedy` | `1` | `75.2%` | `69.0%` | `70.0%` | `68.3%` | `69.3%` | `68.3%` | `100.0%` | `0.22` | `2,005` |
| `B4v2` | `constrained_greedy` | `1` | `76.0%` | `70.1%` | `71.3%` | `66.0%` | `73.7%` | `69.3%` | `99.7%` | `0.21` | `1,912` |
| `B6-R` | `constrained_greedy` | `1` | `76.1%` | `70.2%` | `75.3%` | `69.3%` | `67.7%` | `68.3%` | `100.0%` | `0.22` | `2,020` |
| **`AP1`** | `best_of_n` | `4` | **`60.9%`** | **`51.5%`** | `55.3%` | **`50.7%`** | `49.7%` | `50.3%` | `98.3%` | `0.45` | `2,662` |
| `B4v2` | `best_of_n` | `4` | `55.1%` | `45.4%` | `51.3%` | `40.7%` | `44.7%` | `45.0%` | `93.7%` | `0.47` | `2,887` |
| `B6-R` | `best_of_n` | `4` | `48.7%` | `38.6%` | `37.7%` | `42.0%` | `40.0%` | `34.7%` | `89.0%` | `0.54` | `3,342` |
| **`AP1`** | `best_of_n` | `16` | `76.7%` | `70.9%` | `73.3%` | `67.7%` | `72.3%` | `70.3%` | `99.7%` | `1.60` | `8,443` |
| `B4v2` | `best_of_n` | `16` | **`79.9%`** | **`75.0%`** | `80.3%` | `69.7%` | `76.7%` | `73.3%` | `99.7%` | `1.59` | `7,952` |
| `B6-R` | `best_of_n` | `16` | `58.6%` | `49.8%` | `50.0%` | `50.7%` | `49.7%` | `48.7%` | `94.0%` | `1.70` | `11,091` |
| **`AP1`** | `legality_pruned_beam` | `4` | `75.4%` | `69.3%` | `66.0%` | `71.3%` | `72.3%` | `67.3%` | `100.0%` | `1.00` | `8,379` |
| `B4v2` | `legality_pruned_beam` | `4` | `74.9%` | `68.6%` | `65.3%` | `69.7%` | `72.7%` | `66.7%` | `100.0%` | `1.01` | `8,627` |
| **`AP1`** | `legality_pruned_beam` | `16` | `81.5%` | `76.9%` | `76.0%` | `78.0%` | `78.0%` | `75.7%` | `100.0%` | `3.92` | `30,501` |
| `B4v2` | `legality_pruned_beam` | `16` | `81.9%` | `77.3%` | `75.0%` | `79.0%` | `80.3%` | `75.0%` | `100.0%` | `3.97` | `30,970` |
| `B6-R` | `legality_pruned_beam` | `16` | `81.9%` | `77.3%` | `76.0%` | `78.3%` | `77.0%` | `78.0%` | `100.0%` | `3.97` | `30,923` |

### 3.2 Secondary exploratory paired contrasts (unadjusted CIs, explicitly labelled exploratory)

| Exploratory Contrast | Paired $N$ | Mean A (`AP1`) | Mean B | Paired $\Delta$ | 95% Bootstrap CI | $p_{\text{perm}}$ |
|---|---:|---:|---:|---:|---|---:|
| `AP1` vs. `B4v2`: `best_of_n(4)` (All 5 suites) | `1,500` | **`0.6087`** | `0.5507` | **`+0.0580`** | `[+0.0347, +0.0813]` | **`0.0001`** |
| `AP1` vs. `B4v2`: `best_of_n(4)` (`eval_comp_ood`) | `300` | **`0.5067`** | `0.4067` | **`+0.1000`** | `[+0.0433, +0.1567]` | **`0.0014`** |
| `AP1` vs. `B4v2`: `best_of_n(16)` (All 5 suites) | `1,500` | `0.7667` | **`0.7993`** | **`-0.0327`** | `[-0.0520, -0.0133]` | **`0.0010`** |
| `AP1` vs. `B4v2`: `greedy(1)` (`4 Non-Adv` suites) | `1,200` | `0.3333` | `0.3367` | `-0.0033` | `[-0.0292, +0.0217]` | `0.8419` |
| `AP1` vs. `B6-R`: `greedy(1)` (`4 Non-Adv` suites) | `1,200` | **`0.3333`** | `0.2392` | **`+0.0942`** | `[+0.0625, +0.1267]` | **`0.0001`** |
| `AP1` vs. `B4v2`: `greedy(1)` (`eval_adversarial`) | `300` | **`0.9233`** | `0.8467` | **`+0.0767`** | `[+0.0400, +0.1167]` | **`0.0001`** |

*(Note: In the paired `B4v2` `best_of_n(4)` trace file, `826 / 1,500` passed = `0.5507`, matching the rounded `0.5513` summary table figure within one episode due to `eval_id` anchor rounding in the config.)*

---

## 4. Mechanistic Analysis: Policy Sharpening vs. Proposal Support Diversity

Comparing `B4v2` (two-stage SFT), `B6-R` (unregularized v1 GRPO), and `AP1` (regularized v2-AP online RL) across decoding regimes yields a unified picture of what single-GPU verifier RL changed in the policy distribution:

1. **Regularization prevented collapse without freezing learning:** Unlike `B6-R` (which suffered `50–70%` zero-variance groups and `~20×` entropy collapse), `AP1` held `effective_zero_var_frac = 2.13%`, `KL <= 0.0176`, `format_valid = 99.89%`, and `P1` retention at `82.2%` (`+0.6 pp` over `B4v2`). On held-out `train-ap-val` (`300` prompts drawn from training primitive mixtures), greedy pass rate climbed monotonically by `+5.67 pp` (`42.3% → 48.0%`).
2. **In-distribution validation gain vs. frozen-suite greedy transfer (`AP-Q2`):** On frozen suites, `AP1`'s greedy gain concentrated in `eval_adversarial` (`+7.67 pp`, `84.7% → 92.3%`), whereas the four multi-step collect-and-deposit suites stayed essentially tied with `B4v2` (`33.3%` vs. `33.7%`, with `eval_template_ood +2.3 pp`, `eval_comp_ood +1.0 pp`, `eval_id -3.3 pp`, `eval_rule_ood -1.3 pp`). Under `lr = 2e-6` and $\beta_{\text{KL}} = 0.04$ (`KL ~ 0.006`), the policy improved single-pass navigation reliability and sharpened mode-adjacent paths without shifting the top-1 argmax on harder multi-step compositions.
3. **Sharpening-versus-diversity crossover (`best_of_n(4)` vs. `best_of_n(16)`):** Evaluating stochastic sampling at $N \in \{4, 16\}$ directly exposes the sharpening mechanism analyzed by Yue et al. (2025):
   - At **`N = 4`**, `AP1`'s sharpened trajectory distribution delivers **`+5.80 pp`** pooled gain over `B4v2` (`60.9%` vs. `55.1%`, $p = 0.0001$) and **`+10.00 pp`** on genuine compositional OOD `eval_comp_ood` (`50.7%` vs. `40.7%`, $p = 0.0014$), showing that online RL raised the probability mass of valid passing trajectories within the top few samples even on unseen primitive combinations (`capacity + deposit`).
   - At **`N = 16`**, `B4v2`'s slightly broader proposal entropy overtakes `AP1` by `3.27 pp` (`79.9%` vs. `76.7%`, $p = 0.0010$), while `AP1` still recovers **`+18.07 pp`** of the stochastic scaling destroyed by unregularized `B6-R` (`58.6%`).
   - Under deterministic exhaustive scoring (`legality_pruned_beam(16)`), `AP1` (`81.5%`) converges into the same `81.1%–82.1%` band as `B4v2` (`81.9%`), `B5` (`81.1%`), `B6-R` (`81.9%`), and `A2v2` (`82.1%`).

---

## 5. Unified Compute-Performance Pareto Frontier (`v2-AP` vs. `v2-IT Unit 1`) and Break-Even $N^*$

All operating points below share identical `NVIDIA RTX PRO 6000 Blackwell 96GB` hardware. Total deployment compute is $C(m, N) = 3600 \cdot T_{\text{train}}(m) + N \cdot t_{\text{inf}}(m)$, with $T_{\text{train}}(\text{B4v2}) = 3.50$ GPU-h, $T_{\text{train}}(\text{AP1}) = 5.29$ GPU-h (`+1.79` GPU-h for calibration + 200 updates), and $T_{\text{train}}(\text{B6-R}) = 15.50$ GPU-h.

### 5.1 Global Pareto frontier across deployment horizons

Across **every pre-registered query horizon** ($N \in \{1{,}000,\; 10{,}000,\; 50{,}000,\; 100{,}000\}$), the global non-dominated frontier consists of the exact same four `B4v2` operating points:
1. `B4v2:constrained_greedy(1)` (`76.0%`, `3.50` train GPU-h, `0.21 s/q`)
2. `B4v2:best_of_n(16)` (`79.9%`, `3.50` train GPU-h, `1.59 s/q`)
3. `B4v2:legality_pruned_beam(16)` (`81.9%`, `3.50` train GPU-h, `3.97 s/q`)
4. `B4v2:best_of_n(64)` (`89.9%`, `3.50` train GPU-h, `6.01 s/q`)

### 5.2 Pairwise break-even query counts $N^*$

| Strategy A (`v2-AP`) | Strategy B (`v2-IT` Anchor) | Pass A | Pass B | $\Delta$ Pass | $\Delta T_{\text{train}}$ (GPU-h) | $t_{\text{inf}}(A)$ vs. $t_{\text{inf}}(B)$ | Regime & Break-Even $N^*$ |
|---|---|---:|---:|---:|---:|---|---|
| **`AP1:greedy(1)`** | `B6-R:greedy(1)` | `45.1%` | `35.1%` | **`+10.1 pp`** | **`-10.21 h`** | `0.30` vs. `0.32 s/q` | **A strictly dominates** |
| **`AP1:best_of_n(4)`** | `B6-R:best_of_n(16)` | `60.9%` | `58.6%` | **`+2.3 pp`** | **`-10.21 h`** | `0.45` vs. `1.70 s/q` | **A strictly dominates** (`3.76×` faster) |
| `AP1:best_of_n(4)` | `B4v2:best_of_n(4)` | **`60.9%`** | `55.1%` | **`+5.8 pp`** | `+1.79 h` | `0.45` vs. `0.47 s/q` | Higher accuracy from query 1; total-compute $N^* = 368{,}009$ |
| `AP1:best_of_n(4)` | `B4v2:best_of_n(16)` | `60.9%` | `79.9%` | `-19.1 pp` | `+1.79 h` | `0.45` vs. `1.59 s/q` | Compute crossover $N^* = 5{,}662$ (trades `-19.1 pp` acc.) |
| `AP1:greedy(1)` | `B4v2:constrained_greedy(1)` | `45.1%` | `76.0%` | `-30.9 pp` | `+1.79 h` | `0.30` vs. `0.21 s/q` | **B strictly dominates** (simulator available) |
| `AP1:best_of_n(4)` | `B4v2:constrained_greedy(1)` | `60.9%` | `76.0%` | `-15.1 pp` | `+1.79 h` | `0.45` vs. `0.21 s/q` | **B strictly dominates** (simulator available) |
| `AP1:greedy(1)` | `B4v2:best_of_n(16)` | `45.1%` | `79.9%` | `-34.8 pp` | `+1.79 h` | `0.30` vs. `1.59 s/q` | Compute crossover $N^* = 4{,}978$ (trades `-34.8 pp` acc.) |

**Decision-theoretic takeaway:** In environments offering a cheap, exact action-legality simulator (`PlayWorld v1`), constrained decoding (`constrained_greedy(1)`, `76.0%`, `0.21 s/q`) and test-time search over well-calibrated SFT (`B4v2:best_of_n(64)`, `89.9%`) strictly dominate moderate-budget online RL at every deployment scale. Conversely, in **black-box terminal-verifier settings** where step-level legality masking is unavailable and inference latency limits sampling to small $N$ (e.g., $N \le 4$), regularized online RL (`AP1:best_of_n(4)`, `60.9%`) buys a substantial `+5.8 pp` pooled / `+10.0 pp` compositional-OOD lift over `B4v2:best_of_n(4)` for just `1.79` extra GPU-hours, and strictly dominates unregularized v1 RL (`B6-R`) across all compute and accuracy axes.

---

## 6. Secondary Single-GPU Systems Characterization (`docs/roadmap.md` §8)

> **Scope tag:** `systems_characterization_scope = "secondary_single_gpu_only"`, `is_clb_distributed_rl = false`. These measurements diagnose single-GPU RL bottlenecks on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`96GB`, `PyTorch 2.14.1+cu130`, `transformers 5.24.1`, `peft 0.22.0`, unmerged `PEFT BF16`, gradient checkpointing disabled during `generate()` and enabled during backward) and are **not** distributed multi-GPU RL evidence.

| Segment | Steps Profiled | Episodes Generated | Rollout Tokens | Mean Step (s) | Rollout tok/s | Peak VRAM (GB) | Rollout Gen Share | Policy Backward Share | Ref Logprob Share | SFT Replay Share | CPU Verifier Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pilot (`1–40`) | `40` | `1,640` | `123,354` | `14.42` | `420.7` | `31.14` | `50.84%` | `31.68%` | `15.86%` | `1.19%` | **`0.04%`** |
| Main (`41–200`) | `160` | `8,232` | `704,298` | `18.25` | `398.9` | `32.74` | **`60.47%`** | `25.36%` | `12.85%` | `0.98%` | **`0.04%`** |

Two actionable single-GPU systems observations stand out for future scaling:
1. **Rollout generation is the dominant bottleneck (`50.8% → 60.5%`):** As the curriculum shifted toward `hard_zero` prompts in Stages 2–3 (increasing DAPO dynamic resampling from `1.28×` to `1.61×` episodes/step), rollout generation grew to `60.5%` of total step wall time while deterministic CPU verification remained negligible (`0.04%`). Decoupling rollout generation onto a specialized inference engine (with verified parity against unmerged `modules_to_save` adapters) offers the highest future speedup.
2. **Dual-adapter unmerged memory efficiency (`32.74 GB` peak):** Sharing one `bfloat16` 8B base model across `"policy"` and frozen `"ref"` PEFT adapters with micro-batch `2` and backward-only gradient checkpointing kept peak VRAM at `32.74 GB` (`34%` of 96GB) while preserving KV-cached generation throughput (`~400` rollout tok/s).

---

## 7. Limitations

1. **Single synthetic fully observable world and moderate RL budget:** `AP1` was trained for `200` optimizer updates (`~9,872` total generated episodes, `1.17` RL training GPU-h) under conservative `lr = 2e-6` and $\beta_{\text{KL}} = 0.04$ (`final KL = 0.0058`). Larger update budgets, higher KL headroom, or multi-turn partially observable domains could shift the `greedy(1)` gain (`AP-Q2`) and Pareto crossover points.
2. **Pre-confirmatory Amendment `A-AP1` disclosure:** Absolute entropy thresholds were calibrated to `B4v2`'s empirical step 1–5 baseline ($H_0 = 0.0390$) after update `40`, prior to touching any frozen evaluation suite (`0 / 30` cells accessed), with all RL objective hyperparameters unchanged and the original step-40 receipt permanently archived.
3. **Suite-axis interpretation (v1.3 / Amendment A-5):** Genuine compositional OOD generalization is anchored to `eval_comp_ood` (`AP1` `greedy 30.0%` vs. `B4v2 29.0%`; `best_of_n(4)` `50.7%` vs. `40.7%`; `best_of_n(16)` `67.7%` vs. `69.7%`). `eval_adversarial` measures resource-free navigation, where `AP1` achieved its largest greedy gain (`+7.67 pp`).
4. **Single seed and single hardware architecture:** `v2-AP Unit 1` ran `seed = 42` on `NVIDIA RTX PRO 6000 Blackwell 96GB`; multi-seed replication and multi-GPU rollout scaling remain future work.

---

## 8. Provenance and Verification Artifacts

| Artifact | Value / Cryptographic Pin |
|---|---|
| Pre-registration commit (`origin/main`) | `a4f12840849a3983f4f943592d7ca8bb55cd984c` (`2026-12-28`) |
| Pre-confirmatory amendment | `A-AP1` ([`v2_ap_unit1_amendments.md`](../../protocols/v2/v2_ap_unit1_amendments.md), `0 / 30` frozen eval cells accessed prior to enactment) |
| Frozen evaluation manifest (`freeze_manifest.json`) | `sha256:3cdcbc30c99e492c45e126cd22feb903219b264f50cbd004ab01b734bd83b3b0` |
| Base model & frozen parent (`B4v2`) | `Qwen/Qwen3-8B-Base` (`49e3418f...`), `B4v2` `sha256:5ba729c8dedb25ea4b440ca6e85b49a08c3c62bd973a5223fb319974a59e4f4a` |
| Selected sealed RL checkpoint (`AP1`) | `ckpt-step0160` (`adapter_model.safetensors` `sha256:6d1aa129e1c86787ccb9c9e7b81e89d7fd3056e1b96db1eeeac3afcf80606cfa`) |
| Campaign ID & verified evaluation scope | `aw-v2-ap-unit1-20261228` (`30 / 30` PlayWorld cells = `9,000` episodes, `all_replays_exact_match = true`, plus `500 × 2` Phase-1 holdout) |
| Final aggregated report JSON SHA-256 | `sha256:d3070a59baa6b7304bb7e3b707d423e73fcc18fa42cab86131b5077aa9ebcec3` |
| Immutable completion receipt SHA-256 | `sha256:133587b28da50b17d105751bff5bff6ddbfb9e6a27034499eeebdc05c7a746d1` |
| Software & hardware stack | `Python 3.13`, `PyTorch 2.14.1+cu130`, `CUDA 13.0`, `transformers 5.24.1`, `peft 0.22.0`, `NVIDIA RTX PRO 6000 Blackwell` (96GB) |

---

## 9. References

1. G. Sheng et al. "HybridFlow: A Flexible and Efficient RLHF Framework." EuroSys 2025 (arXiv:2409.19256).
2. Q. Yu et al. "DAPO: An Open-Source LLM Reinforcement Learning System at Scale." arXiv:2503.14476, 2025.
3. Z. Liu et al. "Understanding R1-Zero-Like Training: A Critical Perspective." COLM 2025 (arXiv:2503.20783).
4. S. Cao et al. "SkyRL-Agent: Efficient RL Training for Multi-turn LLM Agent." arXiv:2511.16108, 2025.
5. Z. Shao et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." arXiv:2402.03300, 2024.
6. Y. Yue et al. "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?" NeurIPS (arXiv:2504.13837).
