# Protocol v2-IT (Unit 1) Technical Report: Decision-Time Computation over Partial Plans Across Frozen Post-Training Recipes

**Date:** 2026-12-21.
**Protocol:** `v2-IT` Unit 1 ([pre-registration](../../protocols/v2/v2_it_unit1_registration.md), frozen prior to execution at commit `eb8badd9ea4bfd70664ab62090cb696e9c0a6e07`).
**Companion formal note:** [Exact Binary-Verifier GRPO and Sequential Monte Carlo in One Feynman–Kac Notation](v2-it-feynman-kac-formal-note.md).
**Configuration:** [`configs/protocols/v2_it/unit1_playworld_v1.yaml`](../../../configs/protocols/v2_it/unit1_playworld_v1.yaml).
**Campaign record:** `aw-v2-it-unit1-full-20261216` (`275 / 275` cells, `82,500` evaluated episodes, `1,385,947,104` total tokens, `61.226` recorded inference GPU-hours on single `NVIDIA RTX PRO 6000 Blackwell Server Edition` 96GB; `100%` exact independent CPU replay verification).

> **Scope, novelty framing, and separation from `v2.0-CLB`:** This study is a controlled replication and extension of inference-time search and sequential Monte Carlo (SMC) steering in an exactly verifiable synthetic planning world (`PlayWorld v1`); it makes no claim of algorithmic novelty. Zero model weights were trained, zero `v2.0-CLB` checkpoints or suites were touched, and no result in this report enters `v2.0-CLB` evaluation or gate adjudication ([`experiment_protocol_v2.0-CLB.md`](../../protocols/v2/experiment_protocol_v2.0-CLB.md) §22). All five frozen PlayWorld v1 evaluation suites are interpreted strictly by their code-audited axes under [Technical Report v1.3](../v1/axiom-world-tech-report-v1.md) and [v1 Amendment A-5](../../protocols/v1/amendments.md).

---

## 1. Executive Summary

Holding both model weights and PlayWorld v1 dynamics strictly fixed, Protocol v2-IT Unit 1 evaluated **5 frozen model strata** (`B4v2`, `B5`, `B6-R`, `A2v2`, `C2_instruct`) across **5 matched non-privileged decision-time methods** (`greedy`, `constrained_greedy`, `best_of_n`, `legality_pruned_beam`, `smc`) plus an explicitly labelled privileged upper reference (`smc_privileged_bfs`) on all **5 frozen PlayWorld v1 suites** (`1,500` paired episodes per method cell; `82,500` episodes total across `275` grid cells).

### 1.1 Pre-registered confirmatory verdict (Primary Holm–Bonferroni family, `N = 1,500` paired)

Every primary confirmatory contrast was evaluated using `10,000`-resample paired bootstrap `95%` confidence intervals and `10,000`-iteration two-sided paired sign-flip permutation tests (`seed = 42`), with Holm–Bonferroni multiplicity control at family-wise $\alpha = 0.05$:

| Contrast ID | Comparison (All 5 frozen suites, $N = 1,500$) | Mean A | Mean B | Paired $\Delta$ (A − B) | 95% Paired Bootstrap CI | $p_{\text{perm}}$ | $p_{\text{Holm}}$ | Pre-registered Verdict |
|---|---|---:|---:|---:|---|---:|---:|---|
| **`Q1`** | `B4v2`: `smc(16)` vs. `best_of_n(16)` | `0.7200` | `0.7993` | **`-0.0793`** | `[-0.1027, -0.0573]` | `0.0001` | **`0.0005`** | **Falsified (opposite direction)** |
| **`Q2`** | `B4v2`: `smc(16)` vs. `legality_pruned_beam(16)` | `0.7200` | `0.8187` | **`-0.0987`** | `[-0.1240, -0.0740]` | `0.0001` | **`0.0005`** | **Falsified (opposite direction)** |
| **`Q3`** | `B4v2`: `smc(16)` vs. `greedy(1)` | `0.7200` | `0.4387` | **`+0.2813`** | `[+0.2573, +0.3047]` | `0.0001` | **`0.0005`** | **Confirmed** |
| **`Q4`** | $\Delta_{\text{SMC16}}$: `B4v2` vs. `B6-R` | `+0.2813` | `+0.1653` | **`+0.1160`** | `[+0.0853, +0.1460]` | `0.0001` | **`0.0005`** | **Confirmed** |
| **`Q5`** | $\Delta_{\text{SMC16}}$: `B4v2` vs. `A2v2` | `+0.2813` | `+0.3027` | **`-0.0213`** | `[-0.0533, +0.0113]` | `0.2133` | `0.2133` | **Not significant** (absolute pass rate still favors `B4v2`) |

### 1.2 Core empirical conclusions

1. **Pre-registered predictions `Q1` and `Q2` were cleanly falsified on well-calibrated `B4v2`, revealing a proposal-quality regime crossover:** On `B4v2`, independent full-plan `best_of_n(16)` (`79.9%`, `1.59 s/query`) and deterministic `legality_pruned_beam(16)` (`81.9%`, `3.97 s/query`) both significantly outperformed step-synchronous `smc(16)` (`72.0%`, `3.48 s/query`). Scaling `best_of_n` to $N = 64$ reached **`89.9%`** across all five suites (**`87.3%`** across the four non-adversarial multi-step suites, **`85.0%`** on genuine compositional OOD `eval_comp_ood`) in `6.01 s/query`, beating `smc(64)` (`79.2%`, `13.76 s/query`) by `+10.7 pp` at less than half the latency. Conversely, on weak, poorly terminated `A2v2`, step-synchronous `smc(16)` **outperformed** `best_of_n(16)` by **`+9.5 pp`** (`57.4%` vs. `47.9%`) while running `1.7×` faster (`3.86` vs. `6.43 s/query`), and outperformed `best_of_n(4)` by **`+17.7 pp`** (`38.2%` vs. `20.5%`). Incremental legality-weighted SMC wins over independent Best-of-$N$ specifically in the high per-step failure / runaway-generation regime, not when single-pass rollouts are already well-formed.
2. **Double dissociation of GRPO entropy collapse (`Q4` confirmed + deterministic recovery):** As predicted by the companion [Feynman–Kac formal note](v2-it-feynman-kac-formal-note.md), `B6-R`'s documented policy entropy collapse (`0.15 → 0.008` nats/token) sharply suppressed stochastic decision-time scaling relative to `B4v2`: `B6-R` trailed `B4v2` by `-20.4 pp` under `smc(16)` (`51.6%` vs. `72.0%`, with `3.7×` higher full-particle collapse on `eval_id`: `25.7%` vs. `7.0%`) and by `-21.3 pp` under `best_of_n(16)` (`58.6%` vs. `79.9%`). Yet under deterministic exhaustive legal-action scoring (`constrained_greedy(1)` `76.1%` vs. `76.0%`; `legality_pruned_beam(16)` **`81.9%` vs. `81.9%`**), `B6-R` recovered completely to exact parity with `B4v2`. Unregularized binary-verifier GRPO collapsed stochastic sampling support rather than erasing the model's underlying relative ordering over legal actions.
3. **Massive latent competence in supervised `B4v2` (`Q3`) and compute dominance over v1 GRPO:** Fixed two-stage SFT (`B4v2`, `3.5` training GPU-h) already supports `76.0%` pass rate under `constrained_greedy(1)` (`0.21 s/query` — faster than unconstrained `greedy` at `0.28 s/query`) and `89.9%` under `best_of_n(64)`. Consequently, `B4v2` with `constrained_greedy(1)` strictly dominates `B6-R` `greedy(1)` (`35.1%`, `15.5` training GPU-h, `0.32 s/query`) on pass rate (`+40.9 pp`), training compute (`12.0 GPU-h` saved), and inference latency (`-0.11 s/query`) simultaneously. Even `B4v2` `best_of_n(16)` (`79.9%`, `+44.9 pp` over `B6-R` greedy) retains net total-compute savings over `B6-R` for up to **`34,053` queries**.
4. **Pre-grid serving parity gate prevented a `-9.7 pp` silent regression:** Before running any evaluation cell, the mandatory Phase 1 serving equivalence check (§3.1) detected that PEFT `merge_and_unload()` degraded `B4v2` (`40.3% → 30.7%`, `-9.7 pp`) and `B5` (`38.7% → 29.0%`, `-9.7 pp`) on checkpoints carrying `modules_to_save: [lm_head, embed_tokens]`. The gate failed closed and locked all `275` cells to exact unmerged `PEFT BF16`.
5. **Trace-verified failure mechanisms on untuned thinking-instruct (`C2_instruct`):** Off-the-shelf `Qwen/Qwen3-8B` (`3`-shot, `0.0` task training GPU-h) exhibited three distinct architectural failure modes documented directly from raw traces: (i) `<think>` preamble truncation under fixed `768`-token budgets (`greedy(1)` `20.9%` overall, `276 / 300` `gate_failed:malformed_json` on `eval_id`), partially recovered by `best_of_n(16)` (`53.9%`); (ii) `100%` step-0 particle collapse under action-delimited `SMC` (`0.0%` at $N \in \{4, 16\}$) because every particle spent its `56`-token action window inside `<think>...` before emitting JSON; and (iii) severe short-token repetition collapse under unnormalized `legality_pruned_beam(4)` (`32.2%` vs. `constrained_greedy(1)` **`75.3%`**), where 4-token `{"type":"REST"}` actions outscored longer `MOVE`/`COLLECT`/`DEPOSIT` actions and filled the beam with `REST` loops.

---

## 2. Protocol Execution, Pre-Grid Gates, and Integrity Verification

### 2.1 Strict pre-registration ordering and frozen inputs
- **Registration anchor:** Commit `eb8badd9ea4bfd70664ab62090cb696e9c0a6e07` was pushed to `origin/main` on `2026-12-16 08:34:55 KST`, strictly prior to the first GPU runtime allocation (`2026-12-16 08:36:56 KST`).
- **Frozen evaluation manifest:** Every cell verified `data/v1/eval_suites/freeze_manifest.json` fail-closed against `sha256:3cdcbc30c99e492c45e126cd22feb903219b264f50cbd004ab01b734bd83b3b0` (`5 suites × 300 episodes = 1,500 episodes`, seed `42`).
- **Hardware and serving uniformity:** All `275` cells executed on single `NVIDIA RTX PRO 6000 Blackwell Server Edition` (96GB) GPUs (`PyTorch 2.14.1+cu130`, `CUDA 13.0`, `transformers 5.24.1`, `peft 0.22.0`, `bfloat16`, `sdpa`, pinned engine tag `v3_beam32_batch128`). For `C2_instruct` (`few_shot_k = 3`, ~3.6× longer prompt context), micro-batch dimensions were scaled from `(target_batch_size=128, target_beam_batch=48)` to `(64, 12)` with `expandable_segments:True` to keep KV-cache allocation safely within 96GB (`41–47 GiB` peak) without altering search semantics, prompts, seeds, or verification logic; effective batch parameters are recorded per cell manifest.
- **Independent CPU replay verification:** Every one of the `275` cells (`82,500` episode traces) was re-verified independently on CPU through `default_playworld_verifier()` prior to atomic persistence, achieving **`all_replays_exact_match = true`** (`0` mismatches across `82,500` episodes).

### 2.2 Phase 1: Mandatory serving equivalence gate (`300` train-family parity episodes)
Per registration §3.1, greedy decoding (`max_new_tokens = 768`) was compared between authoritative unmerged `PEFT BF16` (`merge_adapter = False`) and `merge_and_unload()` (`merge_adapter = True`) on 300 disjoint training-family episodes for all three `modules_to_save: [lm_head, embed_tokens]` endpoints:

| Endpoint | Adapter SHA-256 (prefix) | Unmerged `PEFT BF16` Pass (`n = 300`) | `merge_and_unload()` Pass (`n = 300`) | $|\Delta|$ | Verdict Agreement | Exact Text Agreement | Gate (`|\Delta| \le 0.01`) |
|---|---|---:|---:|---:|---:|---:|:-:|
| **`B4v2`** | `5ba729c8...` | `121 / 300` (`40.33%`, `0` trunc.) | `92 / 300` (`30.67%`, `3` trunc.) | **`0.0967`** | `82.33%` | `59.33%` | **FAIL** |
| **`B5`** | `78cce75d...` | `116 / 300` (`38.67%`, `0` trunc.) | `87 / 300` (`29.00%`, `0` trunc.) | **`0.0967`** | `83.00%` | `61.33%` | **FAIL** |
| **`B6-R`** | `a1c4bcad...` | `61 / 300` (`20.33%`, `0` trunc.) | `57 / 300` (`19.00%`, `0` trunc.) | **`0.0133`** | `91.33%` | `58.33%` | **FAIL** |

All three endpoints exceeded the `0.01` equivalence tolerance under `merge_and_unload()`. Consistent with the fail-closed gate specification, `merge_adapter` was locked to `False` across every adapter stratum (`B4v2`, `B5`, `B6-R`, `A2v2`) for the entire campaign.

### 2.3 Phase 2: Train-family decoding tuning (`<= 3` configurations, zero frozen-suite access)
Decoding temperature for stochastic methods (`best_of_n`, `smc`, `smc_privileged_bfs`) was tuned strictly on `60` disjoint training-family episodes using `B4v2` under `smc(N = 16)` (`top_p = 0.95`, `ess_threshold = 0.5`):

| Configuration (`temperature`) | Train-Family Pass (`n = 60`) | Mean Verifier Score | Elapsed GPU Time | Decision |
|---|---:|---:|---:|---|
| `T = 0.6` | `43 / 60` (`71.67%`) | `0.7758` | `561.3 s` | Rejected |
| `T = 0.8` | `49 / 60` (`81.67%`) | `0.8417` | `634.3 s` | Rejected |
| **`T = 1.0`** | **`50 / 60` (`83.33%`)** | **`0.8825`** | `649.2 s` | **Selected & frozen** |

The frozen configuration (`temperature = 1.0`, `top_p = 0.95`, `ess_threshold = 0.5`) was applied identically across all `275` frozen-suite cells without post-hoc retuning.

---

## 3. Complete Quantitative Results Across All 5 Fixed-Model Strata

### 3.1 Full 275-cell summary table

All pass rates are reported over all five frozen suites pooled (`All 5`, `1,500` episodes), the four multi-step collect-and-deposit suites (`4 Non-Adv`, `1,200` episodes), and each individual `300`-episode suite (`eval_id`, `eval_comp_ood`, `eval_rule_ood`, `eval_template_ood`, `eval_adversarial`). Recall from [v1.3 / Amendment A-5](../../protocols/v1/amendments.md) that `eval_template_ood` is an additional in-distribution draw, `eval_comp_ood` and `eval_rule_ood` are genuine compositional-OOD draws (`capacity + deposit`), and `eval_adversarial` is resource-free `reach_location` navigation.

| Stratum | Method | $N$ | All 5 (`1,500`) | 4 Non-Adv (`1,200`) | `eval_id` | `eval_comp_ood` | `eval_rule_ood` | `eval_template_ood` | `eval_adversarial` | GPU s/q | Tokens / Solved | Mean Min ESS/N |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B4v2`** | `greedy` | `1` | `43.9%` | `33.7%` | `41.0%` | `29.0%` | `31.0%` | `33.7%` | `84.7%` | `0.28` | `908` | — |
| `B4v2` | `constrained_greedy` | `1` | `76.0%` | `70.1%` | `71.3%` | `66.0%` | `73.7%` | `69.3%` | `99.7%` | `0.21` | `1,912` | — |
| `B4v2` | `best_of_n` | `4` | `55.1%` | `45.4%` | `51.3%` | `40.7%` | `44.7%` | `45.0%` | `93.7%` | `0.47` | `2,887` | — |
| `B4v2` | `best_of_n` | `16` | `79.9%` | `75.0%` | `80.3%` | `69.7%` | `76.7%` | `73.3%` | `99.7%` | `1.59` | `7,952` | — |
| `B4v2` | `best_of_n` | `32` | `85.7%` | `82.1%` | `85.0%` | `80.0%` | `82.3%` | `81.0%` | `100.0%` | `3.07` | `14,833` | — |
| `B4v2` | `best_of_n` | `64` | **`89.9%`** | **`87.3%`** | **`89.3%`** | **`85.0%`** | **`88.0%`** | **`87.0%`** | **`100.0%`** | `6.01` | `28,282` | — |
| `B4v2` | `legality_pruned_beam` | `4` | `74.9%` | `68.6%` | `65.3%` | `69.7%` | `72.7%` | `66.7%` | `100.0%` | `1.01` | `8,627` | — |
| `B4v2` | `legality_pruned_beam` | `16` | `81.9%` | `77.3%` | `75.0%` | `79.0%` | `80.3%` | `75.0%` | `100.0%` | `3.97` | `30,970` | — |
| `B4v2` | `legality_pruned_beam` | `32` | `85.9%` | `82.3%` | `82.3%` | `84.3%` | `84.3%` | `78.3%` | `100.0%` | `7.70` | `57,960` | — |
| `B4v2` | `smc` | `4` | `55.9%` | `46.7%` | `50.0%` | `40.0%` | `48.7%` | `48.0%` | `92.7%` | `0.80` | `12,068` | `0.468` |
| `B4v2` | `smc` | `16` | `72.0%` | `66.2%` | `67.7%` | `62.0%` | `70.0%` | `65.3%` | `95.0%` | `3.48` | `41,603` | `0.492` |
| `B4v2` | `smc` | `32` | `75.5%` | `69.8%` | `74.0%` | `64.3%` | `75.0%` | `66.0%` | `98.3%` | `6.93` | `80,177` | `0.494` |
| `B4v2` | `smc` | `64` | `79.2%` | `74.7%` | `78.3%` | `70.7%` | `80.3%` | `69.3%` | `97.3%` | `13.76` | `154,534` | `0.499` |
| `B4v2` | `smc_privileged_bfs` *(ref.)* | `4` | `56.7%` | `47.8%` | `52.3%` | `40.0%` | `51.3%` | `47.3%` | `92.7%` | `0.83` | `12,299` | `0.466` |
| `B4v2` | `smc_privileged_bfs` *(ref.)* | `16` | `72.1%` | `66.3%` | `69.0%` | `62.3%` | `71.3%` | `62.7%` | `95.0%` | `3.51` | `42,330` | `0.481` |
| **`B5`** | `greedy` | `1` | `43.4%` | `33.7%` | `38.0%` | `29.7%` | `31.7%` | `35.3%` | `82.3%` | `0.29` | `926` | — |
| `B5` | `constrained_greedy` | `1` | `75.5%` | `69.5%` | `72.3%` | `65.7%` | `70.3%` | `69.7%` | `99.7%` | `0.22` | `1,956` | — |
| `B5` | `best_of_n` | `4` | `58.2%` | `49.2%` | `53.7%` | `45.7%` | `49.7%` | `48.0%` | `94.0%` | `0.43` | `2,758` | — |
| `B5` | `best_of_n` | `16` | `79.4%` | `74.3%` | `78.7%` | `68.3%` | `76.7%` | `73.7%` | `99.7%` | `1.57` | `8,078` | — |
| `B5` | `legality_pruned_beam` | `4` | `75.3%` | `69.1%` | `66.3%` | `68.3%` | `73.3%` | `68.3%` | `100.0%` | `1.01` | `8,594` | — |
| `B5` | `legality_pruned_beam` | `16` | `81.1%` | `76.3%` | `75.0%` | `77.7%` | `77.7%` | `75.0%` | `100.0%` | `4.01` | `31,665` | — |
| `B5` | `smc` | `4` | `54.9%` | `46.7%` | `52.3%` | `40.7%` | `45.7%` | `48.0%` | `88.0%` | `0.84` | `12,989` | `0.522` |
| `B5` | `smc` | `16` | `68.1%` | `61.9%` | `65.7%` | `55.3%` | `66.7%` | `60.0%` | `92.7%` | `3.52` | `45,215` | `0.550` |
| `B5` | `smc_privileged_bfs` *(ref.)* | `4` | `57.2%` | `49.6%` | `52.7%` | `44.7%` | `51.0%` | `50.0%` | `87.7%` | `0.86` | `12,860` | `0.524` |
| `B5` | `smc_privileged_bfs` *(ref.)* | `16` | `67.9%` | `61.8%` | `65.3%` | `57.3%` | `64.7%` | `59.7%` | `92.7%` | `3.57` | `46,162` | `0.537` |
| **`B6-R`** | `greedy` | `1` | `35.1%` | `23.9%` | `24.7%` | `24.0%` | `24.7%` | `22.3%` | `79.7%` | `0.32` | `1,162` | — |
| `B6-R` | `constrained_greedy` | `1` | `76.1%` | `70.2%` | `75.3%` | `69.3%` | `67.7%` | `68.3%` | `100.0%` | `0.22` | `2,020` | — |
| `B6-R` | `best_of_n` | `4` | `48.7%` | `38.6%` | `37.7%` | `42.0%` | `40.0%` | `34.7%` | `89.0%` | `0.54` | `3,342` | — |
| `B6-R` | `best_of_n` | `16` | `58.6%` | `49.8%` | `50.0%` | `50.7%` | `49.7%` | `48.7%` | `94.0%` | `1.70` | `11,091` | — |
| `B6-R` | `legality_pruned_beam` | `4` | `76.7%` | `70.8%` | `71.7%` | `72.0%` | `69.0%` | `70.7%` | `100.0%` | `0.97` | `8,087` | — |
| `B6-R` | `legality_pruned_beam` | `16` | **`81.9%`** | **`77.3%`** | `76.0%` | `78.3%` | `77.0%` | `78.0%` | `100.0%` | `3.97` | `30,923` | — |
| `B6-R` | `smc` | `4` | `43.9%` | `33.2%` | `31.7%` | `34.7%` | `34.7%` | `31.7%` | `86.7%` | `0.90` | `17,632` | `0.539` |
| `B6-R` | `smc` | `16` | `51.6%` | `41.8%` | `41.7%` | `44.0%` | `43.7%` | `38.0%` | `90.7%` | `3.68` | `63,536` | `0.549` |
| `B6-R` | `smc_privileged_bfs` *(ref.)* | `4` | `44.1%` | `33.4%` | `31.0%` | `36.7%` | `34.7%` | `31.3%` | `87.0%` | `0.90` | `17,606` | `0.533` |
| `B6-R` | `smc_privileged_bfs` *(ref.)* | `16` | `51.6%` | `41.8%` | `42.7%` | `43.0%` | `43.3%` | `38.3%` | `90.7%` | `3.66` | `63,249` | `0.545` |
| **`A2v2`** | `greedy` | `1` | `27.1%` | `17.6%` | `18.7%` | `12.7%` | `20.0%` | `19.0%` | `65.3%` | `1.47` | `3,943` | — |
| `A2v2` | `constrained_greedy` | `1` | `61.1%` | `51.5%` | `51.3%` | `49.7%` | `54.7%` | `50.3%` | `99.3%` | `0.29` | `3,174` | — |
| `A2v2` | `best_of_n` | `4` | `20.5%` | `14.3%` | `13.7%` | `11.0%` | `15.3%` | `17.3%` | `45.3%` | `1.68` | `20,546` | — |
| `A2v2` | `best_of_n` | `16` | `47.9%` | `39.0%` | `45.3%` | `31.0%` | `37.3%` | `42.3%` | `83.7%` | `6.43` | `35,162` | — |
| `A2v2` | `legality_pruned_beam` | `4` | `75.1%` | `68.8%` | `65.0%` | `69.7%` | `71.0%` | `69.7%` | `100.0%` | `1.15` | `9,929` | — |
| `A2v2` | `legality_pruned_beam` | `16` | **`82.1%`** | **`77.7%`** | `79.0%` | `76.3%` | `79.0%` | `76.3%` | `100.0%` | `4.49` | `35,320` | — |
| `A2v2` | `smc` | `4` | `38.2%` | `29.8%` | `31.7%` | `25.3%` | `31.0%` | `31.3%` | `71.7%` | `0.89` | `17,458` | `0.299` |
| `A2v2` | `smc` | `16` | `57.4%` | `49.2%` | `54.7%` | `46.0%` | `50.3%` | `46.0%` | `90.0%` | `3.86` | `52,707` | `0.370` |
| `A2v2` | `smc_privileged_bfs` *(ref.)* | `4` | `40.0%` | `32.2%` | `33.3%` | `27.7%` | `36.0%` | `31.7%` | `71.3%` | `0.93` | `17,652` | `0.319` |
| `A2v2` | `smc_privileged_bfs` *(ref.)* | `16` | `60.4%` | `53.0%` | `58.3%` | `48.3%` | `57.7%` | `47.7%` | `90.0%` | `3.94` | `51,463` | `0.362` |
| **`C2_instruct`** | `greedy` | `1` | `20.9%` | `5.9%` | `7.7%` | `3.7%` | `5.0%` | `7.3%` | `80.7%` | `1.42` | `10,578` | — |
| `C2_instruct` | `constrained_greedy` | `1` | **`75.3%`** | **`69.2%`** | `74.7%` | `66.3%` | `69.0%` | `66.7%` | `100.0%` | `0.38` | `3,469` | — |
| `C2_instruct` | `best_of_n` | `4` | `38.1%` | `23.6%` | `25.7%` | `16.3%` | `21.7%` | `30.7%` | `96.3%` | `3.42` | `23,174` | — |
| `C2_instruct` | `best_of_n` | `16` | `53.9%` | `42.5%` | `51.0%` | `32.3%` | `38.0%` | `48.7%` | `99.3%` | `13.29` | `65,674` | — |
| `C2_instruct` | `legality_pruned_beam` | `4` | `32.2%` | `15.5%` | `10.7%` | `23.3%` | `16.3%` | `11.7%` | `99.0%` | `2.32` | `34,772` | — |
| `C2_instruct` | `legality_pruned_beam` | `16` | `44.1%` | `30.1%` | `26.3%` | `36.3%` | `32.0%` | `25.7%` | `100.0%` | `8.76` | `87,422` | — |
| `C2_instruct` | `smc` | `4` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.55` | — | `0.000` |
| `C2_instruct` | `smc` | `16` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `2.18` | — | `0.000` |
| `C2_instruct` | `smc_privileged_bfs` *(ref.)* | `4` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.55` | — | `0.000` |
| `C2_instruct` | `smc_privileged_bfs` *(ref.)* | `16` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `2.18` | — | `0.000` |

### 3.2 Pre-registered per-suite secondary contrasts (`N = 300` paired, unadjusted CIs)

Every sign across all `20` pre-registered per-suite contrasts was 100% consistent across all five frozen suites:

| Contrast Family | `eval_id` $\Delta$ (95% CI, $p$) | `eval_comp_ood` $\Delta$ (95% CI, $p$) | `eval_rule_ood` $\Delta$ (95% CI, $p$) | `eval_template_ood` $\Delta$ (95% CI, $p$) | `eval_adversarial` $\Delta$ (95% CI, $p$) |
|---|---|---|---|---|---|
| `B4v2`: `smc16` − `bon16` | `-0.1267` (`[-0.1833, -0.0700]`, `.0002`) | `-0.0767` (`[-0.1333, -0.0200]`, `.0119`) | `-0.0667` (`[-0.1167, -0.0167]`, `.0153`) | `-0.0800` (`[-0.1367, -0.0233]`, `.0103`) | `-0.0467` (`[-0.0733, -0.0233]`, `.0005`) |
| `B4v2`: `smc16` − `greedy` | `+0.2667` (`[+0.2133, +0.3200]`, `.0001`) | `+0.3300` (`[+0.2767, +0.3833]`, `.0001`) | `+0.3900` (`[+0.3333, +0.4467]`, `.0001`) | `+0.3167` (`[+0.2633, +0.3700]`, `.0001`) | `+0.1033` (`[+0.0667, +0.1433]`, `.0001`) |
| `B6-R`: `smc16` − `greedy` | `+0.1700` (`[+0.1267, +0.2167]`, `.0001`) | `+0.2000` (`[+0.1533, +0.2500]`, `.0001`) | `+0.1900` (`[+0.1433, +0.2367]`, `.0001`) | `+0.1567` (`[+0.1167, +0.2000]`, `.0001`) | `+0.1100` (`[+0.0700, +0.1500]`, `.0001`) |
| `A2v2`: `constrained` − `greedy` | `+0.3267` (`[+0.2667, +0.3867]`, `.0001`) | `+0.3700` (`[+0.3100, +0.4300]`, `.0001`) | `+0.3467` (`[+0.2833, +0.4100]`, `.0001`) | `+0.3133` (`[+0.2533, +0.3733]`, `.0001`) | `+0.3400` (`[+0.2867, +0.3967]`, `.0001`) |

---

## 4. Mechanistic Analysis and Trace-Level Findings

### 4.1 Why independent Best-of-N beat step-synchronous SMC on `B4v2` and `B5`, yet reversed on `A2v2`

Pre-registered hypotheses `Q1` and `Q2` predicted that step-synchronous SMC with `ActionLegalityPotential` would outperform terminal-only `best_of_n` and deterministic `legality_pruned_beam` at matched budgets. The data falsify both predictions on `B4v2` (`72.0%` vs. `79.9%` BoN16 and `81.9%` Beam16; `79.2%` vs. `89.9%` BoN64) and on `B5` (`68.1%` vs. `79.4%` BoN16 and `81.1%` Beam16), while **reversing sharply on `A2v2`** (`57.4%` SMC16 vs. `47.9%` BoN16; `38.2%` SMC4 vs. `20.5%` BoN4).

Three quantitative indicators from the traces explain this regime crossover:

1. **Particle lineage impoverishment vs. independent rollout diversity:** Under `B4v2`, `best_of_n` draws $N$ fully independent autoregressive trajectories in a single KV-cached pass (`1.59 s/query` at $N = 16$, `7,952` tokens per solved episode). Step-synchronous `smc` re-prefills the growing prompt+prefix at every action boundary (`41,603` tokens per solved episode, `5.2×` higher) and triggers systematic resampling (`0.57` resamples/episode on `eval_id`, `mean_min_ess_fraction = 0.492`, `10.24` mean final surviving particles). When binary legality kills a particle early, resampling clones early-legal prefixes that frequently fail to reach the terminal goal, reducing effective trajectory diversity relative to $N$ independent full rollouts. Notably, `21 / 300` (`7.0%`) `B4v2` `eval_id` episodes ended in `smc_all_particles_collapsed`, whereas `best_of_n(16)` always evaluates all `16` full trajectories.
2. **Privileged BFS guidance confirms the proposal-collapse bottleneck on `B4v2`:** Adding the privileged shortest-path BFS distance potential (`smc_privileged_bfs`, $\beta = 0.5$) moved `B4v2` `smc(16)` by only **`+0.1 pp`** (`72.0% → 72.1%`) and `B5` by **`-0.2 pp`** (`68.1% → 67.9%`), whereas on weaker `A2v2` it added **`+3.0 pp`** (`57.4% → 60.4%`, reaching `+7.4 pp` on `eval_rule_ood`: `50.3% → 57.7%`). On `B4v2`, when the step-level proposal generates an illegal move or hits the action-step boundary before closing a legal prefix, continuous distance reweighting over surviving particles cannot manufacture missing action proposals.
3. **Why `A2v2` flips the ranking:** Track A (`A2v2`, `modules_to_save: null`) suffers severe termination pathology under unconstrained decoding ([`adapter_contract_termination.md`](../../experiments/v1/adapter_contract_termination.md)): every non-adversarial `greedy` episode hit the `768`-token cap (`1.47 s/query`, `27.1%` pass), and `best_of_n(16)` paid `6.43 s/query` (`47.9%`). Step-synchronous `smc(16)` enforced action-delimiter stopping (`3.86 s/query`, `1.7×` faster than `best_of_n(16)`) and applied `1.00` mean resamples/episode on `eval_id` to rescue surviving legal prefixes, beating `best_of_n(16)` by **`+9.5 pp`** (`+17.7 pp` at $N = 4$).

### 4.2 Double dissociation of GRPO entropy collapse (`B6-R` vs. `B4v2`)

Comparing `B6-R` against its supervised parent `B4v2` across stochastic versus deterministic search isolates the exact mechanism of the v1 GRPO regression ([`b6_grpo_closure.md`](../../experiments/v1/b6_grpo_closure.md)):

| Search Class | Method ($N$) | `B4v2` Pooled | `B6-R` Pooled | `B6-R` − `B4v2` | `eval_id` Full Particle Collapse (`B4v2` vs. `B6-R`) |
|---|---|---:|---:|---:|---|
| Single rollout | `greedy(1)` | `43.9%` | `35.1%` | `-8.8 pp` | — |
| **Stochastic sampling** | `best_of_n(16)` | `79.9%` | `58.6%` | **`-21.3 pp`** | — |
| **Stochastic sampling** | `smc(16)` | `72.0%` | `51.6%` | **`-20.4 pp`** | `21 / 300 (7.0%)` vs. **`77 / 300 (25.7%)`** (`3.7×`) |
| **Deterministic legal mask** | `constrained_greedy(1)` | `76.0%` | `76.1%` | **`+0.1 pp`** | — |
| **Deterministic legal beam** | `legality_pruned_beam(16)` | `81.9%` | `81.9%` | **`0.0 pp`** | — |

On `eval_id`, `B6-R` under `smc(16)` suffered **`3.7×` more complete particle collapses** (`77 / 300` vs. `21 / 300`) while triggering nearly **half as many resamplings** (`0.30` vs. `0.57` resamples/episode): because `B6-R`'s policy entropy collapsed `~20×` (`0.15 → 0.008` nats/token), whenever the collapsed mode selected an illegal action, all `16` particles drew the same illegal action simultaneously and died together before resampling could intervene.

Yet the instant stochastic sampling is replaced by **deterministic exhaustive scoring over prompt-legal actions** (`constrained_greedy(1)` or `legality_pruned_beam(16)`), `B6-R` matches `B4v2` identically (`81.9%` vs. `81.9%` pooled; `76.0%` vs. `75.0%` on `eval_id`). This double dissociation proves that unregularized binary-verifier GRPO did not destroy the checkpoint's relative preference ordering among legal actions — it selectively collapsed **proposal support entropy**, crippling both online RL exploration and sampling-based decision-time scaling while leaving deterministic legality-constrained search intact.

### 4.3 Deterministic legality masking and the convergence of `legality_pruned_beam(16)`

Across all four fine-tuned strata (`B4v2`, `B5`, `B6-R`, `A2v2`), `legality_pruned_beam(16)` converged to a narrow **`81.1%–82.1%`** band regardless of post-training recipe (`B4v2 81.9%`, `B5 81.1%`, `B6-R 81.9%`, `A2v2 82.1%`), and `constrained_greedy(1)` alone delivered `+32.1 pp` on `B4v2` (`43.9% → 76.0%`), `+41.0 pp` on `B6-R` (`35.1% → 76.1%`), and `+34.0 pp` on `A2v2` (`27.1% → 61.1%`) at lower latency than unconstrained greedy decoding (`0.21–0.29 s/query`). Two mechanisms drive this jump, both strictly non-privileged (using only the prompt's `WorldSpec` and observable `Goal`):
1. Eliminating illegal action emissions and JSON truncation at every step.
2. Stopping cleanly as soon as the deterministic state replay satisfies the observable prompt goal (`scenario.goal.satisfied`), preventing over-generation past goal states.

### 4.4 Trace-verified failure modes of untuned thinking-instruct (`C2_instruct`)

Audit of raw `C2_instruct` traces (`Qwen/Qwen3-8B`, 3-shot prompt, `opener_seed = ""`) identified three distinct failure modes that separate an untuned thinking-enabled instruct model from task-formatted checkpoints:

1. **Thinking-preamble truncation under unconstrained decoding (`greedy(1)` `20.9%`, `best_of_n(16)` `53.9%`):** With Qwen3's default chat template, `C2_instruct` opens responses with `<think>\nOkay, let's tackle this problem step by step...`. On `eval_id` under `greedy(1)`, **`276 / 300` (`92.0%`)** episodes hit the `768`-token generation limit mid-thought and failed with `gate_failed:malformed_json` (`23 / 300`, `7.7%` passed; `eval_adversarial` remained `80.7%` because short navigation prompts finished thinking inside `768` tokens). Drawing `16` independent stochastic rollouts (`best_of_n(16)`) raised `eval_id` from `7.7%` to `51.0%` (`53.9%` pooled) at `13.29 s/query`.
2. **`100%` step-0 collapse under action-delimited SMC (`0.0%` across all 20 `C2_instruct` SMC cells):** Because `C2_instruct` had `opener_seed = ""` and `max_tokens_per_action = 56`, every particle at step 0 emitted `56` tokens of `<think>...` reasoning text without reaching `{"actions":[`. `parse_plan_prefix` marked every prefix syntax-invalid, yielding `300 / 300` `smc_all_particles_collapsed` (`ess = 0.0`, `mean_generated_tokens = 224.0` for $N = 4$ and `896.0` for $N = 16$). Action-delimited SMC therefore requires either JSON-prefix seeding or think-block-aware streaming parsers when applied to thinking-enabled instruct models.
3. **Unnormalized short-token `REST` repetition collapse in `legality_pruned_beam` (`constrained_greedy(1)` `75.3%` vs. `beam(4)` `32.2%`):** Because `constrained_greedy` and `legality_pruned_beam` evaluate exact legal-action continuations appended directly to the SFT JSON prefix (`{"actions":[...`), both bypass `<think>`. Under `constrained_greedy(1)`, `C2_instruct` reached **`75.3%`** pooled (`74.7%` `eval_id`, `100.0%` `eval_adversarial`) in `0.38 s/query` with `0.0` GPU-hours of task fine-tuning. Under `beam(4)`, however, pass rate collapsed to `32.2%` (`10.7%` `eval_id`, `268 / 300` `required_component_failed`). Raw trace inspection (`eval_id-eval_id-fam0-0000`) exposed the exact cause: `{"actions":[{"type":"REST"},{"type":"REST"},{"type":"REST"},...]}`. Under unnormalized cumulative log-probability scoring on an untuned model, short 4-token actions (`{"type":"REST"}`, `{"type":"WAIT"}`) incur far less negative log-probability per step than 10–11-token `MOVE`/`COLLECT`/`DEPOSIT` actions; once a beam slot enters `REST`, self-reinforcing repetition gives `REST`-only paths higher cumulative log-probability than goal-directed paths, crowding out all four beam slots. Widening to `beam(16)` partially alleviated crowding (`32.2% → 44.1%`) but did not eliminate the length-bias pathology without per-action length normalization.

---

## 5. Joint Inference-and-Training Compute Ledger and Break-Even Horizons

Per registration §5.2, one-time v1 post-training compute (recorded Blackwell single-GPU estimates: `A2v2 = 1.2 h`, `B4v2 = 3.5 h`, `B5 = 4.5 h`, `B6-R = 15.5 h`, `C2_instruct = 0.0 h`) is reported beside per-query inference GPU-seconds measured on `NVIDIA RTX PRO 6000 Blackwell` (`96GB`). Break-even query count is $Q_{\text{break-even}} = \Delta T_{\text{train}} / \Delta t_{\text{infer}}$ when method A saves training GPU-hours relative to B at higher per-query inference cost:

| Strategy A (Cheaper Training + Search) | Strategy B (Heavier Training Baseline) | Pass A | Pass B | $\Delta$ Pass | Training GPU-h Saved | Extra Infer. GPU-s / Query | Break-Even $Q_{\text{break-even}}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **`B4v2`: `constrained_greedy(1)`** | `B6-R`: `greedy(1)` | `76.0%` | `35.1%` | **`+40.9 pp`** | `+12.0 h` | **`-0.11 s`** *(faster)* | **Strictly dominant ($\infty$)** |
| **`B4v2`: `best_of_n(16)`** | `B6-R`: `greedy(1)` | `79.9%` | `35.1%` | **`+44.9 pp`** | `+12.0 h` | `+1.27 s` | **`34,053` queries** |
| `B4v2`: `smc(16)` | `B6-R`: `greedy(1)` | `72.0%` | `35.1%` | `+36.9 pp` | `+12.0 h` | `+3.16 s` | `13,667` queries |
| `B4v2`: `legality_pruned_beam(16)` | `B6-R`: `greedy(1)` | `81.9%` | `35.1%` | `+46.8 pp` | `+12.0 h` | `+3.65 s` | `11,827` queries |
| `B4v2`: `legality_pruned_beam(4)` | `B6-R`: `legality_pruned_beam(4)` | `74.9%` | `76.7%` | `-1.8 pp` | `+12.0 h` | `+0.04 s` | `1,148,936` queries |
| `A2v2`: `constrained_greedy(1)` | `B4v2`: `greedy(1)` | `61.1%` | `43.9%` | `+17.2 pp` | `+2.3 h` | `+0.01 s` | `773,832` queries |
| `A2v2`: `smc(16)` | `B4v2`: `greedy(1)` | `57.4%` | `43.9%` | `+13.5 pp` | `+2.3 h` | `+3.59 s` | `2,309` queries |
| `A2v2`: `legality_pruned_beam(16)` | `B4v2`: `greedy(1)` | `82.1%` | `43.9%` | `+38.3 pp` | `+2.3 h` | `+4.21 s` | `1,967` queries |
| `C2_instruct`: `constrained_greedy(1)` | `B4v2`: `greedy(1)` | `75.3%` | `43.9%` | `+31.4 pp` | `+3.5 h` | `+0.10 s` | `129,496` queries |

Two operational boundaries follow immediately for PlayWorld v1:
- **Training vs. inference trade-off against failed RL (`B6-R`):** Spending `12.0 GPU-h` on unregularized GRPO (`B6-R`) was strictly dominated by retaining `B4v2` and investing `0`–`1.27 s/query` at inference time (`constrained_greedy` dominates at all deployment scales; `best_of_n(16)` retains net compute savings across more than `34k` queries while delivering `+44.9 pp` higher accuracy).
- **Training vs. inference trade-off against two-stage SFT (`B4v2` vs. `A2v2`):** Direct-route `A2v2` can match or exceed `B4v2` greedy using `legality_pruned_beam(16)` (`82.1%`), but only at `+4.21 s/query` extra inference latency — erasing its `2.3 GPU-h` training savings after just **`1,967` queries**, while `B4v2` at matched `best_of_n(16)` or `best_of_n(64)` (`89.9%`) remains dramatically cheaper per solved episode (`7,952` vs. `35,162` tokens/solved at `BoN16`).

---

## 6. Limitations and Implications for Next Research Units

### 6.1 Scope and limitations
1. **Single synthetic fully observable world:** All findings apply strictly to open-loop `PlayWorld v1` with an exact deterministic transition simulator and closed 5-action grammar. Break-even query counts and method rankings depend on simulator cost (cheap CPU replay here) and action branching factor, and must not be extrapolated to partially observable, long-horizon, or open-vocabulary domains without separate pre-registered studies.
2. **Suite-axis interpretation (v1.3 / Amendment A-5):** `eval_template_ood` is an additional in-distribution draw, `eval_rule_ood` duplicates `eval_comp_ood`'s active mechanics (`capacity + deposit`), and `eval_adversarial` tests resource-free point-to-point navigation. Genuine compositional OOD generalization is anchored specifically to `eval_comp_ood` (`B4v2` `greedy 29.0%` → `best_of_n(64) 85.0%`; `beam(32) 84.3%`).
3. **SMC proposal implementation sensitivity:** Step-synchronous SMC re-prefilled prefixes across action boundaries without cross-step KV-cache sharing and used binary step potentials (`0/1`) plus fixed `T = 1.0`. Prefix-cached SMC implementations or continuous step potentials could reduce latency and resampling collapse, though the near-null lift of `smc_privileged_bfs` on `B4v2` (`+0.1 pp`) indicates that step-level proposal truncation/diversity, not only potential granularity, limited SMC here.
4. **Single hardware architecture:** All wall-clock latencies reflect `NVIDIA RTX PRO 6000 Blackwell` (`96GB`) under `PEFT BF16`; relative ratios across methods can shift under quantized or compiled serving engines once serving equivalence is established.

### 6.2 Direct design lessons for `v2-AP` and future `v2-IT` units
- **For `v2-AP` (verifier-grounded online RL on PlayWorld v1):** The double dissociation of `B6-R` confirms that `B4v2` already holds `89.9%` pass@64 latent support (`85.0%` on genuine compositional OOD), proving that v1 GRPO failed from entropy/support collapse rather than missing base-policy support. Preserving policy entropy (KL regularization, entropy bonus, difficulty-filtered prompt pools, and supervised replay) is therefore not optional tuning but a necessary condition to preserve both online learning signal and downstream test-time scaling.
- **For future `v2-IT` units:** Deterministic legality-pruned beam search on untuned models requires per-action length normalization (or average token log-probability scoring) to eliminate short-action `REST`/`WAIT` repetition loops; step-synchronous SMC on thinking-enabled instruct models requires explicit `<think>...</think>` handling or JSON-prefix seeding before action-level weighting begins.

---

## 7. Provenance and Verification Artifacts

| Artifact | Value / Cryptographic Pin |
|---|---|
| Pre-registration commit (`origin/main`) | `eb8badd9ea4bfd70664ab62090cb696e9c0a6e07` (`2026-12-16`) |
| Frozen evaluation manifest (`freeze_manifest.json`) | `sha256:3cdcbc30c99e492c45e126cd22feb903219b264f50cbd004ab01b734bd83b3b0` |
| Base model (`B4v2`, `B5`, `B6-R`, `A2v2`) | `Qwen/Qwen3-8B-Base` (`49e3418fbbbca6ecbdf9608b4d22e5a407081db4`, `bfloat16`) |
| Instruct reference (`C2_instruct`) | `Qwen/Qwen3-8B` (`b968826d9c46dd6066d109eabc6255188de91218`, `bfloat16`) |
| Campaign ID & verified cell count | `aw-v2-it-unit1-full-20261216` (`275 / 275` cells, `82,500` episodes, `all_replays_exact_match = true`) |
| Final aggregated report JSON SHA-256 | `sha256:d8acec03dfba1e425991b0518164063d72dbd1923e083495b5d575b0f02a3f90` |
| Immutable completion receipt SHA-256 | `sha256:1fe283e8c482cedf2eaeaade7da012b57d6331e810ac78daa0844e7dea4a8194` |
| Primary software stack | `Python 3.13`, `PyTorch 2.14.1+cu130`, `CUDA 13.0`, `transformers 5.24.1`, `peft 0.22.0` |

---

## 8. References

1. A. K. Lew, T. Zhi-Xuan, G. Grand, and V. K. Mansinghka. "Sequential Monte Carlo Steering of Large Language Models using Probabilistic Programs." arXiv:2306.03081, 2023.
2. J. Loula, B. LeBrun, L. Du, B. Lipkin, C. Pasti, G. Grand, T. Liu, Y. Emara, M. Freedman, J. Eisner, R. Cotterell, V. Mansinghka, A. K. Lew, T. Vieira, and T. J. O'Donnell. "Syntactic and Semantic Control of Large Language Models via Sequential Monte Carlo." ICLR 2025 (arXiv:2504.13139).
3. G. Grand, J. B. Tenenbaum, V. K. Mansinghka, A. K. Lew, and J. Andreas. "Self-Steering Language Models." COLM 2025 (arXiv:2504.07081).
4. I. Puri et al. "Rollout Roulette: A Probabilistic Inference Approach to Inference-Time Scaling of LLMs using Particle-Based Monte Carlo Methods." NeurIPS (arXiv:2502.01618).
5. B. Stroebl, S. Kapoor, and A. Narayanan. "Inference Scaling fLaws: The Limits of LLM Resampling with Imperfect Verifiers." arXiv:2411.17501, 2024.
6. Y. Yue et al. "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?" NeurIPS (arXiv:2504.13837).
7. K. Kagitha et al. "Unifying Inference-Time Planning Language Generation." arXiv:2505.14763, 2025.
8. S. Azizi et al. "Power-SMC: Sequential Monte Carlo for Power-Distribution Sampling." arXiv:2602.10273, 2026.
9. N. Golowich et al. "Reject, Resample, Repeat: Provable Inference-Time Scaling with Sequential Monte Carlo." arXiv:2603.07887, 2026.
10. J. Hwang et al. "Agentic Monte Carlo: Sequential Monte Carlo for Multi-Step Tool-Use Agents." ICML 2026 (arXiv:2606.05296).
11. S. Lee et al. "Risk-Calibrated Proposal Transport for Finite-Particle Diffusion Steering." arXiv:2610.04171, 2026.
