# Axiom-World v2: Decision-Time Computation, Regularized Verifier-Grounded Online RL, and Unified Compute-Performance Frontiers on PlayWorld v1

**Author:** Minjae Kim
**Edition:** Technical Report v2.0 (Protocols `v2-IT Unit 1` & `v2-AP Units 1–1b`) · `2026-12-29`
**Zenodo DOI:** Version v2.0 [`10.5281/zenodo.25741072`](https://doi.org/10.5281/zenodo.25741072) · Concept DOI [`10.5281/zenodo.25741071`](https://doi.org/10.5281/zenodo.25741071) *(separate Concept Record; continues v1 without superseding it)*
**Continues:** Axiom-World Protocol v1 ([Technical Report v1.3](../v1/axiom-world-tech-report-v1.md), Zenodo Concept DOI [`10.5281/zenodo.22052148`](https://doi.org/10.5281/zenodo.22052148))
**Component Records:** [v2-IT Unit 1 Report](v2-it-unit1-smc-report.md) · [Feynman–Kac Formal Note](v2-it-feynman-kac-formal-note.md) · [v2-AP Unit 1 Report](v2-ap-unit1-rl-report.md) · [v2-AP Unit 1b Report](v2-ap-unit1b-rl-report.md) · [v2.4-CLB Early Closure](../../protocols/v2/amendments.md)
**Code & Artifacts:** [GitHub `m97j/axiom-world`](https://github.com/m97j/axiom-world) · [HF Collection](https://huggingface.co/collections/m97j/axiom-world) ([`aw-playworld-v2`](https://huggingface.co/datasets/m97j/aw-playworld-v2), [`aw-v2-ap-adapters`](https://huggingface.co/m97j/aw-v2-ap-adapters))

> **Scope, lineage, and track separation:** This integrated report consolidates the completed PlayWorld v1 Protocol v2 studies (`v2-IT Unit 1`, Feynman–Kac formal audit, and `v2-AP Units 1–1b`) executed on identical single-GPU `NVIDIA RTX PRO 6000 Blackwell` (`94.97 GB` VRAM) hardware across **`435` frozen evaluation cells (`130,500` episodes, `100%` independent CPU replay exact match)** and **`3,500` frozen Phase-1 GSM8K/MATH retention evaluations**. Phase 1 (`B1v2 / P1`) is held fixed throughout, no claim of algorithmic novelty is made, and all studies remain strictly isolated from `v2.0-CLB` (`outside_v2_clb_scope = true`, `uses_clb_checkpoints = false`, `is_clb_distributed_rl = false`, `systems_characterization_scope = secondary_single_gpu_only`). All PlayWorld v1 suite labels follow the code-audited taxonomy of [Technical Report v1.3](../v1/axiom-world-tech-report-v1.md) and [v1 Amendment A-5](../../protocols/v1/amendments.md).

---

## Abstract

In a deterministically verifiable symbolic planning world (`PlayWorld v1`), how should a fixed single-GPU compute budget be allocated between *decision-time search over frozen weights* and *verifier-grounded online reinforcement learning (RL)*, and how do both mechanisms interact with post-training proposal entropy? Building on Axiom-World Protocol v1 ([Technical Report v1.3](../v1/axiom-world-tech-report-v1.md)), this report synthesizes three git-frozen, pre-registered Protocol v2 studies verified across `435` frozen evaluation cells (`130,500` episodes, `100%` independent CPU replay match) and `3,500` frozen Phase-1 retention checks:

1. **Feynman–Kac unification and serving parity (§2–§3):** Expressing binary-verifier GRPO and sequential Monte Carlo (SMC) in one discrete Feynman–Kac notation yields closed-form advantage-starvation and particle-collapse thresholds that quantitatively reconcile Protocol v1's `B6-R` failure (`50–70%` zero-variance groups). Prior to grid execution, a mandatory 300-episode serving equivalence gate detected a `-9.7 pp` silent accuracy drift under PEFT `merge_and_unload()` on `modules_to_save` checkpoints, locking all `435` cells to exact unmerged `PEFT BF16`.
2. **Decision-time search across five frozen strata (`v2-IT Unit 1`, `275` cells, §3):** Pre-registered predictions favoring step-synchronous `smc(16)` over `best_of_n(16)` and `legality_pruned_beam(16)` were cleanly falsified on well-calibrated `B4v2` (`72.0%` vs. `79.9%` and `81.9%`, $p_{\text{Holm}} = 0.0005$; `best_of_n(64)` reached **`89.9%`**, **`85.0%`** on genuine compositional OOD `eval_comp_ood`), whereas `smc(16)` reversed the ordering on poorly terminated `A2v2` (`+9.5 pp` over `best_of_n(16)` at `1.7×` lower latency). Comparing `B6-R` against `B4v2` established a clean *double dissociation*: `B6-R` trailed by `-21.3 pp` under stochastic `best_of_n(16)` (`58.6%` vs. `79.9%`) yet recovered to exact **`81.9%`** parity under deterministic `legality_pruned_beam(16)`, proving that unregularized GRPO collapsed stochastic support entropy rather than legal-action ordering.
3. **Regularized single-GPU online RL across three paired-parent seeds and relaxed-KL scaling (`v2-AP Units 1–1b`, `160` cells, §4):** Combining parent pass-rate curriculum, dynamic zero-variance group filtering, unbiased centered advantages, parent KL anchoring, adaptive entropy control, and disjoint SFT replay eliminated starvation (`≤ 2.1%` effective zero-variance groups) and truncation (`0.0%`). On unseen paired seeds `{43, 44}` ($N = 3,000$), `AP1` (`β_KL = 0.04`, `200` updates) confirmed prospective `best_of_n(4)` sharpening (**`+9.80 pp`**, $p_{\text{Holm}} = 0.0005$; **`+13.83 pp`** on `eval_comp_ood`), recovered **`+22.87 pp`** over `B6-R` at `best_of_n(16)`, preserved Phase-1 math accuracy (`-0.70 pp`, n.s.), and *falsified* the single-seed `best_of_n(16)` diversity-reversal hypothesis (`+0.97 pp`, $p_{\text{Holm}} = 0.1976$). Relaxing KL (`0.04 → 0.01`) and doubling updates (`200 → 400`) in zero-amendment `AP1-s42-relaxed` unlocked **`+13.93 pp`** `greedy(1)` (`57.8%`; `eval_comp_ood` **`+16.67 pp`**), **`+17.00 pp`** `best_of_n(4)` (`eval_comp_ood` **`+25.33 pp`**), **`+3.00 pp`** `constrained_greedy(1)` (`79.0%`), and **`81.87%`** `best_of_n(16)` with zero Phase-1 forgetting (`82.6%` vs. `81.6%`).
4. **Unified compute-performance Pareto frontier and systems profile (§5–§6):** Both `AP1-s44` and `AP1-s42-relaxed` enter the global `v2-IT` + `v2-AP` non-dominated frontier from $N \ge 10\text{k}$ queries onward, while secondary single-GPU profiling across `920` RL steps isolates rollout generation (`57.5–63.2%`) versus deterministic CPU verification (`0.04%`). Separate archival accounting documents the early closure of `v2.0-CLB` Cycle 1 (`v2.4-CLB`, §7).

---

## 1. Introduction and Program Lineage

Protocol v1 ([Technical Report v1.3](../v1/axiom-world-tech-report-v1.md)) established that two-stage supervised post-training (`B4v2`: Phase-1 general reasoning → Phase-2 PlayWorld SFT) outperformed direct tuning (`A2v2`) across `15/15` suite×seed cells, while unregularized online GRPO (`B6`, `B6-R`) regressed `B4v2` due to advantage starvation (`50–70%` zero-variance groups) and severe entropy collapse (`0.15 → 0.008` nats/token). Protocol v2 resolves three resulting questions under strict pre-registration (`eb8badd`, `a4f1284`, `5e445e0`) and `100%` independent CPU replay verification (`freeze_manifest.json` `sha256:3cdcbc30...`):

1. **Decision-time competence under fixed weights (`v2-IT Unit 1`, §2–§3):** How much latent competence resides in frozen post-training strata (`B4v2`, `B5`, `B6-R`, `A2v2`, `C2_instruct`), and under what proposal regimes does step-synchronous `SMC` beat independent `best_of_n` or deterministic `legality_pruned_beam`?
2. **Recovering and scaling regularized online RL (`v2-AP Units 1–1b`, §4):** Do pre-registered anti-collapse mitigations replicate reliably across three paired-parent seeds (`{42, 43, 44}`), and does relaxing KL regularization (`0.04 → 0.01`, `400` updates) unlock single-pass gains without collapsing diversity or Phase-1 math retention?
3. **Unified compute-performance allocation and single-GPU bottlenecks (§5–§6):** Across deployment horizons $N \in \{1\text{k}, 10\text{k}, 50\text{k}, 100\text{k}\}$ on matched Blackwell 96GB hardware, which search and RL strategies form the non-dominated Pareto frontier, and what dominates single-GPU RL wall-clock time?

---

## 2. Feynman–Kac Unification of Binary-Verifier GRPO and SMC

Full derivations appear in the companion formal note ([`v2-it-feynman-kac-formal-note.md`](v2-it-feynman-kac-formal-note.md)). For a deterministic `PlayWorld v1` episode $x$ and autoregressive proposal $p_\theta(y \mid x)$ over action plans $y = (a_1, \dots, a_T)$, applying syntactic prefix potentials $\Phi_t^{\text{syntax}}$, action-legality prefix potentials $\Phi_t^{\text{legal}}$, and binary terminal verification $\Phi_{\text{term}} \in \{0, 1\}$ defines the unnormalized path measure and target tilted distribution:

$$\gamma_T(y \mid x) = p_\theta(y \mid x)\left(\prod_{t=1}^{T}\Phi_t^{\text{syntax}}(y_{1:t})\,\Phi_t^{\text{legal}}(y_{1:t}; x)\right)\Phi_{\text{term}}(y; x), \qquad \pi_T(y \mid x) = \frac{\gamma_T(y \mid x)}{Z_\theta(x)},$$

with normalizing constant $Z_\theta(x) \equiv p_\theta(x)$ (proposal pass probability). Both online binary-verifier RL and fixed-weight SMC confront the same $Z_\theta(x)$:
- **GRPO advantage starvation:** With group size $m \ge 2$, zero-variance groups occur with probability $P_{\text{zero-var}}(x; m) = (1 - p_\theta(x))^m + p_\theta(x)^m$. Strict convexity (Jensen's inequality) implies prompt-difficulty polarization and entropy collapse amplify starvation far above the homogeneous-difficulty rate: at `B4v2`'s mean `eval_id` pass rate (`0.393`), homogeneous difficulty predicts only `1.90%` zero-variance groups at $m = 8$, over `25×` below v1 `B6`/`B6-R`'s observed `50–70%` band, quantitatively confirming difficulty polarization (`~65–75%` of prompts near $0$ or $1$) and entropy collapse.
- **Terminal-only SMC / Best-of-$N$ collapse:** With $N$ independent trajectories, complete collapse occurs with probability $(1 - p_\theta(x))^N$, and Kish's effective sample size equals the exact passing count $K$ ($\mathbb{E}[\text{ESS}]/N = p_\theta(x)$).

---

## 3. Protocol `v2-IT Unit 1`: Decision-Time Search Across Five Frozen Strata

Anchored at commit `eb8badd` (`275 / 275` cells, `82,500` episodes, `1.386B` tokens, `61.23` GPU-h, `100%` CPU replay match; full details in [`v2-it-unit1-smc-report.md`](v2-it-unit1-smc-report.md)):

- **Pre-grid serving parity gate (`300` disjoint train-family episodes):** PEFT `merge_and_unload()` degraded `B4v2` (`40.33% → 30.67%`, `-9.67 pp`), `B5` (`38.67% → 29.00%`, `-9.67 pp`), and `B6-R` (`20.33% → 19.00%`, `-1.33 pp`) on `modules_to_save: [lm_head, embed_tokens]` adapters. The fail-closed gate locked all `435` cells across `v2-IT` and `v2-AP` to exact unmerged `PEFT BF16`. Stochastic temperature was tuned strictly on `60` disjoint training-family episodes (`T = 1.0`, `top_p = 0.95`, `ess_threshold = 0.5`).

### 3.1 Primary Confirmatory Family (`Q1`–`Q5`, Holm–Bonferroni $\alpha = 0.05$, $N = 1,500$)

| ID | Paired Comparison (All 5 Suites) | Mean A | Mean B | $\Delta$ (A − B) | 95% Bootstrap CI | $p_{\text{Holm}}$ | Verdict |
|---|---|---:|---:|---:|---|---:|---|
| **`Q1`** | `B4v2`: `smc(16)` vs. `best_of_n(16)` | `0.7200` | `0.7993` | **`-0.0793`** | `[-0.1027, -0.0573]` | **`0.0005`** | **Falsified (opposite)** |
| **`Q2`** | `B4v2`: `smc(16)` vs. `legality_pruned_beam(16)` | `0.7200` | `0.8187` | **`-0.0987`** | `[-0.1240, -0.0740]` | **`0.0005`** | **Falsified (opposite)** |
| **`Q3`** | `B4v2`: `smc(16)` vs. `greedy(1)` | `0.7200` | `0.4387` | **`+0.2813`** | `[+0.2573, +0.3047]` | **`0.0005`** | **Confirmed** |
| **`Q4`** | $\Delta_{\text{SMC16}}$: `B4v2` vs. `B6-R` | `+0.2813` | `+0.1653` | **`+0.1160`** | `[+0.0853, +0.1460]` | **`0.0005`** | **Confirmed** |
| **`Q5`** | $\Delta_{\text{SMC16}}$: `B4v2` vs. `A2v2` | `+0.2813` | `+0.3027` | `-0.0213` | `[-0.0533, +0.0113]` | `0.2133` | Not significant |

### 3.2 Five-Stratum Operating Summary and Mechanistic Findings

| Stratum (`T_train`) | `greedy(1)` | `constrained_greedy(1)` | `best_of_n(16)` | `legality_pruned_beam(16)` | `smc(16)` | Key Diagnostic |
|---|---:|---:|---:|---:|---:|---|
| **`B4v2`** (`3.5 h`) | `43.9%` | `76.0%` (`0.21 s/q`) | `79.9%` *(`N=64`: **`89.9%`**, `comp_ood` **`85.0%`**)* | `81.9%` | `72.0%` | `Q1`/`Q2` falsified; privileged BFS adds only `+0.1 pp` |
| **`B5`** (`4.5 h`) | `43.4%` | `75.5%` | `79.4%` | `81.1%` | `68.1%` | Mirrors `B4v2` ordering |
| **`B6-R`** (`15.5 h`) | `35.1%` | `76.1%` | `58.6%` (`-21.3 pp`) | **`81.9%`** (`0.0 pp`) | `51.6%` (`3.7×` collapse) | **Double dissociation** of GRPO entropy collapse |
| **`A2v2`** (`1.2 h`) | `27.1%` | `61.1%` | `47.9%` (`6.43 s/q`) | **`82.1%`** | **`57.4%`** (`3.86 s/q`) | **Regime reversal:** `SMC(16)` beats `BoN(16)` `+9.5 pp` (`1.7×` faster) |
| **`C2_instruct`** (`0.0 h`) | `20.9%` | **`75.3%`** (`0.38 s/q`) | `53.9%` (`13.29 s/q`) | `44.1%` (`beam(4)` `32.2%`) | `0.0%` | `<think>` truncation, step-0 SMC collapse, `REST` beam crowding |

---

## 4. Protocol `v2-AP Units 1 & 1b`: Regularized Single-GPU Online RL

Anchored at commits `a4f1284` (`Unit 1`, `seed 42`) and `5e445e0` (`Unit 1b`, fresh paired seeds `43, 44` + relaxed-KL arm `AP1-s42-relaxed`; `160` total cells = `48,000` episodes, `100%` CPU replay match, plus `3,500` frozen Phase-1 holdouts; full details in [`v2-ap-unit1-rl-report.md`](v2-ap-unit1-rl-report.md) and [`v2-ap-unit1b-rl-report.md`](v2-ap-unit1b-rl-report.md)):

- **Joint anti-collapse design:** Leakage-gated BFS prompt pool (`2,400` train / `300` val / `2,400` replay; zero `capacity + deposit`), Stage A parent pass-rate calibration (`70.2%` frontier bands), DAPO dynamic zero-variance filtering (`≤ 2.13%` effective zero-var), Dr.GRPO centered unbiased advantages, asymmetric clipping (`[0.20, 0.28]`), Schulman `k3` parent KL (`0.04` for `200` updates; `0.01` for `400` updates), adaptive entropy bonus, and disjoint `70/30` PlayWorld + Phase-1 SFT replay (`α_SFT = 0.15`).
- **Pre-confirmatory operational amendments (`0/30` frozen PlayWorld suites accessed prior, RL hyperparameters unchanged):**
  - `A-AP1` ([`v2_ap_unit1_amendments.md`](../../protocols/v2/v2_ap_unit1_amendments.md)): Calibrated entropy guardrails to unmerged `PEFT BF16` parent baseline $H_0 = 0.0390$ (`min_entropy = 0.020`, hard abort `0.012`), replicated across all three seeds (`0.0390`, `0.0401`, `0.0361`; mean `0.0384 ± 0.0021`).
  - `A-AP1b-1` ([`v2_ap_unit1b_amendments.md`](../../protocols/v2/v2_ap_unit1b_amendments.md)): While `AP1-s44` (`+4.00 pp`) and `AP1-s42-relaxed` (`+0.67 pp`) passed `6/6` unamended Pilot Gate checks, `AP1-s43` passed `5/6` stability/KL/entropy/P1 checks (`KL = 0.00157`, `P1 = 80%`) while dipping `-4.00 pp` on `N = 300` greedy `train-ap-val` (SE `2.87 pp`). Relaxing `max_val_pass_drop` (`0.02 → 0.05`) solely for `AP1-s43` continuation (`updates 41–200`, original receipt archived immutably) led to steady recovery peaking at **`50.33%` (`+5.33 pp`)** at `ckpt-step0160`.

### 4.1 Confirmatory Families (`Unit 1b`, Dual Stratum) and Three-Seed Recipe Replication

| ID | Comparison | Unamended Stratum (`s44` / `s42-rel`) | Complete Fresh Seeds (`s43 + s44`, `A-AP1b-1`) | Verdict |
|---|---|---|---|---|
| **`AP1b-Q1a`** | `AP1` vs. `B4v2`, `BoN(4)` (All 5) | $N=1,500$: **`+9.73 pp`** ($p_{\text{Holm}}=.0005$) | $N=3,000$: `64.93%` vs. `55.13%` (**`+9.80 pp`**, $p_{\text{Holm}}=.0005$) | **Confirmed** |
| **`AP1b-Q1b`** | `AP1` vs. `B4v2`, `BoN(4)` (`comp_ood`) | $N=300$: **`+13.33 pp`** ($p_{\text{Holm}}=.0005$) | $N=600$: `51.83%` vs. `38.00%` (**`+13.83 pp`**, $p_{\text{Holm}}=.0005$) | **Confirmed** |
| **`AP1b-Q1c`** | `AP1` vs. `B4v2`, `BoN(16)` (All 5) | $N=1,500$: `+1.13 pp` ($p_{\text{Holm}}=.3630$) | $N=3,000$: `81.47%` vs. `80.50%` (`+0.97 pp`, $p_{\text{Holm}}=.1976$) | **Falsified** (diversity kept) |
| **`AP1b-Q2`** | `AP1` vs. `B6-R`, `BoN(16)` (All 5) | $N=1,500$: **`+23.20 pp`** ($p_{\text{Holm}}=.0005$) | $N=3,000$: `81.47%` vs. `58.60%` (**`+22.87 pp`**, $p_{\text{Holm}}=.0005$) | **Confirmed** |
| **`AP1b-Q3`** | `AP1` vs. `B4v2`, Phase-1 Holdout | $N=500$: `-1.60 pp` ($p_{\text{Holm}}=.4008$) | $N=1,000$: `81.80%` vs. `82.50%` (`-0.70 pp`, $p_{\text{Holm}}=.6053$) | **Preserved** |
| **`AP1b-S1`** | `s42-rel` vs. `B4v2`, `greedy(1)` | $N=1,500$: `57.80%` vs. `43.87%` (**`+13.93 pp`**) | `95% CI [+11.47, +16.40]`, $p_{\text{Holm}}=.0004$ | **Confirmed (Outcome A)** |
| **`AP1b-S2`** | `s42-rel` vs. `AP1-s42`, `greedy(1)` | $N=1,500$: `57.80%` vs. `45.13%` (**`+12.67 pp`**) | `95% CI [+10.33, +15.00]`, $p_{\text{Holm}}=.0004$ | **Confirmed** |
| **`AP1b-S3`** | `s42-rel` vs. `AP1-s42`, `BoN(16)` | $N=1,500$: `81.87%` vs. `76.67%` (**`+5.20 pp`**) | `95% CI [+3.40, +6.93]`, $p_{\text{Holm}}=.0004$ | **Confirmed (gain)** |
| **`AP1b-S4`** | `s42-rel` vs. `B4v2`, Phase-1 Holdout | $N=500$: `82.60%` vs. `81.60%` (`+1.00 pp`) | `95% CI [-2.00, +4.00]`, $p_{\text{Holm}}=.6153$ | **Preserved** |

Across all three seeds (`{42, 43, 44}`, `β_KL = 0.04`, `200` updates), `AP1` improved `3/3` seeds on `greedy(1)` (`48.22 ± 3.28%` vs. `44.58 ± 0.77%`, `+3.64 ± 2.51 pp`), `best_of_n(4)` (`63.58 ± 2.84%` vs. `55.11 ± 1.67%`, `+8.47 ± 2.31 pp`), and `best_of_n(4)` `eval_comp_ood` (`51.44 ± 1.64%` vs. `38.89 ± 2.52%`, `+12.56 ± 2.27 pp`), while preserving `best_of_n(16)` (`79.87 ± 2.79%` vs. `80.31 ± 0.37%`) and Phase-1 retention (`81.93 ± 0.31%` vs. `82.20 ± 0.87%`). Zero-amendment `AP1-s42-relaxed` (`β_KL = 0.01`, `400` updates) climbed monotonically on `train-ap-val` (`42.33% → 57.67%`, `+15.33 pp`), proving Unit 1's `AP-Q2` null reflected conservative KL/budget rather than an 8B RL ceiling, and demonstrated a high-entropy reversal where stochastic `BoN(16)` (`81.87%`) beat deterministic `beam(16)` (`78.27%`).

---

## 5. Unified Compute-Performance Pareto Frontier (`v2-IT` + `v2-AP`)

On matched single-GPU Blackwell 96GB hardware across horizons $N \in \{1\text{k}, 10\text{k}, 50\text{k}, 100\text{k}\}$:

| Operating Point | Train h | Infer s/q | Total h ($N=50\text{k}$) | All 5 | `comp_ood` | Unified Frontier Role |
|---|---:|---:|---:|---:|---:|---|
| `B4v2:constrained_greedy(1)` | `3.50` | `0.213` | `6.46` | `76.00%` | `66.00%` | Global frontier (`1k–100k`) |
| **`AP1-s44:constrained_greedy(1)`** | `5.29` | `0.211` | `8.22` | **`76.60%`** | `66.67%` | Global frontier (`10k–100k`) |
| **`AP1-s42-relaxed:constrained_greedy(1)`** | `6.71` | **`0.201`** | **`9.49`** | **`79.00%`** | **`71.33%`** | Global frontier (`10k–100k`); `7.9×` faster than `B4v2:BoN(16)` |
| `B4v2:best_of_n(16)` | `3.50` | `1.587` | `25.54` | `79.93%` | `69.67%` | Global frontier (`1k–100k`) |
| **`AP1-s44:best_of_n(16)`** | `5.29` | `1.587` | **`27.32`** | **`81.80%`** | `74.33%` | Global frontier (`10k–100k`); `2.5×` faster than `beam(16)` |
| **`AP1-s42-relaxed:best_of_n(16)`** | `6.71` | `3.011` | `48.53` | **`81.87%`** | **`76.33%`** | Global frontier (`50k–100k`) |
| `B4v2:best_of_n(64)` | `3.50` | `6.007` | `86.93` | **`89.87%`** | **`85.00%`** | Global peak frontier (`1k–100k`) |
| **`AP1-s42-relaxed:greedy(1)`** *(no sim.)* | `6.71` | `0.287` | `10.70` | **`57.80%`** | **`45.67%`** | Surpasses `B4v2:BoN(4)` at $N^* = 63,265$ queries |
| **`AP1-s42-relaxed:best_of_n(4)`** *(black-box)* | `6.71` | `0.849` | `18.50` | **`72.07%`** | **`66.00%`** | Strictly dominates `B6-R:BoN(16)` |

---

## 6. Secondary Single-GPU Systems Characterization (`§8`)

> **Scope tag:** `systems_characterization_scope = secondary_single_gpu_only`, `is_clb_distributed_rl = false`.

Across `920` profiled single-GPU RL steps (`47,176` episodes, `3.98M` rollout tokens) on `NVIDIA RTX PRO 6000 Blackwell` (96GB, unmerged dual-adapter `PEFT BF16`):
- **Wall-clock breakdown:** Autoregressive rollout generation **`57.5%–63.2%`**, policy backward **`23.6%–27.3%`**, frozen reference log-probabilities **`11.9%–13.8%`**, SFT replay **`0.9%–1.1%`**, and deterministic CPU verifier scoring **`0.04%`**.
- **Memory & throughput:** Peak VRAM `32.27–32.83 GB` (`34%` of 96GB), `345–403` rollout tok/s, `16.86–20.32 s/step`.

---

## 7. Archival Accounting of `v2.0-CLB` Cycle 1 Early Closure (`v2.4-CLB`)

Separately from `PlayWorld v1` (`v2-IT` and `v2-AP`), Cycle 1 of partially observable `v2.0-CLB` (`experiment_protocol_v2.0-CLB.md`, frozen `2026-08-30`) was closed early under [Amendment `v2.4-CLB`](../../protocols/v2/amendments.md) (`2026-12-16`) after strict enforcement of [`catastrophe_adjudication_v2.md`](../../protocols/v2/catastrophe_adjudication_v2.md) established `0` Stage-1-eligible Cycle-1 checkpoints (`100%` counterfactual probe format failure across `821` probes from update `1,163` through `4,652`, plus `max_identical_action_streak = 31 > 10`). All unrun offline arms, Gates `G5`–`G8`, `RQ-A`–`RQ-E`, and the **protected §14 canonical distributed multi-GPU RL stage** are explicitly recorded as `not run` and never replaced by single-GPU `v2-AP` results.

---

## 8. Limitations, Provenance, and Forward Direction

1. **Boundaries:** Results apply to open-loop `PlayWorld v1` with a cheap deterministic verifier; `AP1-s42-relaxed` ran on a single seed (`42`) without plateauing by step `400`; all systems metrics are single-GPU only.
2. **Cryptographic provenance & public HF artifacts:** `v2-IT Unit 1` (`eb8badd`, report `sha256:d8acec03...`, receipt `sha256:1fe283e8...`), `v2-AP Unit 1` (`a4f1284`, `AP1-s42` `sha256:6d1aa129...`, report `sha256:d3070a59...`), `v2-AP Unit 1b` (`5e445e0`, `AP1-s43` `sha256:95220562...`, `AP1-s44` `sha256:489011bb...`, `AP1-s42-relaxed` `sha256:2c529141...`, report `sha256:7aee39fb...`, receipt `sha256:8a1c2cd5...`). Public dataset & verified results bundle: [`m97j/aw-playworld-v2`](https://huggingface.co/datasets/m97j/aw-playworld-v2); unmerged PEFT BF16 adapters: [`m97j/aw-v2-ap-adapters`](https://huggingface.co/m97j/aw-v2-ap-adapters).
3. **Next diagnostic (`docs/roadmap.md` §13):** Executable world-representation / transition-hypothesis induction (`v3` feasibility diagnostic) before reopening partially observable belief training.

---

## References

1. A. K. Lew, T. Zhi-Xuan, G. Grand, and V. K. Mansinghka. *Sequential Monte Carlo steering of large language models using probabilistic programs.* arXiv:2306.03081, 2023.
2. J. Loula et al. *Syntactic and semantic control of large language models via sequential Monte Carlo.* ICLR 2025 (arXiv:2504.13139).
3. G. Grand, J. B. Tenenbaum, V. K. Mansinghka, A. K. Lew, and J. Andreas. *Self-steering language models.* COLM 2025 (arXiv:2504.07081).
4. I. Puri et al. *Rollout Roulette: A probabilistic inference approach to inference-time scaling of LLMs using particle-based Monte Carlo methods.* NeurIPS 2025 (arXiv:2502.01618).
5. B. Stroebl, S. Kapoor, and A. Narayanan. *Inference scaling fLaws: The limits of LLM resampling with imperfect verifiers.* arXiv:2411.17501, 2024.
6. Y. Yue et al. *Does reinforcement learning really incentivize reasoning capacity in LLMs beyond the base model?* NeurIPS 2025 (arXiv:2504.13837).
7. Z. Shao et al. *DeepSeekMath: Pushing the limits of mathematical reasoning in open language models.* arXiv:2402.03300, 2024.
8. G. Sheng et al. *HybridFlow: A flexible and efficient RLHF framework.* EuroSys 2025 (arXiv:2409.19256).
9. Q. Yu et al. *DAPO: An open-source LLM reinforcement learning system at scale.* arXiv:2503.14476, 2025.
10. Z. Liu et al. *Understanding R1-Zero-like training: A critical perspective.* COLM 2025 (arXiv:2503.20783).
11. S. Cao et al. *SkyRL-Agent: Efficient RL training for multi-turn LLM agent.* arXiv:2511.16108, 2025.
12. N. Golowich et al. *Reject, resample, repeat: Provable inference-time scaling with sequential Monte Carlo.* arXiv:2603.07887, 2026.
13. J. Hwang et al. *Agentic Monte Carlo: Sequential Monte Carlo for multi-step tool-use agents.* ICML 2026 (arXiv:2606.05296).
14. S. Lee et al. *Risk-calibrated proposal transport for finite-particle diffusion steering.* arXiv:2610.04171, 2026.
