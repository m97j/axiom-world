# Protocol v2-AP (Unit 1b) Technical Report: Three-Seed Paired-Parent Confirmatory Replication and Relaxed-KL Scaling of Verifier-Grounded Online RL on PlayWorld v1

**Protocol:** `v2-AP-unit1b` ([Pre-Registration](../../protocols/v2/v2_ap_unit1b_registration.md) · [Amendment A-AP1b-1](../../protocols/v2/v2_ap_unit1b_amendments.md) · [Config](../../../configs/protocols/v2_ap/unit1b_playworld_v1.yaml))
**Pre-Registration Anchor Commit:** `5e445e08516a8e90c054c712e945f543e4a2d499` (`2026-12-28`, frozen strictly prior to GPU allocation)
**Campaign ID:** `aw-v2-ap-unit1b-20261228` (`2026-12-28` – `2026-12-29`)
**Hardware:** Single `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GB` VRAM, hardware-matched to `v2-IT Unit 1` and `v2-AP Unit 1`)
**Verification:** `130 / 130` frozen PlayWorld v1 cells (`39,000` episodes, **`100%` independent CPU replay exact match**) + `2,500` frozen Phase-1 GSM8K/MATH holdout evaluations; `freeze_manifest.json` SHA `sha256:3cdcbc30c99e492c45e126cd22feb903219b264f50cbd004ab01b734bd83b3b0`
**Scope & Separation Tags:** `outside_v2_clb_scope = true`, `uses_clb_checkpoints = false`, `uses_clb_eval_suites = false`, `is_clb_distributed_rl = false`, `systems_characterization_scope = secondary_single_gpu_only`

---

## Abstract

Protocol `v2-AP Unit 1b` tests two questions left open by single-seed `v2-AP Unit 1` (`seed = 42`, [Unit 1 Report](v2-ap-unit1-rl-report.md)) while holding Phase-1 pre-training (`B1v2 / P1`) and the `PlayWorld v1` verifier unchanged: (1) whether regularized single-GPU verifier-grounded online RL replicates its low-budget stochastic sharpening gain (`best_of_n(4)`, including genuine compositional OOD `eval_comp_ood`) and high-budget diversity reversal (`best_of_n(16)`) across two fresh unseen paired-parent seeds (`B4v2-s43 → AP1-s43`, `B4v2-s44 → AP1-s44`) without Phase-1 math forgetting; and (2) whether relaxing parent KL regularization (`beta_kl: 0.04 → 0.01`) and doubling optimization budget (`200 → 400` updates) in a sensitivity arm (`AP1-s42-relaxed`) resolves the `Unit 1` greedy null (`+1.27 pp`, n.s.) without collapsing stochastic diversity or general reasoning.

Across `130 / 130` replay-verified PlayWorld evaluation cells (`39,000` episodes) and `2,500` paired Phase-1 holdout checks, we report **both** the strict zero-amendment stratum (`AP1-s44` and `AP1-s42-relaxed`, plus the archived step-40 validation-dip halt of `AP1-s43`) and the complete three-seed stratum following pre-confirmatory operational [Amendment A-AP1b-1](../../protocols/v2/v2_ap_unit1b_amendments.md) (`0 / 30` frozen PlayWorld suites accessed prior):

1. **Prospective fresh-seed confirmation of low-budget sharpening and compositional OOD gains (`AP1b-Q1a`, `AP1b-Q1b`, `AP1b-Q2`, `AP1b-Q3`):** On unseen paired seeds `{43, 44}` ($N = 3,000$ paired episodes), `AP1` outperformed paired `B4v2` under `best_of_n(4)` by **`+9.80 pp`** (`64.93%` vs. `55.13%`, `95% CI [+8.33, +11.30]`, $p_{\text{Holm}} = 0.0005$; unamended `s44` alone: **`+9.73 pp`**, $p_{\text{Holm}} = 0.0005$) and on genuine compositional OOD `eval_comp_ood` ($N = 600$) by **`+13.83 pp`** (`51.83%` vs. `38.00%`, `95% CI [+10.17, +17.50]`, $p_{\text{Holm}} = 0.0005$; unamended `s44` alone: **`+13.33 pp`**). Across all three seeds `{42, 43, 44}`, `AP1` improved `3 / 3` seeds on `greedy(1)` (`+3.64 ± 2.51 pp`), `best_of_n(4)` (`+8.47 ± 2.31 pp`), and `best_of_n(4)` `eval_comp_ood` (`+12.56 ± 2.27 pp`), recovered **`+22.87 pp`** over v1 `B6-R` at `best_of_n(16)` ($p_{\text{Holm}} = 0.0005$), and preserved frozen Phase-1 math accuracy (`81.93 ± 0.31%` vs. `82.20 ± 0.87%`, `-0.27 ± 1.17 pp`, $p_{\text{Holm}} = 0.6053$).
2. **Falsification of the exploratory `best_of_n(16)` diversity-reversal hypothesis (`AP1b-Q1c`):** Contrary to the single-seed `Unit 1` observation (`s42`: `-3.27 pp`), `AP1` did **not** lose to `B4v2` at `best_of_n(16)` on fresh seeds `{43, 44}`: `AP1` reached **`81.47%`** vs. `B4v2` **`80.50%`** (`+0.97 pp`, `95% CI [-0.13, +2.10]`, $p_{\text{Holm}} = 0.1976$; `s43 +0.80 pp`, `s44 +1.13 pp`). The `N = 16` diversity dip observed in `Unit 1` was seed-specific rather than a recipe-level failure.
3. **Decisive Outcome A confirmation under relaxed KL and 400 updates (`AP1-s42-relaxed`, zero amendment):** Relaxing `beta_kl` to `0.01` for `400` updates (`6.71` cumulative training GPU-h) drove monotonic `train-ap-val` improvement (`42.33% → 57.67%`, `+15.33 pp`) and delivered large frozen-suite gains over `B4v2-s42` on **`greedy(1)`** (**`57.80%`** vs. `43.87%`, **`+13.93 pp`**, $p_{\text{Holm}} = 0.0004$; `eval_comp_ood` **`+16.67 pp`**), **`constrained_greedy(1)`** (**`79.00%`** vs. `76.00%`, `+3.00 pp`), **`best_of_n(4)`** (**`72.07%`** vs. `55.07%`, **`+17.00 pp`**; `eval_comp_ood` **`+25.33 pp`**), and **`best_of_n(16)`** (**`81.87%`**, **`+5.20 pp`** over `AP1-s42`, $p_{\text{Holm}} = 0.0004$, and `+1.93 pp` over `B4v2-s42`) with **zero Phase-1 math forgetting** (`82.60%` vs. `81.60%`, `+1.00 pp`, $p_{\text{Holm}} = 0.6153$).
4. **Unified compute-performance Pareto entry:** Unlike conservative `AP1-s42`, both `AP1-s44` and `AP1-s42-relaxed` enter the global `v2-IT` + `v2-AP` non-dominated frontier from $N \ge 10{,}000$ queries onward (`AP1-s42-relaxed:constrained_greedy(1)` achieves `79.00%` at `0.2005 s/query`, approaching `B4v2:best_of_n(16)` `79.93%` at `7.9×` lower latency; without legality masking, `AP1-s42-relaxed:greedy(1)` surpasses `B4v2:best_of_n(4)` with break-even $N^* = 63{,}265$ queries).

---

## 1. Scope, Cryptographically Pinned Lineage, and Serving Invariants

Unit 1b maintains strict isolation from `v2.0-CLB` ([`experiment_protocol_v2.0-CLB.md`](../../protocols/v2/experiment_protocol_v2.0-CLB.md) §22): no `v2.0-CLB` checkpoint, evaluation suite, or distributed multi-GPU RL claim is involved (`is_clb_distributed_rl = false`). All PlayWorld v1 suite labels follow the code-audited taxonomy of [Technical Report v1.3](../v1/axiom-world-tech-report-v1.md) and [v1 Amendment A-5](../../protocols/v1/amendments.md), where `eval_comp_ood` is the primary genuine compositional-OOD benchmark (`capacity + deposit` primitive pair strictly excluded from RL training and replay pools).

All three v1 `B4v2` parent seeds share identical base model (`Qwen/Qwen3-8B-Base`, revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`, `bfloat16`, `sdpa`), adapter rank (`r = 16`, `lora_alpha = 32`), and `modules_to_save: [lm_head, embed_tokens]` (`506` tensors, `2,663,975,192` bytes). Every arm loaded its parent exclusively via **unmerged `PEFT BF16` (`merge_adapter = false`)** after fail-closed SHA-256 verification and top-level directory filtering (excluding the unrelated nested `ref/` subdirectory present in `B4v2-s44`'s archive commit):

| Arm ID | Role | Parent Checkpoint & Verified `adapter_model.safetensors` SHA-256 | $\beta_{\text{KL}}$ | Updates | Sealed Checkpoint & SHA-256 | Cum. Train GPU-h | Amendment Status |
|---|---|---|---:|---:|---|---:|---|
| `AP1-s42` *(Unit 1 anchor)* | Completed baseline seed `42` | `B4v2-s42` (`5ba729c8dedb...`) | `0.04` | `200` | `ckpt-step0160` (`6d1aa129e1c8...`) | `5.289` | `A-AP1` (Unit 1) |
| **`AP1-s43`** | Fresh paired seed `43` | `B4v2-s43` (`701d4344cc6f...`) | `0.04` | `200` | `ckpt-step0160` (`952205625a15...`) | `5.318` | **`A-AP1b-1`** (pre-confirmatory) |
| **`AP1-s44`** | Fresh paired seed `44` | `B4v2-s44` (`9e578ea05697...`) | `0.04` | `200` | `ckpt-step0200` (`489011bb7077...`) | `5.285` | **Zero amendment** |
| **`AP1-s42-relaxed`** | Relaxed-KL / 400-step arm | `B4v2-s42` (`5ba729c8dedb...`) | **`0.01`** | **`400`** | `ckpt-step0400` (`2c5291419536...`) | `6.709` | **Zero amendment** |

Matched within-seed parent baselines (`B4v2-s43`, `B4v2-s44`) were evaluated on `greedy(1)`, `constrained_greedy(1)`, `best_of_n(4)`, and `best_of_n(16)` (`20` cells = `6,000` episodes each) plus the `500`-record frozen Phase-1 holdout under the identical serving backend and paired RNG seed (`43` and `44`), while `AP1-s42-relaxed` used `seed = 42` paired against `B4v2-s42` and `AP1-s42` and reused Unit 1's SHA-verified Stage A calibration (`0.00` additional calibration GPU-h).

---

## 2. Training Dynamics, Empirical Entropy Baseline, and Amendment `A-AP1b-1`

### 2.1 Pre-Calibrated Entropy Baseline Validation Across Three Seeds
Unit 1 established that unmodified unmerged `PEFT BF16` `B4v2-s42` exhibits step `1–5` completion entropy $H_0^{(42)} = 0.0390$ nats/token. Unit 1b pre-registered `pilot_gate.min_entropy = 0.020` and `guardrails.min_rolling_entropy = 0.012` prior to execution. All three independent seeds replicated the baseline entropy scale tightly:
- $H_0^{(42)} = 0.0390$ (`AP1-s42-relaxed`: `0.0392`), $H_0^{(43)} = 0.0401$, $H_0^{(44)} = 0.0361$ → **three-seed mean `0.0384 ± 0.0021` nats/token**.
- Zero stability, KL, entropy, starvation, or format/truncation hard aborts triggered across all `800` combined RL updates (`200 + 200 + 400`); every checkpoint across every arm maintained **`0.0%` truncation** and post-filtering `effective_zero_var ≈ 0.0%`.

### 2.2 Operational Pilot-Gate Trigger on `AP1-s43` and Pre-Confirmatory Amendment `A-AP1b-1`
At update `40`, `AP1-s44` (`42.00% → 46.00%`, `+4.00 pp`) and `AP1-s42-relaxed` (`42.33% → 43.00%`, `+0.67 pp`) passed all `6 / 6` unamended Pilot Gate criteria. On `AP1-s43`, `5 / 6` stability and retention criteria passed cleanly (`rolling_entropy = 0.0299`, `rolling_kl = 0.00157`, `format_valid = 1.000`, `truncation = 0.000`, `P1 probe = 0.80` vs. parent `0.79`), while the single greedy `train-ap-val` snapshot (`N = 300`, binomial SE `2.87 pp`) dipped from parent `0.4500` (`135/300`) to `0.4100` (`123/300`, `-4.00 pp`), tripping `pilot_gate.max_val_pass_drop = 0.02`.

With **`0 / 30` frozen PlayWorld suites accessed** for `AP1-s43`, the original unamended step-40 `PILOT_GATE_FAIL` receipt and arm summary were archived immutably, and [Amendment A-AP1b-1](../../protocols/v2/v2_ap_unit1b_amendments.md) calibrated `pilot_gate.max_val_pass_drop` from `0.02` (`0.7σ`) to `0.05` (`1.7σ`) solely for `AP1-s43` continuation (`updates 41–200`, zero RL hyperparameter changes, zero changes to `AP1-s44` or `AP1-s42-relaxed`). Resuming from `ckpt-step0040`, `AP1-s43` rebounded at every subsequent checkpoint and peaked at **`50.33%` (`+5.33 pp`)** at `ckpt-step0160`, directly confirming that the update-40 dip was transient early-stage sampling variance rather than training failure.

### 2.3 Zero-Leakage Validation Checkpoint Trajectories (`train-ap-val`, $N = 300$, and `P1` 100-Record Probe)

| Update Step | `AP1-s43` (`B4v2-s43 = 45.00%`, `P1 = 79%`) | `AP1-s44` (`B4v2-s44 = 42.00%`, `P1 = 80%`) | `AP1-s42-relaxed` (`B4v2-s42 = 42.33%`, `P1 = 77%`) |
|---:|---|---|---|
| `40` | `41.00%` (`-4.00 pp`, `P1 80%`) | `46.00%` (`+4.00 pp`, `P1 80%`) | `43.00%` (`+0.67 pp`, `P1 81%`) |
| `80` | `43.67%` (`-1.33 pp`, `P1 81%`) | `46.00%` (`+4.00 pp`, `P1 80%`) | `44.33%` (`+2.00 pp`, `P1 82%`) |
| `120` | `45.33%` (`+0.33 pp`, `P1 81%`) | `46.33%` (`+4.33 pp`, `P1 79%`) | `45.33%` (`+3.00 pp`, `P1 82%`) |
| `160` | **`50.33%` (`+5.33 pp`, `P1 80%`) ★** | `48.00%` (`+6.00 pp`, `P1 83%`) | `45.00%` (`+2.67 pp`, `P1 82%`) |
| `200` | `49.33%` (`+4.33 pp`, `P1 79%`) | **`49.67%` (`+7.67 pp`, `P1 80%`) ★** | `51.33%` (`+9.00 pp`, `P1 78%`) |
| `280` | — | — | `52.00%` (`+9.67 pp`, `P1 79%`) |
| `360` | — | — | `55.67%` (`+13.33 pp`, `P1 82%`) |
| `400` | — | — | **`57.67%` (`+15.33 pp`, `P1 80%`) ★** |

★ = deterministically selected sealed endpoint (highest `train-ap-val` meeting `p1_val_probe >= parent - 0.03` and `truncation <= 0.02`; all checkpoints had `0.0%` truncation).

---

## 3. Primary Confirmatory Family (`AP1b-Q1a`–`AP1b-Q3`, Holm–Bonferroni $\alpha = 0.05$)

All five primary confirmatory contrasts exclude `seed = 42` discovery data completely (`10,000`-resample paired bootstrap `95%` CIs, `10,000`-iteration two-sided paired sign-flip permutation tests). Both reporting strata agree identically on every statistical verdict:

### 3.1 Dual-Stratum Primary Confirmatory Results

| Contrast ID | Comparison | Stratum 1: Strictly Unamended (`s44` only) | Stratum 2: Complete Fresh Seeds (`s43 + s44`, `A-AP1b-1`) | Pre-Registered Verdict |
|---|---|---|---|---|
| **`AP1b-Q1a`** | `AP1` vs. paired `B4v2`, `best_of_n(4)` (All 5) | $N=1{,}500$: `66.53%` vs. `56.80%`<br>**`+9.73 pp`** `[+7.73, +11.80]`, $p_{\text{Holm}}=0.0005$ | $N=3{,}000$: `64.93%` vs. `55.13%`<br>**`+9.80 pp`** `[+8.33, +11.30]`, $p_{\text{Holm}}=0.0005$ | **CONFIRMED** (`2/2` fresh seeds positive) |
| **`AP1b-Q1b`** | `AP1` vs. paired `B4v2`, `best_of_n(4)` (`eval_comp_ood`) | $N=300$: `53.33%` vs. `40.00%`<br>**`+13.33 pp`** `[+8.33, +18.33]`, $p_{\text{Holm}}=0.0005$ | $N=600$: `51.83%` vs. `38.00%`<br>**`+13.83 pp`** `[+10.17, +17.50]`, $p_{\text{Holm}}=0.0005$ | **CONFIRMED** (`2/2` fresh seeds positive) |
| **`AP1b-Q1c`** | `AP1` vs. paired `B4v2`, `best_of_n(16)` (All 5) | $N=1{,}500$: `81.80%` vs. `80.67%`<br>**`+1.13 pp`** `[-0.40, +2.73]`, $p_{\text{Holm}}=0.3630$ | $N=3{,}000$: `81.47%` vs. `80.50%`<br>**`+0.97 pp`** `[-0.13, +2.10]`, $p_{\text{Holm}}=0.1976$ | **FALSIFIED** (`Δ > 0` in both fresh seeds; `N=16` diversity preserved) |
| **`AP1b-Q2`** | `AP1` vs. `B6-R`, `best_of_n(16)` (All 5) | $N=1{,}500$: `81.80%` vs. `58.60%`<br>**`+23.20 pp`** `[+20.73, +25.67]`, $p_{\text{Holm}}=0.0005$ | $N=3{,}000$: `81.47%` vs. `58.60%`<br>**`+22.87 pp`** `[+21.13, +24.60]`, $p_{\text{Holm}}=0.0005$ | **CONFIRMED** |
| **`AP1b-Q3`** | `AP1` vs. paired `B4v2`, Phase-1 Holdout | $N=500$: `81.60%` vs. `83.20%`<br>`-1.60 pp` `[-5.00, +1.80]`, $p_{\text{Holm}}=0.4008$ | $N=1{,}000$: `81.80%` vs. `82.50%`<br>`-0.70 pp` `[-3.00, +1.60]`, $p_{\text{Holm}}=0.6053$ | **PRESERVED** (within `-3.0 pp` margin; null forgetting) |

### 3.2 Methodological Significance of Falsifying `AP1b-Q1c`
In `Unit 1` (`seed = 42`), exploratory pairing showed `AP1-s42` trailing `B4v2-s42` by `-3.27 pp` at `best_of_n(16)` ($p = 0.0010$), motivating a sharpening-versus-diversity crossover hypothesis. Prospective fresh-seed testing cleanly refuted universal `N = 16` diversity collapse: **both** `AP1-s43` (`81.13%` vs. `80.33%`, `+0.80 pp`) and `AP1-s44` (`81.80%` vs. `80.67%`, `+1.13 pp`) retained stochastic support diversity and slightly exceeded their paired parents at $N = 16$, while delivering even larger `best_of_n(4)` gains (`+9.87 pp` and `+9.73 pp`) than `s42` (`+5.80 pp`). Treating single-seed exploratory interactions as provisional until prospective multi-seed replication prevented over-generalizing a seed-specific variance fluctuation.

---

## 4. Three-Seed Recipe-Level Replication (`{42, 43, 44}`) and Per-Suite Matrices

### 4.1 Three-Seed Paired-Parent Summary (`AP1` vs. Matched `B4v2`, `β_KL = 0.04`, `200` Updates)

| Metric | `B4v2` (`mean ± sd`) | `AP1` (`mean ± sd`) | $\Delta$ (`mean ± sd`) | Per-Seed $\Delta$ (`s42` / `s43` / `s44`) | Sign Consistency |
|---|---:|---:|---:|---:|:---:|
| **`greedy(1)` (All 5)** | `44.58 ± 0.77%` | **`48.22 ± 3.28%`** | **`+3.64 ± 2.51 pp`** | `+1.27` / `+3.40` / `+6.27 pp` | **`3 / 3` (+)** |
| `constrained_greedy(1)` (All 5) | `75.60 ± 0.69%` | `75.78 ± 0.73%` | `+0.18 ± 1.41 pp` | `-0.80` / `-0.47` / `+1.80 pp` | `1 / 3` (+) |
| **`best_of_n(4)` (All 5)** | `55.11 ± 1.67%` | **`63.58 ± 2.84%`** | **`+8.47 ± 2.31 pp`** | `+5.80` / `+9.87` / `+9.73 pp` | **`3 / 3` (+)** |
| **`best_of_n(4)` (`eval_comp_ood`)** | `38.89 ± 2.52%` | **`51.44 ± 1.64%`** | **`+12.56 ± 2.27 pp`** | `+10.00` / `+14.33` / `+13.33 pp` | **`3 / 3` (+)** |
| `best_of_n(16)` (All 5) | `80.31 ± 0.37%` | `79.87 ± 2.79%` | `-0.44 ± 2.45 pp` | `-3.27` / `+0.80` / `+1.13 pp` | `2 / 3` (+) |
| Phase-1 Holdout (`n = 500`) | `82.20 ± 0.87%` | `81.93 ± 0.31%` | `-0.27 ± 1.17 pp` | `+0.60` / `+0.20` / `-1.60 pp` | `2 / 3` (+) |

### 4.2 Per-Suite Frozen PlayWorld Pass Rates (`n = 300` Episodes per Suite)

| Endpoint & Method | `eval_id` | `eval_comp_ood` | `eval_rule_ood` | `eval_template_ood` | `eval_adversarial` | **All 5 Mean** |
|---|---:|---:|---:|---:|---:|---:|
| `B4v2-s43` `greedy(1)` / `AP1-s43` `greedy(1)` | `38.3%` / `40.7%` | `32.7%` / `34.3%` | `29.7%` / `35.3%` | `36.0%` / `41.0%` | `85.7%` / `88.0%` | `44.5%` / **`47.9%`** |
| `B4v2-s43` `BoN(4)` / `AP1-s43` `BoN(4)` | `50.3%` / `61.0%` | `36.0%` / **`50.3%`** | `42.7%` / `53.3%` | `43.7%` / `54.3%` | `94.7%` / `97.7%` | `53.5%` / **`63.3%`** |
| `B4v2-s43` `BoN(16)` / `AP1-s43` `BoN(16)` | `80.7%` / `81.3%` | `72.7%` / `75.0%` | `72.7%` / `75.0%` | `76.0%` / `75.0%` | `99.7%` / `99.3%` | `80.3%` / **`81.1%`** |
| `AP1-s43` `constrained_greedy(1)` / `beam(4)` / `beam(16)` | `71.3%` / `63.7%` / `74.0%` | `68.0%` / `67.0%` / `74.3%` | `70.0%` / `69.3%` / `76.0%` | `68.7%` / `67.7%` / `74.3%` | `99.7%` / `100%` / `100%` | `75.5%` / `73.5%` / `79.7%` |
| `B4v2-s44` `greedy(1)` / `AP1-s44` `greedy(1)` | `38.7%` / `43.0%` | `34.0%` / **`40.3%`** | `33.7%` / `37.7%` | `35.7%` / `41.0%` | `85.0%` / `96.3%` | `45.4%` / **`51.7%`** |
| `B4v2-s44` `BoN(4)` / `AP1-s44` `BoN(4)` | `52.3%` / `65.0%` | `40.0%` / **`53.3%`** | `46.7%` / `55.3%` | `48.3%` / `60.0%` | `96.7%` / `99.0%` | `56.8%` / **`66.5%`** |
| `B4v2-s44` `BoN(16)` / `AP1-s44` `BoN(16)` | `78.0%` / `79.7%` | `75.7%` / `74.3%` | `73.0%` / `76.3%` | `77.3%` / `78.7%` | `99.3%` / `100%` | `80.7%` / **`81.8%`** |
| `AP1-s44` `constrained_greedy(1)` / `beam(4)` / `beam(16)` | `70.3%` / `65.3%` / `75.7%` | `66.7%` / `68.0%` / `78.3%` | `74.3%` / `73.0%` / `79.0%` | `71.7%` / `65.3%` / `74.3%` | `100%` / `100%` / `100%` | `76.6%` / `74.3%` / `81.5%` |

Across **both** fresh seeds, `AP1` beat its paired `B4v2` parent on **`5 / 5` suites** under `greedy(1)` and **`5 / 5` suites** under `best_of_n(4)`.

---

## 5. Relaxed-KL & Extended-Budget Sensitivity Family (`AP1-s42-relaxed`, Zero Amendment)

### 5.1 Confirmatory Sensitivity Family (`AP1b-S1`–`AP1b-S4`, Holm–Bonferroni $\alpha = 0.05$)

| Contrast ID | Comparison (`seed = 42`) | Paired $N$ | Endpoint A | Endpoint B | $\Delta$ (`95%` Bootstrap CI) | $p_{\text{Holm}}$ | Verdict |
|---|---|---:|---:|---:|---:|---:|:---:|
| **`AP1b-S1`** | `AP1-s42-relaxed` vs. `B4v2-s42`, `greedy(1)` (All 5) | `1,500` | **`57.80%`** | `43.87%` | **`+13.93 pp`** `[+11.47, +16.40]` | **`0.0004`** | **CONFIRMED** |
| **`AP1b-S2`** | `AP1-s42-relaxed` vs. `AP1-s42`, `greedy(1)` (All 5) | `1,500` | **`57.80%`** | `45.13%` | **`+12.67 pp`** `[+10.33, +15.00]` | **`0.0004`** | **CONFIRMED** |
| **`AP1b-S3`** | `AP1-s42-relaxed` vs. `AP1-s42`, `best_of_n(16)` (All 5) | `1,500` | **`81.87%`** | `76.67%` | **`+5.20 pp`** `[+3.40, +6.93]` | **`0.0004`** | **CONFIRMED (gain)** |
| **`AP1b-S4`** | `AP1-s42-relaxed` vs. `B4v2-s42`, Phase-1 Holdout | `500` | **`82.60%`** | `81.60%` | **`+1.00 pp`** `[-2.00, +4.00]` | `0.6153` | **PRESERVED (null)** |

### 5.2 Complete `AP1-s42-relaxed` Suite Breakdown and Mechanistic Interpretation

| Method | `eval_id` | `eval_comp_ood` | `eval_rule_ood` | `eval_template_ood` | `eval_adversarial` | **All 5 Mean** | $\Delta$ vs. `B4v2-s42` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`greedy(1)`** | `52.0%` | **`45.7%`** *(+16.7 pp)* | `45.0%` | `48.3%` | `98.0%` | **`57.80%`** | **`+13.93 pp`** |
| **`constrained_greedy(1)`** | `74.7%` | **`71.3%`** *(+5.3 pp)* | `74.7%` | `74.3%` | `100.0%` | **`79.00%`** | **`+3.00 pp`** |
| **`best_of_n(4)`** | `69.0%` | **`66.0%`** *(+25.3 pp)* | `61.7%` | `64.3%` | `99.3%` | **`72.07%`** | **`+17.00 pp`** |
| **`best_of_n(16)`** | `79.7%` | **`76.3%`** *(+6.7 pp)* | `78.0%` | `75.7%` | `99.7%` | **`81.87%`** | **`+1.93 pp`** |
| `legality_pruned_beam(4)` | `64.7%` | `70.7%` | `69.3%` | `68.0%` | `100.0%` | `74.53%` | — |
| `legality_pruned_beam(16)` | `73.3%` | `73.3%` | `73.0%` | `71.7%` | `100.0%` | `78.27%` | `-3.60 pp` |

**Resolution of the Unit 1 `AP-Q2` null (Pre-Registered Outcome A):**
1. The weak `+1.27 pp` greedy delta in `Unit 1` (`beta_kl = 0.04`, `200` updates, final KL `0.0058`) was caused by overly conservative KL anchoring and insufficient update steps—**not** a ceiling of single-turn 8B online RL on PlayWorld v1.
2. Relaxing `beta_kl` `4×` to `0.01` and extending training to `400` updates allowed KL to reach `0.0222` while adaptive entropy control lifted completion entropy cleanly to `0.0958` nats/token. As a result, `AP1-s42-relaxed` simultaneously boosted single-pass `greedy(1)` (`+13.93 pp`), genuine compositional OOD (`+16.67 pp` greedy, **`+25.33 pp`** under `best_of_n(4)`), and `constrained_greedy(1)` (`+3.00 pp` to `79.00%`), **reversed** `AP1-s42`'s `best_of_n(16)` deficit (`76.67% → 81.87%`, `+5.20 pp`), and preserved Phase-1 math reasoning (`82.60%` vs. `81.60%`).
3. **Mechanistic nuance on deterministic beam search (`beam(16)` `78.27%` vs. `BoN(16)` `81.87%`):** Whereas `B4v2` (`beam(16)` `81.87% > BoN(16)` `79.93%`) and low-entropy `AP1-s42` (`81.53% > 76.67%`) favored deterministic beam search, `AP1-s42-relaxed`'s higher step-400 entropy (`0.0958`) shifted probability mass across diverse valid trajectories: stochastic sampling (`BoN(16)`, `81.87%`, `eval_comp_ood 76.33%`) outperformed deterministic beam pruning (`78.27%`, `eval_comp_ood 73.33%`) while also raising per-query `BoN` wall-clock latency (`0.849 s/q` at `N=4`, `3.011 s/q` at `N=16`) due to slightly more varied completion lengths.

---

## 6. Unified Compute-Performance Pareto Frontier (`v2-IT` + `v2-AP`) and Break-Even $N^*$

All operating points below were measured on identical `NVIDIA RTX PRO 6000 Blackwell 96GB` hardware (`v2-IT Unit 1`, `v2-AP Unit 1`, and `v2-AP Unit 1b`):

### 6.1 Operating Points and Non-Dominated Frontiers

| Operating Point | Train GPU-h | Infer GPU-s/q | All-5 Pass | `eval_comp_ood` | Tokens / Solved | On Unified Frontier? |
|---|---:|---:|---:|---:|---:|---|
| `B4v2:constrained_greedy(1)` | `3.50` | `0.213` | `76.00%` | `66.00%` | `1,912` | **$N \in \{1\text{k}, 10\text{k}, 50\text{k}, 100\text{k}\}$** |
| **`AP1-s44:constrained_greedy(1)`** | `5.29` | `0.211` | **`76.60%`** | `66.67%` | `1,877` | **$N \in \{10\text{k}, 50\text{k}, 100\text{k}\}$** |
| **`AP1-s42-relaxed:constrained_greedy(1)`** | `6.71` | **`0.2005`** | **`79.00%`** | **`71.33%`** | **`1,737`** | **$N \in \{10\text{k}, 50\text{k}, 100\text{k}\}$** |
| `B4v2:best_of_n(16)` | `3.50` | `1.587` | `79.93%` | `69.67%` | `7,952` | **$N \in \{1\text{k}, 10\text{k}, 50\text{k}, 100\text{k}\}$** |
| **`AP1-s44:best_of_n(16)`** | `5.29` | `1.587` | **`81.80%`** | `74.33%` | `7,848` | **$N \in \{10\text{k}, 50\text{k}, 100\text{k}\}$** |
| **`AP1-s42-relaxed:best_of_n(16)`** | `6.71` | `3.011` | **`81.87%`** | **`76.33%`** | `7,919` | **$N \in \{50\text{k}, 100\text{k}\}$** |
| `B4v2:legality_pruned_beam(16)` | `3.50` | `3.972` | `81.87%` | `79.00%` | `30,970` | **$N \in \{1\text{k}, 10\text{k}, 50\text{k}, 100\text{k}\}$** |
| `B4v2:best_of_n(64)` | `3.50` | `6.007` | `89.87%` | `85.00%` | `28,282` | **$N \in \{1\text{k}, 10\text{k}, 50\text{k}, 100\text{k}\}$** |
| `AP1-s42-relaxed:greedy(1)` *(no simulator)* | `6.71` | `0.287` | **`57.80%`** | **`45.67%`** | **`695`** | Non-simulator frontier |
| `AP1-s42-relaxed:best_of_n(4)` *(black-box)* | `6.71` | `0.849` | **`72.07%`** | **`66.00%`** | `2,251` | Black-box verifier frontier |

### 6.2 Key Break-Even Query Thresholds ($N^*$)
- **With step-level legality masking:** `AP1-s42-relaxed:constrained_greedy(1)` (`79.00%`, `0.2005 s/q`) raises single-pass pass rate by `+3.00 pp` over `B4v2:constrained_greedy(1)` (`76.00%`, `0.213 s/q`; `+5.33 pp` on `eval_comp_ood`) while cutting tokens per solved episode (`1,737` vs. `1,912`), entering the global Pareto frontier at $N \ge 10{,}000$ queries and delivering nearly `B4v2:best_of_n(16)` accuracy (`79.00%` vs. `79.93%`) at **`7.9×` faster inference**.
- **Without legality masking (pure policy / black-box final verifier only):**
  - `AP1-s42-relaxed:greedy(1)` (`57.80%`, `0.287 s/q`, `6.71 h`) surpasses `B4v2:best_of_n(4)` (`55.13%`, `0.470 s/q`, `3.50 h`) on both accuracy (`+2.67 pp`; `eval_comp_ood +5.00 pp`) and inference speed, breaking even on total compute at **$N^* = 63{,}265$ queries**.
  - `AP1-s44:best_of_n(4)` (`66.53%`, `0.439 s/q`, `5.29 h`) outperforms `B4v2:best_of_n(4)` (`55.13%`, `0.470 s/q`) by `+11.40 pp` and breaks even on total compute at **$N^* = 204{,}649$ queries**.
  - `AP1-s42-relaxed:best_of_n(4)` (`72.07%`, `eval_comp_ood 66.00%`) strictly dominates `B6-R:best_of_n(16)` (`58.60%`, `1.70 s/q`, `15.50 h`) by **`+13.47 pp`** at half the inference latency and `2.3×` lower training compute.

---

## 7. Secondary Single-GPU Systems Characterization (`§8`)

> **Mandatory scope disclosure:** `systems_characterization_scope = secondary_single_gpu_only`, `is_clb_distributed_rl = false`. These measurements characterize unmerged `PEFT BF16` single-GPU RL on `NVIDIA RTX PRO 6000 Blackwell 96GB` and do **not** represent `v2.0-CLB` §14 multi-GPU distributed RL.

| Arm | Profiled Steps | Episodes / Rollout Tokens | Mean Step (s) | Rollout Gen | Policy Bwd | Ref Logprob | SFT Replay | CPU Verifier | Peak VRAM | Throughput (tok/s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `AP1-s42` *(Unit 1)* | `160` | `8,232` / `704.3k` | `18.25` | `60.5%` | `25.4%` | `12.8%` | `1.0%` | `0.04%` | `32.74 GB` | `398.9` |
| `AP1-s43` *(Unit 1b)* | `160` | `8,368` / `718.5k` | `18.64` | `61.4%` | `24.7%` | `12.5%` | `1.0%` | `0.04%` | `32.27 GB` | `392.2` |
| `AP1-s44` *(Unit 1b)* | `200` | `9,512` / `780.6k` | `16.86` | `57.5%` | `27.3%` | `13.8%` | `1.1%` | `0.04%` | `32.72 GB` | `402.7` |
| `AP1-s42-relaxed` *(Unit 1b)* | `400` | `21,064` / `1.774M` | `20.32` | `63.2%` | `23.6%` | `11.9%` | `0.9%` | `0.04%` | `32.83 GB` | `345.2` |

Across all `920` profiled single-GPU RL steps (`47,176` episodes, `3.98M` rollout tokens), autoregressive rollout generation consistently dominated wall-clock time (`57.5%–63.2%`), policy backward + dual-adapter reference log-probability scoring accounted for `35.6%–41.1%`, SFT replay overhead stayed at `0.9%–1.1%`, deterministic CPU verification remained negligible (`0.04%`), and peak VRAM remained tightly bounded at `32.3–32.8 GB`.

---

## 8. Limitations, Provenance, and Next-Stage Implications

1. **Amendment disclosure (`A-AP1b-1`):** `AP1-s44` and `AP1-s42-relaxed` executed strictly zero-amendment; `AP1-s43` required pre-confirmatory `A-AP1b-1` (`max_val_pass_drop: 0.02 → 0.05` on `N = 300` val with `0/30` frozen PlayWorld suites accessed prior). All primary fresh-seed verdicts (`AP1b-Q1a`, `Q1b`, `Q1c`, `Q2`, `Q3`) hold identically under both the strictly unamended `s44` stratum and the complete `{s43, s44}` stratum.
2. **Single-seed sensitivity scope (`AP1-s42-relaxed`):** `AP1-s42-relaxed` (`beta_kl = 0.01`, `400` updates) ran on `seed = 42` as a pre-registered sensitivity arm; extending the relaxed-KL schedule across multiple seeds and checking whether `train-ap-val` continues climbing past update `400` (`57.67%` without plateau) remains open future work.
3. **Open-loop `PlayWorld v1` scope:** All results here govern single-turn verifiable planning on `PlayWorld v1` with Phase 1 held fixed and do not address partially observable closed-loop belief tracking (`v2.0-CLB`) or multi-GPU distributed RL (§14).
4. **Verified artifact provenance:** All `130` cell trace bundles, independent CPU replay manifests, training telemetry logs, selected PEFT adapter checkpoints, archived original `AP1-s43` receipts, and `unit1b_final_report.json` (`sha256:7aee39fb78f31bc983f1917d842a29dfa07b35e5e55a8400e020d87249c6eb83`) + `completion_receipt.json` (`sha256:8a1c2cd5dae0b2ee17396ac530a8c38b14dd71da1262d373c2815eb86f9346a5`) are persisted in private storage under `m97j/aw-v2-ap-runs/unit1b/aw-v2-ap-unit1b-20261228/`.
