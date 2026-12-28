# Protocol v2-AP (Unit 1b) — Pre-Registration: Three-Seed Paired-Parent Confirmatory Replication and Relaxed-KL Sensitivity on PlayWorld v1

**Status:** Pre-registered (`2026-12-28`, frozen in git prior to any Unit 1b GPU allocation, calibration, training, or evaluation run; zero-amendment target).
**Track:** `v2-AP` — Agent Capability Scaling ([`docs/roadmap.md`](../../roadmap.md) §3, §4, §7, §8, §10, §11).
**Predecessor:** [`v2_ap_unit1_registration.md`](v2_ap_unit1_registration.md) ([Unit 1 report](../../reports/v2/v2-ap-unit1-rl-report.md); [Amendment A-AP1](v2_ap_unit1_amendments.md)).
**Configuration file:** [`configs/protocols/v2_ap/unit1b_playworld_v1.yaml`](../../../configs/protocols/v2_ap/unit1b_playworld_v1.yaml).
**Implementation package:** `src/axiom_world/v2_ap/` (`scripts/v2_ap/run_v2_ap_unit1b_analysis.py`).

> **Scope, novelty framing, and separation from `v2.0-CLB`:** This study governs **v2-AP Unit 1b** on fully observable `PlayWorld v1`. It holds **Phase 1 unchanged** (frozen v1 `B1v2 / P1` lineage via paired v1 `B4v2` seed checkpoints `s42`, `s43`, `s44`) and makes **no claim of algorithmic novelty**. Zero `v2.0-CLB` checkpoints or suites are accessed, `is_clb_distributed_rl = false`, and no result in this study enters `v2.0-CLB` evaluation or gate adjudication ([`experiment_protocol_v2.0-CLB.md`](experiment_protocol_v2.0-CLB.md) §22). All single-GPU throughput, memory, and step-phase measurements are explicitly labelled **`systems_characterization_scope = secondary_single_gpu_only`** ([`docs/roadmap.md`](../../roadmap.md) §8). All five frozen PlayWorld v1 evaluation suites are interpreted strictly under [Technical Report v1.3](../../reports/v1/axiom-world-tech-report-v1.md) and [v1 Amendment A-5](../v1/amendments.md).

---

## 1. Scientific Motivation and Pre-Registered Questions

Protocol `v2-AP Unit 1` ([`v2-ap-unit1-rl-report.md`](../../reports/v2/v2-ap-unit1-rl-report.md), seed `42`) established three results on `PlayWorld v1` while leaving two core questions open for prospective confirmation:

1. **Multi-seed recipe validity and promotion of the sharpening-versus-diversity crossover (`AP1b-Q1a`–`AP1b-Q3`):** In Unit 1 (`seed = 42`), regularized single-GPU online RL (`AP1-s42`) confirmed recovery over v1 `B6-R` (`greedy +10.07 pp`, `best_of_n(16) +18.07 pp`, $p_{\text{Holm}} = 0.0005$) with zero Phase-1 math forgetting (`82.2%` vs. `81.6%`), while exploratory paired contrasts uncovered a striking budget crossover against parent `B4v2-s42`: `AP1-s42` outperformed `B4v2-s42` at **`best_of_n(4)`** (`+5.80 pp` pooled, $p = 0.0001$; **`+10.00 pp`** on genuine compositional OOD `eval_comp_ood`, $p = 0.0014$), whereas higher-entropy `B4v2-s42` overtook `AP1-s42` at **`best_of_n(16)`** (`-3.27 pp`, $p = 0.0010$). Because `Unit 1` ran one seed (`42`) and the `BoN(4)` vs. `BoN(16)` crossover was exploratory, `Unit 1b` promotes this crossover to a **prospective primary confirmatory hypothesis family strictly on two fresh paired parent-and-RL seeds (`43` and `44`, zero overlap with `seed = 42` discovery data)**, lifting the comparison from single-endpoint contrast to recipe-level 3-seed replication ([`docs/roadmap.md`](../../roadmap.md) §3).
2. **Resolving the `AP-Q2` greedy null via a single relaxed-KL / extended-budget sensitivity arm (`AP1b-S1`–`AP1b-S4`):** In Unit 1, `AP1-s42` (`beta_kl = 0.04`, `200` updates) stayed very close to `B4v2-s42` (`final 20-step mean KL = 0.0058`, `max KL = 0.0176`) and yielded a non-significant `+1.27 pp` pooled greedy delta (`p_Holm = 0.8063`). `Unit 1b` registers one combined relaxation arm (`AP1-s42-relaxed`: `beta_kl = 0.01`, `400` updates) to separate three falsifiable explanations:
   - **Outcome A (Conservative KL/budget):** Relaxing KL `4×` and doubling updates unlocks a significant `greedy(1)` gain over `B4v2-s42` without collapsing `best_of_n(16)` or Phase-1 math retention.
   - **Outcome B (Continuous KL–sharpening–diversity–retention Pareto trade-off):** Relaxing KL raises `greedy(1)` (or `BoN(4)`) while deepening `best_of_n(16)` diversity loss and/or degrading Phase-1 math retention, empirically mapping the smooth frontier between `B4v2` ($\mathrm{KL}=0$), `AP1` ($\beta_{\text{KL}}=0.04, 200$), `AP1-relaxed` ($\beta_{\text{KL}}=0.01, 400$), and unregularized `B6-R` ($\beta_{\text{KL}}=0$).
   - **Outcome C (Single-turn 8B RL ceiling):** Even under relaxed KL and doubled updates, `greedy(1)` remains statistically flat or hits a pre-registered collapse abort, bounding open-loop single-GPU RL gains transparently.

---

## 2. Cryptographically Pinned Paired-Parent 3-Seed Lineage and Serving Contract

All three v1 `B4v2` final-stage seeds (`42`, `43`, `44`) are verified present on Hugging Face with identical architecture (`Qwen/Qwen3-8B-Base`, `r = 16`, `lora_alpha = 32`, `modules_to_save: [lm_head, embed_tokens]`, `2,663,975,192` bytes, `506` tensors). `Unit 1b` therefore executes **paired-parent replication** (`B4v2-s43 → AP1-s43`, `B4v2-s44 → AP1-s44`) alongside the completed `s42` anchor:

| Arm ID | Role | Parent HF Repo & Exact Revision | Parent `adapter_model.safetensors` SHA-256 | RL Seed | $\beta_{\text{KL}}$ | Updates | Stage A Calibration |
|---|---|---|---|---:|---:|---:|---|
| `AP1-s42` *(anchor)* | Completed Unit 1 (`aw-v2-ap-unit1-20261228`) | `m97j/aw-runs-b4` @ `ef9a32095d5c4ed10fe4ab9b5914b320a89dd024` | `5ba729c8dedb25ea4b440ca6e85b49a08c3c62bd973a5223fb319974a59e4f4a` | `42` | `0.04` | `200` | Completed (`0.618 GPU-h`) |
| **`AP1-s43`** | **Fresh paired confirmatory seed 43** | `m97j/aw-runs-seeds` @ `b49b5aa9cd94afa4df0f34304fee1daaad08331c` | `701d4344cc6facb2e52025865bc9299b5081f0c0d61675459214f86dbdb99a96` | `43` | `0.04` | `200` | Fresh `B4v2-s43` ($K=8$, `2,400` prompts) |
| **`AP1-s44`** | **Fresh paired confirmatory seed 44** | `m97j/aw-runs-seeds` @ `e264e6abcd31a59be9d6f42ad4a64b8938240dde` | `9e578ea05697f71709ae2161c5985529d3809a6703206bfc4032eea59b7e6126` | `44` | `0.04` | `200` | Fresh `B4v2-s44` ($K=8$, `2,400` prompts) |
| **`AP1-s42-relaxed`** | **Relaxed-KL / 400-update sensitivity arm** | `m97j/aw-runs-b4` @ `ef9a32095d5c4ed10fe4ab9b5914b320a89dd024` | `5ba729c8dedb25ea4b440ca6e85b49a08c3c62bd973a5223fb319974a59e4f4a` | `42` | **`0.01`** | **`400`** | **Exact SHA-verified reuse of Unit 1 Stage A** |

**Immutable serving invariants:**
- Base model: `Qwen/Qwen3-8B-Base`, revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`, `bfloat16`, `sdpa`.
- **Unmerged `PEFT BF16` only (`merge_adapter = false`):** Neither training nor evaluation calls `merge_and_unload()`. Training loads one base model with dual unmerged adapters (`"policy"` trainable + `"ref"` frozen seed-matched parent); evaluation mounts each adapter on a fresh clean base-model instance.
- **Directory hygiene on `B4v2-s44`:** Only top-level adapter files (`artifacts/final_adapter/adapter_config.json`, `adapter_model.safetensors`, tokenizer files) are fetched, excluding the unrelated nested `ref/` subdirectory left by an earlier commit in `m97j/aw-runs-seeds`. Every loaded parent adapter is verified fail-closed against its exact SHA-256 above before calibration or training.
- **Matched within-seed parent baselines (`B4v2-s43`, `B4v2-s44`):** Because `v2-IT Unit 1` evaluated only `B4v2-s42`, `Unit 1b` evaluates frozen `B4v2-s43` and `B4v2-s44` on `greedy(1)`, `constrained_greedy(1)`, `best_of_n(4)`, `best_of_n(16)` (`20` cells each = `6,000` episodes per parent, `100%` CPU-replayed) plus the `500`-record frozen Phase-1 holdout under the identical serving backend, enabling exact within-seed paired comparisons (`AP1-s43` vs. `B4v2-s43`, `AP1-s44` vs. `B4v2-s44`).

---

## 3. Zero-Amendment Calibrated Guardrails, Training Objective, and Checkpoint Selection

### 3.1 Pre-Calibrated Entropy Guardrails (Zero-Amendment Contract)
`Unit 1` measured that unmodified `B4v2` under unmerged `PEFT BF16` on structured PlayWorld JSON completions has initial step `1–5` mean token entropy $H_0 = 0.0390$ nats/token (~85% deterministic JSON syntax tokens), which triggered an operational threshold calibration ([Amendment A-AP1](v2_ap_unit1_amendments.md)). `Unit 1b` locks those empirically calibrated thresholds **prior to execution** across all three new arms so no mid-run amendment is needed:

| Guardrail / Gate Parameter | Locked Pre-Registered Value (`Unit 1b`) | Basis |
|---|---:|---|
| `guardrails.min_rolling_entropy` (hard abort, `20` consecutive updates) | **`0.012`** nats/token | $\approx 31\%$ of empirical $H_0 = 0.0390$ (above v1 `0.008` collapse) |
| `pilot_gate.min_entropy` / `max_entropy` (at update `40`) | **`[0.020, 0.400]`** nats/token | $\approx 51\%$ of empirical $H_0 = 0.0390$ |
| `guardrails.max_rolling_kl` (hard abort, `15` consecutive updates) | **`0.35`** nats/token | Identical to `Unit 1` |
| `pilot_gate.max_kl` (at update `40`) | **`0.20`** nats/token | Identical to `Unit 1` |
| `guardrails.max_effective_zero_var_frac` (`30` consecutive updates) | **`0.65`** | Identical to `Unit 1` |
| `guardrails.min_format_valid_rate` / `max_truncation_rate` (`15` consecutive) | **`0.85`** / **`0.10`** | Identical to `Unit 1` |
| `pilot_gate.max_val_pass_drop` / `max_p1_probe_drop` / `max_truncation_rate` | **`0.02`** / **`0.04`** / **`0.02`** | Identical to `Unit 1` |
| `checkpoint_selection.max_p1_probe_drop` / `max_truncation_rate` | **`0.03`** / **`0.02`** | Identical to `Unit 1` |

Every arm also logs its own empirical steps `1–5` baseline entropy $H_0^{(s)}$ for full diagnostic traceability.

### 3.2 Prompt Pool, Curriculum, Objective, and Checkpoint Schedule
- **Leakage-checked prompt pool:** Uses the identical `seed = 20261228` BFS-verified pool (`2,400` `train-ap-*`, `300` `train-ap-val-*`, `2,400` PlayWorld SFT replay; zero `eval_family_ids` overlap; zero `capacity + deposit` primitive pair).
- **RL objective (identical to `Unit 1` except `AP1-s42-relaxed`'s `beta_kl = 0.01` and `total_updates = 400`):** `pass_gated` verifier reward, $G = 8$ rollouts/prompt, `4` active prompts/update, DAPO dynamic filtering (`binary_zero_var`, up to `3` resamples), Dr.GRPO centered unbiased advantages, asymmetric token-normalized clipping (`[0.20, 0.28]`), Schulman `k3` parent KL, adaptive entropy bonus (`base = 0.01`, `max = 0.04`, `floor = 0.06`, `ceiling = 0.25`), `lr = 2.0e-6` (`10`-update linear warmup, `max_grad_norm = 1.0`), and disjoint SFT replay (`coef = 0.15` every `2` updates, `70%` PlayWorld / `30%` `p1_general_sft.jsonl`, strictly disjoint from `500`-record `p1_general_holdout.jsonl`).
- **Curriculum & checkpoint schedules:**
  - `AP1-s43`, `AP1-s44` (`200` updates): Stage 1 `1–70` (`0–35%`), Stage 2 `71–150` (`35–75%`), Stage 3 `151–200` (`75–100%`); checkpoints at `{40, 80, 120, 160, 200}`.
  - `AP1-s42-relaxed` (`400` updates): Stage 1 `1–140` (`0–35%`), Stage 2 `141–300` (`35–75%`), Stage 3 `301–400` (`75–100%`); checkpoints at `{40, 80, 120, 160, 200, 280, 360, 400}`.
- **Zero-leakage checkpoint selection:** Each arm selects its single sealed endpoint strictly by highest `train-ap-val` (`300` prompts) greedy pass rate among checkpoints satisfying `p1_val_probe >= parent_p1_probe - 0.03` and `truncation_rate <= 0.02` (deterministic tie-break: higher `p1_val_probe`, earlier step). Frozen PlayWorld evaluation suites are accessed **strictly once per arm**, only after that arm's checkpoint is sealed.

---

## 4. Evaluation Matrix, Pre-Registered Confirmatory Families, and Unified Pareto Frontier

### 4.1 Evaluation Scope and Independent CPU Replay
- **Each of the `3` new RL arms (`AP1-s43`, `AP1-s44`, `AP1-s42-relaxed`):** Full `30 / 30` frozen PlayWorld v1 cells (`5` suites × `6` methods: `greedy(1)`, `constrained_greedy(1)`, `best_of_n(4)`, `best_of_n(16)`, `legality_pruned_beam(4)`, `legality_pruned_beam(16)`; `T = 1.0`, `top_p = 0.95`, `max_new_tokens = 768`) + `500`-record frozen Phase-1 GSM8K/MATH holdout (`ExactAnswerVerifier`).
- **Each of the `2` fresh paired parents (`B4v2-s43`, `B4v2-s44`):** Matched `20 / 20` confirmatory cells (`5` suites × `4` methods: `greedy(1)`, `constrained_greedy(1)`, `best_of_n(4)`, `best_of_n(16)`) + `500`-record frozen Phase-1 GSM8K/MATH holdout.
- **Total new evaluation scope:** `130` PlayWorld cells (`39,000` episodes, `100%` independently replayed on CPU through `default_playworld_verifier()` requiring `all_replays_exact_match = true`) + `2,500` Phase-1 holdout evaluations. Every frozen suite is SHA-verified against `freeze_manifest.json` (`sha256:3cdcbc30...`).

### 4.2 Primary Confirmatory Family (`AP1b-Q1a`–`AP1b-Q3`, Holm–Bonferroni $\alpha = 0.05$, Fresh Seeds `{43, 44}` Only)

To guarantee zero double-dipping on `seed = 42` discovery data, all five primary confirmatory tests evaluate strictly the **pooled fresh unseen seeds `{43, 44}`** (`10,000`-resample paired bootstrap `95%` CIs and `10,000`-iteration two-sided paired sign-flip permutation tests, `seed = 42`), with per-seed (`s43`, `s44`) and 3-seed (`{42, 43, 44}` `mean ± sd`, sign consistency) summaries reported alongside:

| Contrast ID | Comparison (Fresh Seeds `43` & `44` Pooled) | Paired $N$ | Pre-Registered Prediction & Falsification Boundary |
|---|---|---:|---|
| **`AP1b-Q1a`** | `AP1` vs. paired `B4v2` under **`best_of_n(4)`** (All 5 suites) | `3,000` | Promoted sharpening hypothesis: $\Delta > 0$ and $p_{\text{Holm}} < 0.05$ (and positive in both `s43` and `s44`). Falsified if $\Delta \le 0$ or n.s. |
| **`AP1b-Q1b`** | `AP1` vs. paired `B4v2` under **`best_of_n(4)`** on **`eval_comp_ood`** | `600` | Promoted compositional-OOD sharpening hypothesis: $\Delta > 0$ and $p_{\text{Holm}} < 0.05$. Falsified if $\Delta \le 0$ or n.s. |
| **`AP1b-Q1c`** | `AP1` vs. paired `B4v2` under **`best_of_n(16)`** (All 5 suites) | `3,000` | Promoted diversity-reversal crossover: $\Delta < 0$ (`B4v2 > AP1`) and $p_{\text{Holm}} < 0.05$. Falsified if $\Delta \ge 0$ or n.s. (which indicates `AP1` retains `N = 16` diversity). |
| **`AP1b-Q2`** | `AP1` (`s43, s44`) vs. `B6-R` under **`best_of_n(16)`** (All 5 suites) | `3,000` | Multi-seed stochastic search recovery over v1 GRPO: $\Delta > 0$ and $p_{\text{Holm}} < 0.05$ (`greedy(1)` recovery reported as accompanying check). |
| **`AP1b-Q3`** | `AP1` vs. paired `B4v2` on **frozen Phase-1 GSM8K/MATH holdout** | `1,000` | Multi-seed general-reasoning retention within `3.0 pp` ($\Delta \ge -0.03$, no significant forgetting beyond `-3.0 pp`). |

### 4.3 Secondary Sensitivity Family (`AP1b-S1`–`AP1b-S4`, Separate Holm–Bonferroni $\alpha = 0.05$, `AP1-s42-relaxed`)

| Contrast ID | Comparison (`seed = 42` Sensitivity Arm) | Paired $N$ | Diagnostic Role |
|---|---|---:|---|
| **`AP1b-S1`** | `AP1-s42-relaxed greedy(1)` vs. `B4v2-s42 greedy(1)` (All 5 suites) | `1,500` | Tests whether relaxing KL (`0.04 → 0.01`) and doubling updates (`200 → 400`) produces a significant greedy lift over `B4v2`. |
| **`AP1b-S2`** | `AP1-s42-relaxed greedy(1)` vs. `AP1-s42 greedy(1)` (All 5 suites) | `1,500` | Direct marginal effect of KL/budget relaxation on single-pass greedy accuracy. |
| **`AP1b-S3`** | `AP1-s42-relaxed best_of_n(16)` vs. `AP1-s42 best_of_n(16)` (All 5 suites) | `1,500` | Quantifies whether weaker KL deepens stochastic support-diversity loss at $N = 16$. |
| **`AP1b-S4`** | `AP1-s42-relaxed` vs. `B4v2-s42` on frozen Phase-1 GSM8K/MATH holdout | `500` | Quantifies whether weaker KL increases general-reasoning forgetting despite SFT replay (`α_SFT = 0.15`). |

### 4.4 Three-Seed Recipe Aggregation, Unified Pareto Frontier, and §8 Systems Profile
- **Recipe-level 3-seed summary (`{42, 43, 44}`):** Reports `mean ± sd` and per-seed sign consistency (`k / 3`) for `AP1` vs. paired `B4v2` on `greedy(1)`, `constrained_greedy(1)`, `best_of_n(4)`, `best_of_n(16)`, `eval_comp_ood`, and Phase-1 holdout.
- **Unified compute-performance Pareto frontier (`v2-IT Unit 1` + `v2-AP Unit 1 + 1b`):** Evaluates non-dominated operating points and break-even query counts $N^*$ at $N \in \{1\text{k}, 10\text{k}, 50\text{k}, 100\text{k}\}$ across `B4v2` (`3.5 h`), `AP1` (`3`-seed mean training GPU-h), `AP1-s42-relaxed`, and `B6-R` (`15.5 h`) on matched `NVIDIA RTX PRO 6000 Blackwell 96GB` hardware (any hardware shift is disclosed and never pooled silently).
- **Secondary single-GPU systems profile (§8):** Logs per-step wall-clock phase shares (`rollout_generation`, `policy_backward_step`, `ref_adapter_logprob`, `sft_replay_step`, `cpu_verifier_scoring`), throughput, and peak VRAM for all three arms with mandatory tags `"systems_characterization_scope": "secondary_single_gpu_only"` and `"is_clb_distributed_rl": false`.

---

## 5. References

1. G. Sheng et al. "HybridFlow: A Flexible and Efficient RLHF Framework." EuroSys 2025 (arXiv:2409.19256).
2. Q. Yu et al. "DAPO: An Open-Source LLM Reinforcement Learning System at Scale." arXiv:2503.14476, 2025.
3. Z. Liu et al. "Understanding R1-Zero-Like Training: A Critical Perspective." COLM 2025 (arXiv:2503.20783).
4. S. Cao et al. "SkyRL-Agent: Efficient RL Training for Multi-turn LLM Agent." arXiv:2511.16108, 2025.
5. Z. Shao et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." arXiv:2402.03300, 2024.
6. Y. Yue et al. "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?" NeurIPS (arXiv:2504.13837).
