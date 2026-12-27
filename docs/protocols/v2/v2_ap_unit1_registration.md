# Protocol v2-AP (Unit 1) — Pre-Registration: Regularized Verifier-Grounded Online RL on PlayWorld v1

**Status:** Pre-registered (`2026-12-28`, committed prior to any calibration, pilot, or training run).
**Track:** `v2-AP` — Agent Capability Scaling ([`docs/roadmap.md`](../../roadmap.md) §4, §7, §8, §10, §11).
**Configuration file:** [`configs/protocols/v2_ap/unit1_playworld_v1.yaml`](../../../configs/protocols/v2_ap/unit1_playworld_v1.yaml).
**Implementation package:** `src/axiom_world/v2_ap/` (`scripts/v2_ap/build_v2_ap_prompt_pool.py`, `scripts/v2_ap/run_v2_ap_unit1_train.py`, `scripts/v2_ap/run_v2_ap_unit1_eval_and_pareto.py`).

> **Scope, novelty framing, and separation from `v2.0-CLB`:** This study governs **v2-AP Unit 1** on the fully observable `PlayWorld v1` environment. It holds **Phase 1 unchanged** (frozen v1 `B1v2 / P1` upstream lineage via the frozen `B4v2` endpoint) and modifies **only Phase-2 task online RL**, placing it strictly on the *"unchanged Phase-1 → better Phase-2 training"* side of [`docs/roadmap.md`](../../roadmap.md) §4. It touches zero `v2.0-CLB` checkpoints, uses zero `v2.0-CLB` evaluation suites, and is **never** reported as `v2.0-CLB` evidence (including `RQ-D` or `RQ-E`), completion of `v2.0-CLB` Gates `G6`/`G7`, or canonical distributed multi-GPU RL. All single-GPU throughput, memory, and verifier-latency measurements are explicitly labelled as **secondary systems characterization** under [`docs/roadmap.md`](../../roadmap.md) §8. Verifier-rewarded online RL mitigations (difficulty curriculum, dynamic zero-variance group filtering, unbiased advantage normalization, KL anchoring, entropy control, and supervised replay) are established in prior work; this study is framed explicitly as a controlled replication and extension in an exactly verifiable world and makes **no claim of algorithmic novelty**.

---

## 1. Scientific Motivation and Prior-Art Positioning

Protocol v1 ([Technical Report v1.3](../../reports/v1/axiom-world-tech-report-v1.md) §6; [`b6_grpo_closure.md`](../../experiments/v1/b6_grpo_closure.md)) documented that unregularized verifier-rewarded online GRPO (`B6` aggregate and `B6-R` pass-gated) regressed the two-stage SFT champion `B4v2` across frozen PlayWorld v1 suites (`eval_id`: `0.393 → 0.233`, `-16.0 pp`; pooled greedy: `43.9% → 35.1%`). Episode-level flip analysis (`x19`) and training telemetry isolated two coupled failure mechanisms:
1. **Advantage starvation:** `50–70%` of prompt groups exhibited zero reward variance (`frac_reward_zero_std`), leaving late policy updates driven by a shrinking minority of prompts.
2. **Policy entropy collapse:** token entropy fell nearly `20×` (`0.15 → 0.008` nats/token), driving required-component over-specialization on a narrow training pool.

Subsequently, Protocol `v2-IT Unit 1` ([`v2-it-unit1-smc-report.md`](../../reports/v2/v2-it-unit1-smc-report.md); [companion Feynman–Kac formal note](../../reports/v2/v2-it-feynman-kac-formal-note.md)) established two critical empirical boundaries on the identical frozen `PlayWorld v1` suites:
- **Latent policy support exists in `B4v2`:** Fixed `B4v2` already reaches `79.9%` under `best_of_n(16)`, `81.9%` under `legality_pruned_beam(16)`, and `89.9%` under `best_of_n(64)` (`85.0%` on genuine compositional OOD `eval_comp_ood`). Thus v1 GRPO did not fail because `B4v2` lacked passing trajectories.
- **Double dissociation of `B6-R` entropy collapse:** `B6-R` trailed `B4v2` by `-21.3 pp` under stochastic `best_of_n(16)` (`58.6%` vs. `79.9%`) and `-20.4 pp` under `smc(16)` (`51.6%` vs. `72.0%`), yet recovered to exact `81.9%` parity under deterministic `legality_pruned_beam(16)`. Unregularized GRPO selectively collapsed stochastic sampling support rather than erasing legal-action ranking.

**Central question of `v2-AP Unit 1`:** Once all four prerequisites named by the v1 post-mortem are engineered and pre-registered together — (i) a diversified, leakage-checked prompt pool ordered by parent pass-rate curriculum, (ii) parent-anchored KL regularization, (iii) explicit entropy control with pre-registered stop/abort rules, and (iv) supervised SFT replay paired with zero-variance group filtering and unbiased advantage scaling — can single-GPU verifier-grounded online RL improve `B4v2` on PlayWorld v1 **without** unacceptable degradation on compositional OOD (`eval_comp_ood`), frozen general-reasoning retention (`GSM8K/MATH`), or stochastic decision-time scaling? And where does the resulting online-RL endpoint sit on a **unified compute-performance Pareto frontier** alongside `v2-IT Unit 1`?

This design builds directly on established verifier-RL frameworks and analyses: HybridFlow / verl (Sheng et al., EuroSys 2025), DAPO dynamic sampling and asymmetric clip-higher ratios (Yu et al., 2025), Dr.GRPO unbiased advantage and token-level normalization (Liu et al., COLM 2025), and SkyRL-Agent rollout diagnostics (Cao et al., 2025).

---

## 2. Frozen Initialization, Adapter Contract, and Hardware Scope

### 2.1 Pinned Parent and Unmerged Dual-Adapter Execution
- **Base model:** `Qwen/Qwen3-8B-Base`, revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`, `bfloat16`, `sdpa`.
- **Frozen parent endpoint (`B4v2`):** `m97j/aw-runs-b4`, revision `ef9a32095d5c4ed10fe4ab9b5914b320a89dd024`, run `20260814-023603-b4v2-playworld-sft-from-p1-s42-c56ed2`, `adapter/final_adapter` weights SHA-256 `5ba729c8dedb25ea4b440ca6e85b49a08c3c62bd973a5223fb319974a59e4f4a` (`modules_to_save: [lm_head, embed_tokens]`, `506` tensors). Every run verifies the parent SHA-256 fail-closed before initialization.
- **Unmerged PEFT BF16 invariant:** Following the `v2-IT Unit 1` pre-grid parity finding (`merge_and_unload()` degraded `B4v2` by `-9.7 pp` on `modules_to_save` checkpoints), **neither training nor evaluation uses `merge_and_unload()`**. On a single `80–96 GB` GPU, the base model is loaded once in `bfloat16` and `B4v2` is attached as two named PEFT adapters: `"policy"` (trainable, retaining `modules_to_save: [lm_head, embed_tokens]`) and `"ref"` (frozen `requires_grad = False`), enabling exact parent reference log-probabilities for KL regularization without duplicating the 8B base weights or introducing merge drift.

### 2.2 Single-GPU Workload Justification (`docs/roadmap.md` §8)
Per [`docs/roadmap.md`](../../roadmap.md) §8, workload scale rather than model size determines GPU count. Because PlayWorld v1 episodes are open-loop single-turn JSON plans (mean completion `~90–140` tokens, deterministic CPU verifier `< 1 ms`/plan), the registered workload (`G = 8` rollouts/prompt, `4` active prompts per optimizer step, `200` optimizer updates = `6,400` effective rollouts plus up to `20%` filtered resamples) fits cleanly on a single `NVIDIA A100 80GB` or `NVIDIA RTX PRO 6000 Blackwell 96GB` GPU. Device architecture, driver, and PyTorch/Transformers/PEFT versions are pinned in every run receipt; per-device latency measurements are never pooled across mismatched architectures without disclosure.

---

## 3. Leakage-Gated Prompt Pool, Compositional-OOD Invariant, and Curriculum

### 3.1 Diversified Training Prompt Pool (`train-ap-*`)
To remediate v1 GRPO's narrow `500`-prompt pool without contaminating any held-out evaluation axis, `scripts/v2_ap/build_v2_ap_prompt_pool.py` generates a deterministic, BFS-verified training pool (`2,400` training prompts + `300` disjoint validation prompts `train-ap-val-*`) with **two fail-closed leakage gates**:
1. **Family-ID exclusion gate:** Every `train-ap-*` family ID is verified strictly disjoint from all `10` frozen `eval_family_ids` in `data/v1/eval_suites/freeze_manifest.json` (`sha256:3cdcbc30c99e492c45e126cd22feb903219b264f50cbd004ab01b734bd83b3b0`).
2. **Compositional-OOD primitive invariant (`assert_no_comp_ood_leakage`):** Under [Technical Report v1.3](../../reports/v1/axiom-world-tech-report-v1.md) and [Amendment A-5](../v1/amendments.md), `eval_comp_ood` tests genuine compositional OOD specifically because no training family combines `capacity` and `deposit`. **Zero `v2-AP Unit 1` training or validation families may include both `capacity` and `deposit`.** Diversification is achieved strictly within valid training primitive sets (`movement+collection+deposit`, `movement+collection+capacity`, `movement+energy_budget+collection+deposit`, `movement+collection`, and `movement+capacity`) across varied grid sizes (`size in {5, 6, 7}`), starting energies, and deterministic seeds (`seed = 20261228`).

### 3.2 Parent Pass-Rate Calibration and 3-Stage Difficulty Curriculum
Before the first RL optimizer step, frozen `B4v2` generates $K = 8$ stochastic rollouts (`temperature = 1.0`, `top_p = 0.95`, `max_new_tokens = 768`) on each training prompt $x_i$ (zero access to frozen eval suites). Each prompt receives an empirical parent pass rate $\hat{p}_i = k_i / 8 \in \{0, 1/8, \dots, 1\}$ and is assigned to one of four pre-registered difficulty bands (`src/axiom_world/v2_ap/curriculum.py`):

| Band | Empirical Parent Pass Rate $\hat{p}_i$ | Theoretical Binary Zero-Var Prob. $\hat{p}^8 + (1-\hat{p})^8$ | Role in Curriculum |
|---|---:|---:|---|
| `trivial` | $\hat{p}_i = 1.0$ | `1.000` | Excluded in Stages 1–2; `5%` light anchor in Stage 3 |
| `easy_frontier` | $0.625 \le \hat{p}_i \le 0.875$ | `0.024–0.344` | Stabilizes early positive reinforcement |
| `core_frontier` | $0.125 \le \hat{p}_i \le 0.500$ | `0.008–0.344` | Primary high-variance learning signal |
| `hard_zero` | $\hat{p}_i = 0.0$ | `1.000` | Introduced gradually as policy competence rises |

The pre-registered 3-stage sampling mixture over `total_updates = 200` is:
- **Stage 1 (`updates 1–70`, `0–35%`):** `easy_frontier 40%` / `core_frontier 55%` / `hard_zero 5%` / `trivial 0%`.
- **Stage 2 (`updates 71–150`, `35–75%`):** `easy_frontier 15%` / `core_frontier 65%` / `hard_zero 20%` / `trivial 0%`.
- **Stage 3 (`updates 151–200`, `75–100%`):** `easy_frontier 10%` / `core_frontier 55%` / `hard_zero 30%` / `trivial 5%`.

If any band has zero calibrated prompts (e.g., an edge case on a tiny mock pool), sampling weight redistributes deterministically across remaining non-empty bands with explicit logging.

---

## 4. Regularized Online RL Objective, Zero-Variance Handling, and SFT Replay

All reward, advantage, loss, and replay computations are implemented in `src/axiom_world/v2_ap/objective.py` and tested on CPU prior to GPU execution.

### 4.1 Verifier Reward and Dynamic Zero-Variance Group Filtering
- **Reward function:** Authoritative `default_playworld_verifier()` under the v1-validated `pass_gated` mapping (`PASSED -> 0.5 + 0.5 * score`, `FAILED -> 0.1 * score`; `SKIPPED / INDETERMINATE / TIMEOUT / INFRA_ERROR -> None`, fail-fast `RewardHealthError` if excluded rate `> 50%` after `256` calls).
- **Dynamic group filtering (DAPO-inspired):** For each prompt group of $G = 8$ completions, define `binary_zero_var = (all passed or all failed)` and `reward_std = std(r)`. Under `pass_gated`, an all-fail group carries tiny residual partial-credit spread (`0.1 * score`) that carries no pass/fail contrast. Groups with `binary_zero_var == True` (all pass or all fail) or `reward_std < 1e-6` are filtered out of the policy-gradient batch and resampled from the active curriculum stage (up to `max_resample_attempts = 3` per prompt slot). Both `raw_zero_var_frac` (before filtering) and `effective_zero_var_frac` (fraction of slots still zero-variance after resampling) are logged every step.

### 4.2 Unbiased Group-Centered Advantages and Asymmetric Clipping
- **Advantage estimator (`centered_unbiased`, Dr.GRPO-style):** For each valid non-degenerate group $i$,
  $$A_{i,g} = r_{i,g} - \frac{1}{G}\sum_{k=1}^{G} r_{i,k},$$
  without dividing by per-group standard deviation $\sigma_i$. This prevents small within-group score noise from amplifying gradient magnitude and eliminates difficulty-dependent step-size distortion.
- **Token-normalized asymmetric clipped surrogate (DAPO clip-higher):** With importance ratio $\rho_{i,g,t} = \exp(\log \pi_\theta(y_{i,g,t}) - \log \pi_{\text{old}}(y_{i,g,t}))$, clip lower bound $\epsilon_{\text{low}} = 0.20$ and clip upper bound $\epsilon_{\text{high}} = 0.28$, averaged over valid completion tokens rather than per-sequence length so longer valid plans are not down-weighted.

### 4.3 Parent-Anchored KL Penalty, Adaptive Entropy Floor, and Supervised SFT Replay
The total per-update objective is:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{RL}} + \beta_{\text{KL}}\,\widehat{\mathrm{KL}}_{\text{k3}}(\pi_\theta \| \pi_{\text{ref}}) - \lambda_H(\bar{H})\,H(\pi_\theta) + \alpha_{\text{SFT}}\,\mathcal{L}_{\text{SFT-replay}},$$
where:
1. **Parent KL regularization ($\beta_{\text{KL}} = 0.04$):** Non-negative token-level Schulman k3 estimator against frozen `"ref"` (`B4v2`):
   $$\widehat{\mathrm{KL}}_{\text{k3}} = \exp(\log \pi_{\text{ref}} - \log \pi_\theta) - (\log \pi_{\text{ref}} - \log \pi_\theta) - 1 \ge 0.$$
2. **Explicit entropy control ($\lambda_{H,\text{base}} = 0.01$, floor $H_{\text{target}} = 0.06$ nats/token):** When rolling policy entropy $\bar{H}$ drops below $H_{\text{target}}$, $\lambda_H$ scales linearly up to $\lambda_{H,\max} = 0.04$ (and drops to $0.0$ if $\bar{H} > 0.25$ nats/token to prevent entropy blow-up).
3. **Supervised SFT replay ($\alpha_{\text{SFT}} = 0.15$, applied every `2` optimizer updates):** Mini-batch cross-entropy on assistant tokens drawn `70%` from oracle-verified `train-ap-*` PlayWorld plans (preserving exact JSON syntax and `<|im_end|>` termination) and `30%` from Phase-1 training records (`p1_general_sft.jsonl`, strictly disjoint from the `500`-record frozen `p1_general_holdout.jsonl`, anchoring general math reasoning).

---

## 5. Pre-Registered Pilot Gate, Stop/Abort Rules, and Checkpoint Selection

All guardrails are enforced programmatically in `src/axiom_world/v2_ap/guards.py` and fixed prior to execution.

### 5.1 Hard Divergence and Collapse Abort Rules
Evaluated on a rolling window ($W = 20$ updates, active after `10`-update warmup except non-finite checks):

| Guardrail ID | Condition | Action |
|---|---|---|
| `NON_FINITE_ABORT` | `3` consecutive steps with NaN/Inf loss or gradient norm | Immediate hard abort + receipt |
| `ENTROPY_COLLAPSE_ABORT` | Rolling mean token entropy `< 0.025` nats/token for `20` consecutive updates | Immediate hard abort + receipt |
| `KL_DIVERGENCE_ABORT` | Rolling mean $\widehat{\mathrm{KL}}_{\text{k3}} > 0.35$ nats/token for `15` consecutive updates | Immediate hard abort + receipt |
| `STARVATION_ABORT` | Rolling `effective_zero_var_frac > 0.65` for `30` consecutive updates | Immediate hard abort + receipt |
| `FORMAT_COLLAPSE_ABORT` | Rolling `format_valid_rate < 0.85` OR `truncation_rate > 0.10` for `15` consecutive updates | Immediate hard abort + receipt |

### 5.2 Two-Phase Execution Within One Approved Campaign: Pilot Gate (`40` Updates) → Main Run (`200` Updates)
- **Pilot phase (`updates 1–40`, `~2–3 GPU-h`):** Runs the exact pre-registered objective and logs full telemetry plus a validation probe on `train-ap-val` (`300` disjoint prompts) and `p1_val_probe` (`100` Phase-1 train-split validation items, disjoint from the frozen `500`-record holdout).
- **Pre-registered Pilot Gate criteria (all must pass to continue to updates `41–200`):**
  1. Zero hard divergence/collapse aborts triggered;
  2. `train-ap-val` greedy pass rate $\ge \text{parent\_val\_pass} - 0.02$;
  3. Rolling policy entropy $\ge 0.04$ nats/token and $\le 0.40$ nats/token;
  4. Rolling $\widehat{\mathrm{KL}}_{\text{k3}} \le 0.20$ nats/token;
  5. `format_valid_rate >= 0.95` and `truncation_rate <= 0.02`;
  6. `p1_val_probe` accuracy $\ge \text{parent\_p1\_probe} - 0.04$.
- If the Pilot Gate fails, training stops cleanly at update `40` and records a diagnosed negative/aborted pilot rather than burning the main compute budget.
- **Checkpoint selection (zero frozen-suite leakage):** Checkpoints are saved at updates `{40, 80, 120, 160, 200}` and persisted atomically to private HF storage (`m97j/aw-v2-ap-runs`). The single confirmatory endpoint **`AP1`** is selected strictly as the highest `train-ap-val` greedy pass-rate checkpoint that satisfies `p1_val_probe >= parent_p1_probe - 0.03` and `truncation_rate <= 0.02`. Frozen evaluation suites are accessed **exactly once**, after `AP1` selection is sealed.

---

## 6. Evaluation Matrix, Confirmatory Hypotheses (`AP-Q1`–`AP-Q5`), and Unified `v2-IT` Pareto Frontier

### 6.1 Confirmatory Evaluation Contract
The single sealed checkpoint `AP1` is evaluated once under exact unmerged `PEFT BF16` with `100%` independent CPU replay verification:
1. **Frozen PlayWorld v1 suites (`5 × 300 = 1,500` episodes, `freeze_manifest.json` `sha256:3cdcbc30...`, read strictly under v1.3 Amendment A-5 axes):**
   - `AP1` `greedy(1)` (primary direct RL endpoint)
   - `AP1` `constrained_greedy(1)`
   - `AP1` `best_of_n(4)` and `best_of_n(16)` (`temperature = 1.0`, `top_p = 0.95`, identical to `v2-IT Unit 1`)
   - `AP1` `legality_pruned_beam(4)` and `legality_pruned_beam(16)` (identical to `v2-IT Unit 1`)
2. **Frozen Phase-1 general-reasoning retention holdout (`500` records from `m97j/axiom-general-posttrain` `p1_general_holdout.jsonl`, scored deterministically via `ExactAnswerVerifier`):**
   - Evaluated on BOTH frozen `B4v2` and `AP1` under identical greedy decoding in the same runtime so paired comparison is exact.

### 6.2 Pre-Registered Confirmatory Family (Holm–Bonferroni $\alpha = 0.05$)
Every contrast uses `10,000`-resample paired bootstrap `95%` CIs and `10,000`-iteration two-sided paired sign-flip permutation tests (`seed = 42`), using `src/axiom_world/inference_time/stats.py`:

| Contrast ID | Comparison | Paired Sample | Pre-Registered Prediction & Falsification Boundary |
|---|---|---:|---|
| **`AP-Q1`** | `AP1 greedy(1)` vs. `B6-R greedy(1)` (v1 GRPO recovery) | `N = 1,500` (all 5 suites) | Regularized online RL beats unregularized v1 `B6-R` (`35.1%`) with positive $\Delta$ and $p_{\text{Holm}} < 0.05$. Falsified if $\Delta \le 0$ or n.s. |
| **`AP-Q2`** | `AP1 greedy(1)` vs. `B4v2 greedy(1)` (online RL gain over SFT parent) | `N = 1,500` (all 5 suites) | `AP1` improves over supervised parent `B4v2` (`43.9%`) under greedy decoding without format/termination regression. Null or negative $\Delta$ is reported honestly as a falsification. |
| **`AP-Q3`** | `AP1 greedy(1)` vs. `B4v2 greedy(1)` on **genuine compositional OOD (`eval_comp_ood`)** | `N = 300` | `AP1` improves or preserves `eval_comp_ood` (`B4v2` `29.0%`) without overfitting to training primitive mixtures (falsified if significant regression $\Delta < 0$, $p_{\text{Holm}} < 0.05$). |
| **`AP-Q4`** | `AP1 best_of_n(16)` vs. `B6-R best_of_n(16)` (stochastic search recovery) | `N = 1,500` (all 5 suites) | Entropy-controlled `AP1` restores stochastic decision-time scaling lost by `B6-R` (`58.6%` vs. `B4v2` `79.9%`), yielding significant positive $\Delta$ ($p_{\text{Holm}} < 0.05$). |
| **`AP-Q5`** | `AP1` vs. `B4v2` on **frozen Phase-1 GSM8K/MATH holdout** (general retention) | `N = 500` | Supervised replay + parent KL holds general-reasoning retention within `3.0 pp` of `B4v2` (`delta >= -0.03`, `ExactAnswerVerifier`); significant drop beyond `-0.03` flags unacceptable forgetting. |

### 6.3 Unified Compute-Performance Pareto Frontier (`v2-AP` vs. `v2-IT Unit 1`) and Break-Even $N^*$
Using `src/axiom_world/v2_ap/pareto.py` and `InferenceComputeLedger`, `AP1` (`greedy(1)`, `constrained_greedy(1)`, `best_of_n(4/16)`, `legality_pruned_beam(4/16)`) is placed on the exact same axes as the completed `v2-IT Unit 1` anchors (`B4v2` `3.5` training GPU-h: `greedy(1)` `43.9%` at `0.28 s/q`, `constrained_greedy(1)` `76.0%` at `0.21 s/q`, `BoN16` `79.9%` at `1.59 s/q`, `Beam16` `81.9%` at `3.97 s/q`, `BoN64` `89.9%` at `6.01 s/q`; `B6-R` `15.5` training GPU-h: `greedy(1)` `35.1%` at `0.32 s/q`, `Beam16` `81.9%` at `3.97 s/q`):
- **One-time training compute** $T_{\text{train}}(\text{AP1}) = T_{\text{train}}(\text{B4v2}) + T_{\text{calib}} + T_{\text{RL-train}}$ (GPU-hours, reported separately from inference compute and tagged by exact GPU device).
- **Per-query inference compute** $t_{\text{inf}}(m)$ (GPU-seconds/query, total tokens/query, deterministic verifier calls/query).
- **Total deployment compute at $N$ queries:** $C(m, N) = 3600 \cdot T_{\text{train}}(m) + N \cdot t_{\text{inf}}(m)$.
- **Break-even query count $N^*$** comparing any higher-training-cost / lower-inference-cost strategy $A$ (e.g., `AP1` + `greedy(1)` or `AP1` + `BoN(4)`) against a lower-training-cost / higher-inference-cost `v2-IT` strategy $B$ (e.g., `B4v2` + `BoN(16)` or `B4v2` + `Beam(16)`):
  $$N^*(A, B) = \frac{3600 \cdot \bigl(T_{\text{train}}(A) - T_{\text{train}}(B)\bigr)}{t_{\text{inf}}(B) - t_{\text{inf}}(A)} \qquad \text{(when } T_{\text{train}}(A) > T_{\text{train}}(B) \text{ and } t_{\text{inf}}(B) > t_{\text{inf}}(A)\text{)}.$$
  When a strategy has both lower training compute and lower inference latency at equal or higher accuracy, it is recorded as **strictly dominant** ($N^* = \infty$ or $0$ depending on comparison direction).

---

## 7. Secondary Systems Characterization (`docs/roadmap.md` §8)

Every training update and evaluation cell records step-level systems telemetry (`src/axiom_world/v2_ap/profiler.py`):
- **Rollout & training throughput:** `rollout_tokens_per_s`, `episodes_per_s`, `effective_train_tokens_per_s`.
- **Wall-clock decomposition:** fraction of each step spent in `rollout_generation`, `cpu_verifier_scoring`, `ref_adapter_logprob`, `policy_backward_step`, and `sft_replay_step`.
- **Memory footprint:** `peak_vram_gb`, `reserved_vram_gb`, `allocated_vram_gb` under dual-adapter unmerged `PEFT BF16` with gradient checkpointing.
- **Strict scope label:** Every exported summary carries `"systems_characterization_scope": "secondary_single_gpu_only"` and `"is_clb_distributed_rl": false`. These metrics characterize single-GPU RL bottlenecks for future scaling; they are never presented as efficacy claims or distributed multi-GPU RL evidence.

---

## 8. References

1. G. Sheng et al. "HybridFlow: A Flexible and Efficient RLHF Framework." EuroSys 2025 (arXiv:2409.19256).
2. Q. Yu et al. "DAPO: An Open-Source LLM Reinforcement Learning System at Scale." arXiv:2503.14476, 2025.
3. Z. Liu et al. "Understanding R1-Zero-Like Training: A Critical Perspective." COLM 2025 (arXiv:2503.20783).
4. S. Cao et al. "SkyRL-Agent: Efficient RL Training for Multi-turn LLM Agent." arXiv:2511.16108, 2025.
5. Z. Shao et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." arXiv:2402.03300, 2024.
6. Y. Yue et al. "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?" NeurIPS (arXiv:2504.13837).
