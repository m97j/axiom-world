# Protocol v2-IT (Unit 1) — Pre-Registration: Sequential Monte Carlo over Partial Plans on PlayWorld v1

**Status:** Pre-registered (`2026-12-16`, committed prior to any tuning or evaluation run).
**Track:** `v2-IT` — Inference-Time Computation ([`docs/roadmap.md`](../../roadmap.md) §5, §10, §11).
**Configuration file:** [`configs/protocols/v2_it/unit1_playworld_v1.yaml`](../../../configs/protocols/v2_it/unit1_playworld_v1.yaml).
**Companion formal note:** [`docs/reports/v2/v2-it-feynman-kac-formal-note.md`](../../reports/v2/v2-it-feynman-kac-formal-note.md).
**Implementation package:** `src/axiom_world/inference_time/` (`scripts/v2_it/run_v2_it_eval.py`).

> **Scope and separation from `v2.0-CLB`:** This registration governs **v2-IT Unit 1** on the fully observable PlayWorld v1 environment. It trains zero model weights, touches zero `v2.0-CLB` checkpoints, and uses zero `v2.0-CLB` evaluation suites. Under [`experiment_protocol_v2.0-CLB.md`](experiment_protocol_v2.0-CLB.md) §22, test-time optimization as a substitute for training is excluded from `v2.0-CLB`; records of this study are maintained separately from `v2.0-CLB` and are never reported as `v2.0-CLB` evidence or gate completion.

---

## 1. Scientific question and prior-art framing

With both the **model weights** and the **world dynamics** held strictly fixed, how much task competence does structured computation at decision time buy on a deterministically verifiable planning world, how does that gain depend on the post-training recipe that produced the fixed checkpoint, and how does the incremental decision-time compute compare with the one-time post-training compute?

Inference-time steering of language models via sequential Monte Carlo (SMC), legality-pruned search, and verifier-guided resampling is established in prior literature (Lew et al., 2023; Stroebl et al., 2024; Loula et al., ICLR 2025; Grand et al., COLM 2025; Puri et al., NeurIPS; Yue et al., NeurIPS; Kagitha et al., 2025; Azizi et al., 2026; Golowich et al., 2026; Hwang et al., ICML 2026). **This study is framed explicitly as a controlled replication and extension in an exactly verifiable synthetic planning world; it makes no claim of algorithmic novelty.** Its contribution lies in pairing exact, non-privileged incremental potentials with frozen, SHA-pinned checkpoints spanning distinct post-training recipes from the same base model (`SFT`, two-stage `SFT`, `DPO`, and verifier-rewarded `GRPO`) under joint inference-and-training compute accounting.

---

## 2. Frozen world, evaluation suites, and v1.3 reading

### 2.1 Authoritative environment and verifier
- **World:** PlayWorld v1 (`src/axiom_world/worlds/playworld/spec.py`, `engine.py`), fully observable and open-loop. Every episode prompt supplies the complete `WorldSpec`, `WorldState`, `Goal`, and closed `ACTION_GRAMMAR` (`MOVE`, `COLLECT`, `REST`, `DEPOSIT`, `WAIT`).
- **Terminal verifier:** `default_playworld_verifier()` (`src/axiom_world/verifiers/hybrid.py`: `SchemaVerifier` gate followed by `LegalityVerifier`, `GoalVerifier`, and `StateConsistencyVerifier`, all three required, `pass_threshold = 0.8`). No learned reward model or LLM judge enters any potential or headline metric.

### 2.2 Frozen evaluation suites and v1.3 interpretation
All confirmatory comparisons run once on the frozen PlayWorld v1 suites pinned in [`data/v1/eval_suites/freeze_manifest.json`](../../../data/v1/eval_suites/freeze_manifest.json) (`manifest_fingerprint = sha256:3cdcbc30c99e492c45e126cd22feb903219b264f50cbd004ab01b734bd83b3b0`, `5 suites × 300 episodes = 1,500 episodes`, seed `42`). Every runner verifies this fingerprint fail-closed before scoring.

In accordance with [Technical Report v1.3](../../reports/v1/axiom-world-tech-report-v1.md) and [v1 Amendment A-5](../v1/amendments.md), all five suites are interpreted strictly by their code-audited axes:

| Suite | Episodes | Code-audited axis (v1.3 / Amendment A-5) |
|---|---:|---|
| `eval_id` | 300 | In-distribution multi-step collect-and-deposit (`movement`, `collection`, `deposit`; 3 families) |
| `eval_template_ood` | 300 | Additional in-distribution draws from the same generator, graph size (6), prompt template, and primitives as `eval_id` (distinct RNG seed and family IDs) |
| `eval_comp_ood` | 300 | **Genuine compositional OOD** (`movement`, `collection`, `capacity`, `deposit`; no training family combines `capacity` and `deposit`) |
| `eval_rule_ood` | 300 | Second compositional-OOD draw (`energy_budget` also appears in `train-fam3` and is inert in the generator and engine; active mechanics match `eval_comp_ood`) |
| `eval_adversarial` | 300 | Resource-free `reach_location` point-to-point navigation (`collection` omitted; no hand-written traps or rejection bait) |

---

## 3. Fixed-model strata and serving equivalence gate

Each checkpoint below is evaluated as a separate fixed-model stratum from the shared base revision `Qwen/Qwen3-8B-Base` (`49e3418fbbbca6ecbdf9608b4d22e5a407081db4`, `bfloat16`), alongside the off-the-shelf instruct reference:

| Stratum ID | Recipe / Role | Verified v1 Artifact Lineage | Saved-module contract (v1.3 disclosure) | Recorded v1 greedy pass (`eval_id` / `eval_comp_ood`) |
|---|---|---|---|---:|
| **`B4v2`** | Two-stage SFT champion (Phase-1 general SFT → PlayWorld SFT) | `m97j/aw-runs-b4`, run `c56ed2`, `sha256:d4fcacdd...` | `modules_to_save: [lm_head, embed_tokens]` (506 tensors) | `0.393` / `0.303` |
| **`A2v2`** | Direct-route control (PlayWorld SFT → PlayWorld DPO) | `m97j/aw-runs-a2`, run `ef1e20`, `sha256:cc23345f...` | `modules_to_save: null` (504 LoRA tensors) | `0.187` / `0.143` |
| **`B5`** | Two-stage SFT → PlayWorld DPO | `m97j/aw-runs-b5`, run `4c45da` (verified `B4v2` parent) | `modules_to_save: [lm_head, embed_tokens]` (506 tensors) | `0.380` / `0.293` |
| **`B6-R`** | Two-stage SFT → pass-gated verifier GRPO | `m97j/aw-runs-b6`, run `de963e`, `sha256:a1c4bcad...` (verified available prior to launch) | `modules_to_save: [lm_head, embed_tokens]` (506 tensors) | `0.233` / `0.233` |
| **`C2_instruct`** | Off-the-shelf `Qwen/Qwen3-8B` (3-shot prompt reference) | `Qwen/Qwen3-8B` (rev `b968826d...`) | Base instruct weights | `0.227` / `0.137` |

### 3.1 Mandatory pre-grid serving equivalence gate
Because `B4v2`, `B5`, and `B6-R` carry trained `lm_head` and `embed_tokens` overlays (`506` tensors), any high-throughput serving engine (such as vLLM with merged weights or adapter overlays) must pass a fail-closed equivalence check before executing the Unit-1 grid:
1. Verify exact adapter SHA-256 against the pinned v1 run manifest.
2. Run deterministic greedy decoding on a 300-episode parity check (`eval_id` or fixed training parity subset) under both the authoritative `PEFT/HF BF16` loader and the candidate serving backend.
3. Require `|pass_rate_candidate - pass_rate_reference| <= 0.01` and exact schema-validity parity. If the check fails, the candidate backend is rejected and evaluation falls back to an explicitly verified backend rather than proceeding silently.
4. For `B6-R`, confirm remote repository artifact availability and adapter SHA-256 prior to allocating GPU compute; if the checkpoint is unavailable on remote storage, `B6-R` is logged as `artifact_unavailable` rather than silently omitted or substituted.

---

## 4. Potentials, information-access contract, and methods

### 4.1 Deterministic potentials
Potentials are strictly partitioned by information access (`src/axiom_world/inference_time/potentials.py`):

1. **Syntactic prefix potential** (`privileged = false`): evaluates incremental prefix validity against the PlayWorld JSON plan schema (`{"actions": [...], "final_state": ...}`) and closed `ACTION_GRAMMAR` (`parse_plan_prefix`). Assigns multiplicative weight `1` to valid prefixes and `0` to malformed prefixes, unknown action types, or mismatched action arguments.
2. **Action-legality prefix potential** (`privileged = false`): replays every completed action in the prefix sequentially through `TransitionEngine(scenario.spec)` starting from `scenario.initial_state`, using only the world specification and step limit given verbatim in the prompt. Assigns weight `1` while every step is legal within `step_limit` and `0` immediately upon the first illegal transition or step-limit violation.
3. **Terminal verifier potential** (`privileged = false`): applies `default_playworld_verifier()` to each completed candidate plan, assigning binary weight `1` on `PASSED` and `0` otherwise.
4. **Privileged BFS distance potential** (`privileged = true`, **upper reference only**): invokes the classical BFS shortest-path oracle (`oracle.solve`) from the current state to compute the exact remaining distance $d_t$ to the goal within remaining `step_limit`, applying telescoping incremental weight $\exp(-\beta (d_t - d_{t-1}))$ ($\beta = 0.5$) and weight `0` if the state is unsolvable within the remaining step limit. Per [`docs/roadmap.md`](../../roadmap.md) §11, this control is reported strictly as a labelled **privileged upper reference** and is never presented as a competing non-privileged method.

### 4.2 Matched-compute methods
All five non-privileged methods operate through the identical `ActionProposalBackend` interface (`src/axiom_world/inference_time/methods.py`):

| Method | Budget $N$ | Potentials used | Privileged |
|---|---:|---|:-:|
| `greedy` | `1` | Terminal verifier (scoring only) | No |
| `constrained_greedy` | `1` | Syntactic prefix + prompt-legal action mask at every step | No |
| `best_of_n` | `4, 16` (+ `32, 64` on `B4v2`) | Terminal verifier selection over $N$ independent full rollouts | No |
| `legality_pruned_beam` | `4, 16` (+ `32` on `B4v2`) | Step-synchronous beam pruning illegal action prefixes; terminal verifier selection | No |
| `smc` | `4, 16` (+ `32, 64` on `B4v2`) | Step-synchronous SMC with syntactic + action-legality prefix potentials, Kish ESS monitoring, low-variance systematic resampling when $\text{ESS} < 0.5 N$, terminal verifier selection | No |
| `smc_privileged_bfs` *(upper ref.)* | `4, 16` | `smc` augmented with telescoping privileged BFS distance potential ($\beta = 0.5$) | **Yes** |

---

## 5. Tuning discipline, compute grid, and joint compute ledger

### 5.1 Tuning cap (zero frozen-suite leakage)
- Decoding hyperparameters (`temperature` $\in \{0.6, 0.8, 1.0\}$, fixed `top_p = 0.95`, fixed `ess_threshold = 0.5`) are tuned **strictly on training-family prompts** generated from `train-fam*` specifications outside `eval_family_ids`.
- At most **3 configurations** may be evaluated during tuning.
- Once selected, the single frozen decoding configuration is applied identically across all five frozen evaluation suites (`1,500` episodes per cell) **exactly once**. No post-hoc retuning against frozen evaluation suites is permitted.

### 5.2 Joint inference-and-training compute accounting
Every evaluated episode emits an `EpisodeComputeRecord` (`src/axiom_world/inference_time/ledger.py`) logging:
- `prefill_tokens`, `generated_tokens`, and `total_tokens`;
- `accelerator_seconds` (wall-clock GPU time attributed per episode on the declared hardware);
- `verifier_calls` (authoritative `TransitionEngine` / `HybridVerifier` invocations);
- SMC diagnostics (`final_ess`, `min_ess_fraction`, `resample_count`, `active_particles_final`).

Beside per-query inference cost, the one-time post-training compute of each frozen v1 endpoint (`B4v2`, `A2v2`, `B5`, `B6-R`, `C2_instruct`) is reported as a separate line (`TrainingComputeRecord`). Whenever an inference-time method on a weaker or cheaper-to-train endpoint matches or approaches a stronger endpoint, the ledger reports the exact **break-even query count**:
$$Q_{\text{break-even}} = \frac{\Delta T_{\text{train}} \text{ (GPU-seconds)}}{\Delta t_{\text{infer}} \text{ (added GPU-seconds / query)}}.$$

Runtime execution accepts either single **NVIDIA A100 80GB** or single **NVIDIA RTX PRO 6000 Blackwell** GPUs; exact device identity, serving profile, and driver/library versions are pinned in each run receipt, and accelerator-time comparisons are never pooled across mismatched GPU architectures without explicit per-device disclosure.

---

## 6. Pre-registered research questions, predictions, and statistical tests

### 6.1 Research questions and falsifiable predictions
- **Q1 (SMC vs. Best-of-N at matched compute):** On `B4v2`, does incremental legality-weighted `smc` outperform `best_of_n` at matched per-query token and accelerator budgets ($N \in \{4, 16, 32, 64\}$) on multi-step collect-and-deposit suites (`eval_id`, `eval_comp_ood`, `eval_rule_ood`)?
  - *Prediction:* Incremental legality pruning eliminates dead prefixes early, yielding a positive pass-rate delta for `smc` over `best_of_n` at matched total generated tokens on multi-step planning suites, with smaller or negligible separation on short resource-free `eval_adversarial` navigation.
- **Q2 (SMC vs. legality-pruned beam search):** Does stochastic `smc` with systematic resampling outperform deterministic `legality_pruned_beam` at matched compute ($N \in \{4, 16, 32\}$)?
  - *Prediction:* `smc` preserves trajectory diversity when top-ranked greedy prefixes enter energy or capacity dead ends, outperforming or matching beam search on `eval_comp_ood` and `eval_rule_ood`.
- **Q3 (Latent competence of supervised `B4v2` vs. failed v1 RL):** Does the sampling distribution of `B4v2` already contain passing plans that v1 GRPO (`B6-R`) failed to reinforce?
  - *Prediction:* `B4v2` under `best_of_n` and `smc` at $N = 16$ achieves substantial pass-rate gains over greedy `B4v2` (`0.393` ID / `0.303` comp-OOD), demonstrating substantial latent policy support on tasks where v1 GRPO regressed (`0.233`).
- **Q4 (Entropy collapse and decision-time scaling on `B6-R` vs. `B4v2`):** Does the policy entropy collapse documented for `B6-R` (`0.15 → 0.008` nats/token in [`b6_grpo_closure.md`](../../experiments/v1/b6_grpo_closure.md)) suppress the gain and effective sample size of decision-time computation relative to `B4v2`?
  - *Prediction (derived in the [Feynman–Kac formal note](../../reports/v2/v2-it-feynman-kac-formal-note.md)):* At $N = 16$, the gain $\Delta_{\text{SMC}}(B4v2) = \text{pass}(\text{SMC}_{16}, B4v2) - \text{pass}(\text{greedy}, B4v2)$ strictly exceeds $\Delta_{\text{SMC}}(B6\text{-}R)$, accompanied by lower unique-trajectory diversity on `B6-R`.
- **Q5 (Decision-time compute vs. post-training recipe):** At what per-query budget and break-even query count does inference-time search on `A2v2` or `C2_instruct` match greedy `B4v2`, and how much does `constrained_greedy` alone recover `A2v2`'s format/legality gap given Track A's disclosed `modules_to_save: null` contract?
  - *Prediction:* `constrained_greedy` substantially improves `A2v2` by suppressing malformed/truncated continuations, while `B4v2` retains an advantage at matched inference budgets across compositional OOD suites; exact break-even query counts are reported without extrapolating beyond PlayWorld v1.

### 6.2 Statistical analysis plan
- **Paired episode-level inference:** Every method pair compared on the same frozen suite shares the exact 300 episodes. Point estimates are paired pass-rate differences $\Delta = \text{pass}(A) - \text{pass}(B)$.
- **Confidence intervals and p-values:** Two-sided `95%` confidence intervals via `10,000`-resample paired bootstrap (`seed = 42`); exact two-sided p-values via `10,000`-iteration paired sign-flip permutation test.
- **Multiplicity control:** Primary confirmatory contrasts across the five pre-registered contrast families (`configs/protocols/v2_it/unit1_playworld_v1.yaml`) are Holm–Bonferroni adjusted at family-wise $\alpha = 0.05$. Secondary strata, extended budgets (`N = 32, 64`), and `smc_privileged_bfs` upper references are reported with unadjusted paired CIs and labelled as secondary or upper-reference analyses.

---

## 7. References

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
