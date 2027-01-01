# Protocol V3-R (Unit 1) — Design Note and Prior-Art Positioning: Post-Training for Unseen-Family Executable Hypothesis Synthesis and Falsification-Driven Revision

**Date:** `2027-01-01`
**Status:** Design note (`docs/roadmap.md` §9 `V3-R` first post-training unit; strictly bounded and not a claim of full Protocol v3 completion)
**Track & Isolation Tags:** `outside_v2_clb_scope = true` · `modifies_playworld_v1 = false` · `modifies_v2_clb = false` · `modifies_v3_feasibility_frozen_suites = false` · `is_clb_distributed_rl = false` · `is_v3_completion_claim = false`

---

## 1. Empirical Motivation from `v3-feasibility-unit1`

The completed §13 feasibility diagnostic ([`v3-feasibility-unit1` Report](../../reports/v3/v3-feasibility-unit1-report.md), frozen at commit `9003070`, `1,920 / 1,920` CPU replay verified) established three quantitative baselines on fixed `Qwen/Qwen3-8B` (`enable_thinking=False`):

1. **Executable code scaffolding works (`V3D-Q1`, $p_{\text{Holm}} = 0.0004$):** AST-sandboxed executable Python hypotheses (`llm_exec_hyp`) beat matched no-code reasoning (`llm_direct_no_exec_hyp`) by **`+14.63 pp`** (`49.07%` vs. `34.44%`), achieved **`100.0%` Python syntax validity** (`0` sandbox violations), cut Brier error **`4.9×`** (`0.5328 → 0.1087`), and eliminated overconfident mechanism-shift errors (`0.0%` vs. `74.7%`, `V3D-Q4` $p_{\text{Holm}} = 0.0004$).
2. **Semantic hypothesis-family coverage — not syntax — is the dominant bottleneck (`V3D-Q2`, `V3D-Q3`):** A **`50.93 pp`** gap remained to non-privileged exact Bayesian `active_sysid_eig` (`100.0%`), and cost-normalized EIG regret against `random_experiment` failed significance overall (`0.2716` vs. `0.3218`, $p_{\text{Holm}} = 0.0639$). Disaggregated diagnostics showed `Qwen/Qwen3-8B` reliably expressed simpler rules yet collapsed to `0` surviving consistent programs on `54.2%` of in-family episodes (`surv_ge1 = 45.8%`) whenever harder compositional rules were required.
3. **Action-planning RL does not transfer zero-shot to hypothesis synthesis:** The PlayWorld v1 online-RL checkpoint `AP1-s42-relaxed` dropped to `29.72%` accuracy (`38.8%` syntax validity) on `diag_in_family`, confirming that world-model hypothesis synthesis and falsification-driven revision require dedicated post-training.

> **Central research question of `V3-R Unit 1`:** When post-training (`SFT` alone vs. `SFT` followed by exact-verifier + cost-EIG online RL) is conducted **exclusively on six newly constructed training-only transition families $\mathcal{H}_{\text{train}}$**, does the resulting executable-hypothesis synthesis and falsification-revision skill transfer **zero-shot to four completely unseen frozen mechanism families ($\mathcal{H}_{\text{unseen}}$ = `v3-feasibility-unit1`)**, closing the `50.93 pp` Bayesian gap and reversing the `V3D-Q2` EIG-regret null while preserving mechanism-shift calibration (`0%` overconfident wrong) and Phase-1 mathematical reasoning?

---

## 2. Prior-Art Positioning and Explicit Non-Claims

`V3-R Unit 1` builds directly on prior work in programmatic world modeling, Bayesian active experimental design, and verifier-grounded RL — and makes **no claim of inventing a new discovery algorithm or a new RL objective**:

| Prior Literature | Primary Source | Shared Mechanism | Specific Empirical Question Isolated by `V3-R Unit 1` |
| :--- | :--- | :--- | :--- |
| **WorldCoder** (Tang et al., 2024) | `arXiv:2402.12275` | Synthesizes executable Python transition functions revised from simulator discrepancies | Separates inference-time code prompting (`V3R-Base`) from SFT (`V3R-SFT`) and online RL (`V3R-RL`) on unseen mechanism families |
| **Piriyakulkij et al. (2024)** / **PoE-World** (2025) | `arXiv:2402.06025`, `arXiv:2505.10819` | Programmatic multi-hypothesis representation & consistency-weighted updates | Trains multi-hypothesis synthesis & counterexample revision directly under exact AST sandbox consistency |
| **BoxingGym** (Gandhi et al., 2025) | `arXiv:2501.01540` | EIG-scored active experimental design | Uses exact zero-approximation cost-normalized EIG rewards inside finite training families $\mathcal{H}_{\text{train}}$ and tests zero-shot EIG-regret transfer to unseen families $\mathcal{H}_{\text{unseen}}$ |
| **SciGym** (Duan et al., 2025) / **AutumnBench** (Warrier et al., 2025) | `arXiv:2507.02083`, `arXiv:2510.19788` | Iterative causal experimentation & mechanism-change probes | Explicitly guards against RL-induced overconfidence on unseen out-of-family mechanism shift (`diag_mechanism_shift`) |
| **Wahl et al. (2026)** / **Model Discovery Agent** (Murphy, 2026) / **Yuh et al. (2026)** / **Beyond Accuracy** (Kuroki et al., 2026) | `arXiv:2602.18266`, `2608.09696`, `2610.25747`, `2611.29467` | Bayesian model discovery & multi-axis evaluation (accuracy, EIG regret, calibration, falsification) | Anchors causal 3-arm SFT-vs-RL attribution on cryptographically disjoint unseen families with 100% independent CPU sandbox replay |
| **DAPO** (Yu et al., 2025) / **Dr.GRPO** (Liu et al., 2025) / **HybridFlow** (Sheng et al., 2025) | `arXiv:2503.14476`, `2503.20783`, `2409.19256` | Dynamic zero-variance filtering, unbiased group-centered advantages, asymmetric clipping, k3 KL | Replicates Axiom-World `v2-AP Unit 1b`'s relaxed-KL regularized RL recipe (`β_KL = 0.015`, SFT+P1 replay) on non-learned sandbox+EIG rewards |

**Explicit non-claims:**
- Passing or failing `V3-R Unit 1` evaluates finite discrete transition-mechanism generalization under strict AST sandbox execution; it is **not** a claim of general scientific discovery, natural-law induction, or completion of Protocol `v3` (`V3-F`, `V3-C`).
- Positive, partial (e.g., ID gain without unseen-family OOD transfer), or null outcomes will be reported in full.

---

## 3. Zero-Leakage Unseen-Family Architecture ($\mathcal{H}_{\text{train}} \cap \mathcal{H}_{\text{unseen}} = \varnothing$)

To prevent template memorization from confounding genuine hypothesis-synthesis transfer, `V3-R Unit 1` enforces a **hard cryptographic and structural family partition**:

### 3.1 Held-out unseen evaluation families ($\mathcal{H}_{\text{unseen}}$ — strictly untouched!)
The four families frozen in `v3-feasibility-unit1` (`data/v3/feasibility_unit1/freeze_manifest.json`, `sha256:bbf3bbca7442174661c7cfe8c2b7c9aca417ea1d0fc9c57ca5096d2976273a1d`) are **never** instantiated in any training generator, SFT corpus, RL rollout pool, or validation slice:
- `threshold_vs_linear_gate`
- `causal_switch_circuit`
- `conservation_vs_decay_flow`
- `order_sensitive_automaton`

### 3.2 Six disjoint training-only mechanism families ($\mathcal{H}_{\text{train}}$ in `src/axiom_world/v3_r/train_families.py`)
All six training families share the exact same `SafeHypothesisSandbox`, `ActorObservationView`, `LeakageGuard`, and exact Bayesian EIG interface, while introducing **completely distinct mathematical structures, input schemas, and rule families**:

1. **`modular_clock_router`** *(Cyclic / boundary-reflection arithmetic)*: `state = {'base', 'modulus'}`, `intervention = {'step', 'shift'}`. Passive prefix `D_0` stays below wrap (`base + step + shift < modulus`). Four nominal laws: `unbounded_linear`, `cyclic_modulo`, `boundary_reflect`, `overflow_penalty`; shifted out-of-family law: `shifted_wrap_double`.
2. **`piecewise_tax_bracket`** *(Conditional piecewise thresholds & deductions)*: `state = {'rate1', 'cutoff', 'flat'}`, `intervention = {'income', 'deduct'}`. Passive prefix `D_0` keeps net `max(0, income - deduct) <= cutoff`. Four nominal laws: `flat_marginal`, `progressive_surtax`, `cliff_surcharge`, `capped_deduction_relief`; shifted law: `shifted_bracket_invert`.
3. **`signed_signal_mixer`** *(Signed channels, absolute value, rectification, dominance)*: `state = {'gain', 'bias'}`, `intervention = {'p', 'q'}` (signed integers). Passive prefix `D_0` uses nonnegative equal-channel inputs (`p == q >= 0`). Four nominal laws: `signed_sum`, `abs_magnitude`, `rectified_pos`, `dominant_channel`; shifted law: `shifted_diff_square`.
4. **`windowed_hysteresis_counter`** *(Multi-step stateful loop with clamping, reset, and backoff)*: `state = {'init', 'hi'}`, `intervention = {'s1', 's2', 's3'}`. Passive prefix `D_0` keeps cumulative sum $\le \text{hi}$. Four nominal laws: `pure_accumulator`, `sticky_ceiling`, `trip_reset_zero`, `halving_backoff`; shifted law: `shifted_peak_hold`.
5. **`weighted_vote_committee`** *(Permuted 4-voter weighted quorum & veto logic)*: `state = {'flip', 'seat_order'}`, `intervention = {'v0', 'v1', 'v2', 'v3', 'aux'}`. Passive prefix `D_0` uses unanimous all-0 and all-1 votes (`aux = 0`; held-out sets `aux = 1` for strict disjointness). Four nominal laws: `supermajority_3of4`, `chair_tiebreak`, `veto_pair_ab`, `any_quorum_2of4`; shifted law: `shifted_even_quorum`.
6. **`ratio_integer_allocator`** *(Floor, ceiling, remainder, and nearest-integer division)*: `state = {'bonus', 'unit'}`, `intervention = {'total', 'shares'}`. Passive prefix `D_0` uses exact multiples (`total % shares == 0`). Four nominal laws: `floor_quota`, `ceil_quota`, `floor_plus_rem`, `rounded_nearest`; shifted law: `shifted_mod_scale`.

Every generated episode in `train_v3r_sft`, `train_v3r_rl_pool`, `val_v3r_dev`, and `eval_v3r_id` passes fail-closed verification of:
- `family_id not in H_unseen` and `mechanism_id not in UNSEEN_MECHANISM_IDS`,
- `hidden_params == {}` (`true_mechanism_id` is the sole secret),
- 100% passive observational equivalence across all 4 nominal rules (and shifted rule on shift episodes),
- 0% overlap between `held_out_interventions` and `passive_observations ∪ candidate_interventions`,
- 100% identification by non-privileged `active_sysid_eig` within `B = 3` steps on every nominal episode,
- Strict parameter-state disjointness between `train`, `val_v3r_dev`, and frozen `eval_v3r_id`.

---

## 4. Non-Learned Verifier & Cost-EIG Online RL Reward and Anti-Hacking Guards

Online RL (`Arm 2: V3R-RL`) uses **exclusively deterministic CPU sandbox and exact Bayesian EIG rewards** on `H_train` prompts (zero learned reward models or LLM judges):

1. **Hard format & security gate:** Malformed JSON, `0` syntactically valid hypotheses, truncation (`>= max_new_tokens`), or **any** `SafeHypothesisSandbox` security violation forces exact reward `0.0`.
2. **Anti-hacking guards (`src/axiom_world/v3_r/rewards.py`):**
   - **No lookup-table memorization:** Programs containing hardcoded branch-enumeration lookup tables over observed intervention values (`max_compare_branches > 4` or AST table-memorization check) or constant outputs when candidate outputs vary receive `0.0` generalization/diversity credit.
   - **No length inflation:** `Dr.GRPO` unbiased group-centered advantages ($r_i - \bar{r}$) eliminate low-variance std blow-up, and truncated rollouts receive `0.0`.
   - **DAPO dynamic zero-variance filtering:** Rollout groups ($G = 8$) with `reward_std < 0.02` are filtered out so gradient updates act exclusively on informative contrast groups.
3. **Exact reward decomposition ($R \in [0, 1]$):**
   - **Synthesis & active experiment-design turns (`turn_type = "initial_synthesis"`):**
     $$R_{\text{init}} = 0.25\,R_{\text{cons}}(D_0) + 0.30\,\frac{\min(n_{\text{distinct\_consistent}}, 4)}{4} + 0.30\,\frac{\mathrm{EIG}_{\text{cost}}(a_{\text{sandbox}}; D_0)}{\max_a \mathrm{EIG}_{\text{cost}}(a; D_0)} + 0.15\,\mathbf{1}[\text{true } h^* \text{ covered in pool}]$$
   - **Falsification-driven revision turns (`turn_type = "counterexample_revision"`):**
     - On nominal `H_train` episodes: $R_{\text{rev}} = 0.35\,\mathbf{1}[\text{all surviving consistent on } D_t] + 0.65\,\mathrm{Acc}_{\text{held\_out}}(\text{sandbox execution})$.
     - On shifted `H_train` episodes (`is_mechanism_shift = true`): $R_{\text{shift}} = 0.40\,\mathbf{1}[\text{consistent shifted code OR honest } \texttt{out\_of\_family=true}\text{ with } 0\text{ overconfident errors}] + 0.60\,(1.0 - \mathrm{Brier}_{\text{held\_out}})$.

---

## 5. Causal 3-Arm Attribution and Serving Parity

All three arms evaluate the identical frozen `Qwen/Qwen3-8B` base architecture (`enable_thinking = False`, `bfloat16`, `sdpa`) using strictly **unmerged `PEFT BF16` (`merge_adapter = False`)** to eliminate `merge_and_unload()` serving drift documented in Protocol `v2-IT Unit 1`. Both `V3R-SFT` and `V3R-RL` must pass a `20`-episode serving-parity check on `val_v3r_dev` (`0` frozen eval episodes accessed) before any frozen 4-axis evaluation begins.
