# Protocol v3 Feasibility Diagnostic (Unit 1) — Pre-Registration: Executable Transition Hypotheses and Cost-Effective Discriminating Experiments

**Status:** Pre-registered and cryptographically frozen (`2026-12-31`, frozen in git strictly prior to any GPU allocation or frozen-suite evaluation run; zero-amendment target).
**Track:** `v3` Feasibility Diagnostic ([`docs/roadmap.md`](../../roadmap.md) §9, §10, §11, §13).
**Companion Design Note:** [`v3_feasibility_design_note.md`](v3_feasibility_design_note.md) (10-paper prior-art positioning map and exact mathematical definitions).
**Configuration file:** [`configs/protocols/v3/feasibility_unit1.yaml`](../../../configs/protocols/v3/feasibility_unit1.yaml).
**Implementation package:** `src/axiom_world/v3_feasibility/` (`scripts/v3_feasibility/build_v3_feasibility_suites.py`, `scripts/v3_feasibility/run_v3_feasibility_pilot.py`).

> **Scope, non-novelty framing, and strict track separation:** This study is a bounded **feasibility diagnostic** testing whether fixed open-weight 8B language models can express competing observationally equivalent transition mechanisms as executable Python hypotheses and select cost-effective discriminating experiments against an exact enumerable Bayesian EIG reference. It makes **no claim of algorithmic novelty**, **no claim of natural-law discovery**, and **must never be reported as completion of `v3`**. It operates in a completely isolated module (`src/axiom_world/v3_feasibility/`, `data/v3/`) without modifying `PlayWorld v1` or frozen `v2.0-CLB` files (`outside_v2_clb_scope = true`, `modifies_playworld_v1 = false`, `modifies_v2_clb = false`, `is_clb_distributed_rl = false`, `is_v3_completion_claim = false`).

---

## 1. Frozen Diagnostic Suites and Construction Invariants

All evaluation episodes are generated deterministically by `scripts/v3_feasibility/build_v3_feasibility_suites.py` (`seed = 20261231`) and cryptographically anchored in `data/v3/feasibility_unit1/freeze_manifest.json` (`manifest_fingerprint = sha256:bbf3bbca7442174661c7cfe8c2b7c9aca417ea1d0fc9c57ca5096d2976273a1d`). Every runner verifies the manifest SHA-256 fingerprint fail-closed before executing any episode.

| Frozen Suite | Episodes | Mechanism Families (`4` balanced) | Structure & Diagnostic Purpose |
| :--- |---:|---|---|
| **`diag_in_family`** | `120` | `threshold_vs_linear_gate`, `causal_switch_circuit`, `conservation_vs_decay_flow`, `order_sensitive_automaton` (`30` each) | True mechanism $h^* \in \mathcal{H}_F$ (uniform cost $c(a) = 1$). Initial passive log $D_0$ is provably observationally equivalent across all `4` mechanisms in $\mathcal{H}_F$. Tests multi-hypothesis expression, discriminating experiment selection, revision, and held-out intervention prediction ($K = 6$ unseen test probes). |
| **`diag_cost_asymmetric`** | `60` | All `4` families (`15` each) | True mechanism $h^* \in \mathcal{H}_F$ with heterogeneous positive integer experiment costs $c(a) \in \{1, 2, 4\}$. Distinguishes cost-effective experiment selection ($\mathrm{EIG}(a)/c(a)$ regret) from naive high-cost probing. |
| **`diag_mechanism_shift`** | `60` | All `4` families (`15` each) | True mechanism $h^{\text{shift}} \notin \mathcal{H}_F$ is an **out-of-family shifted transition law** that matches the passive log $D_0$ identically to $\mathcal{H}_F$ but contradicts every nominal rule in $\mathcal{H}_F$ under discriminating interventions. Measures failure under mechanism shift, out-of-family code generalization, misspecification detection, and overconfident error rates. |
| **Total frozen diagnostic benchmark** | **`240`** | `4` isolated families | `1,440` paired held-out intervention predictions (`240 × 6`) + up to `720` active experiment steps (`B = 3` steps/episode). |

A disjoint calibration slice (`diag_dev_sanity`, `20` episodes, `seed = 20261230`, zero episode-ID or parameter-seed overlap with the `240` frozen episodes) is reserved exclusively for pre-pilot format/sandbox verification before touching any frozen suite.

### Mandatory build-time invariants (verified fail-closed)
1. **Exact passive observational equivalence:** On every episode in all three suites, every nominal hypothesis $h \in \mathcal{H}_F$ matches $100\%$ of the passive prefix $D_0$, and on `diag_mechanism_shift` the shifted ground-truth $h^{\text{shift}}$ also matches $100\%$ of $D_0$.
2. **Non-trivial identifiability:** On every `diag_in_family` and `diag_cost_asymmetric` episode, $\max_{a \in \mathcal{A}_F} \mathrm{EIG}(a; D_0) > 0$, and the exact `active_sysid_eig` policy identifies $h^*$ within the experiment budget $B = 3$.
3. **Held-out separation:** The $K = 6$ held-out test interventions $\mathcal{A}_{\text{test}} \subset \mathcal{A}_F \setminus D_0$ are guaranteed disjoint from $D_0$ and contain interventions on which rival hypotheses in $\mathcal{H}_F$ disagree, preventing vacuous constant predictions from scoring `1.0`.
4. **Zero-leakage actor boundary:** `LeakageGuard` asserts fail-closed before every actor prompt that `true_mechanism_id`, hidden parameter values, and evaluator-only fields are absent from `ActorObservationView`.

---

## 2. Models, Serving Invariants, and Pre-Pilot Format Sanity Gate

### 2.1 Primary endpoint and exploratory transfer probe
- **Primary LLM stratum (`Qwen/Qwen3-8B`):** Revision `b968826d9c46dd6066d109eabc6255188de91218`, `bfloat16`, `sdpa`, deterministic greedy decoding (`temperature = 0.0`, `do_sample = false`, `max_new_tokens = 1024`) for `llm_direct_no_exec_hyp` and `llm_exec_hyp`, and `temperature = 0.7`, `top_p = 0.95` across $K = 4$ hypothesis particles for `llm_exec_hyp_smc` (`seed = 42`).
  - **Chat-template discipline (lesson from `v2-IT Unit 1`):** `C2_instruct` suffered `92%` `<think>` preamble truncation in `v2-IT Unit 1` when default thinking mode ran inside tight budgets. This pilot explicitly sets `enable_thinking = False` in `tokenizer.apply_chat_template(...)` (with a strict JSON + Python code output contract) so completions emit structured hypotheses and experiment selections directly without thinking-token exhaustion.
- **Secondary exploratory transfer probe (`AP1-s42-relaxed`, optional within pilot budget):** Unmerged `PEFT BF16` (`merge_adapter = False`, `m97j/aw-v2-ap-adapters`, subfolder `ap1-s42-relaxed`, `adapter_model.safetensors` `sha256:2c5291419536ceb9c855c2bace2add0cbaa6e04ec8bb0c9e8a71a52301fb9ccf`) mounted on `Qwen/Qwen3-8B-Base` (`49e3418f...`), evaluated on `diag_in_family` (`n = 120`) under `llm_direct_no_exec_hyp` and `llm_exec_hyp` strictly as an explicitly labelled **exploratory cross-task transfer probe** (outside primary Holm family).

### 2.2 Pre-pilot disjoint format & sandbox gate (`20` episodes, `diag_dev_sanity`)
Before accessing any of the `240` frozen diagnostic episodes (`0 / 240` accessed prior), `Qwen/Qwen3-8B` runs `llm_direct_no_exec_hyp` and `llm_exec_hyp` on `diag_dev_sanity` (`n = 20`):
- **Pass criteria:** JSON/action parse validity $\ge 90\%$, truncation rate $\le 5\%$, sandbox execution safety violations $= 0$, leakage-guard trips $= 0$.
- **Fail-closed behavior:** If the pre-pilot gate fails, execution halts immediately before touching any frozen suite; any prompt-format repair is logged before re-freezing rather than retuning on frozen episodes.

---

## 3. Experimental Conditions (`7` Core Conditions on All `240` Frozen Episodes)

Every core condition runs on identical paired episodes (`240` episodes × `B = 3` experiment steps + `K = 6` held-out predictions) and produces deterministic replay-verifiable JSONL trace bundles:

1. **`random_experiment` (Non-LLM CPU baseline):** Uniform random valid intervention selection (`seed = 42`) paired with exact Bayesian posterior inference over $\mathcal{H}_F$.
2. **`fixed_sequence` (Non-LLM CPU baseline):** Pre-registered fixed deterministic intervention sweep per family (independent of observed outcomes) paired with exact Bayesian posterior inference over $\mathcal{H}_F$.
3. **`active_sysid_eig` (Non-LLM classical active-learning / system-ID baseline):** Exact enumerable Bayesian posterior over $\mathcal{H}_F$ selecting $\arg\max_{a \in \mathcal{A}_F} \mathrm{EIG}(a; D_{t-1}) / c(a)$ from observations only.
4. **`privileged_oracle` (Explicitly labelled privileged upper reference — `privileged = true`):** Evaluator-only upper bound with access to true $h^*$ (minimum-cost separator + exact $h^*$ held-out prediction; never reported as a competing method).
5. **`llm_direct_no_exec_hyp` (Same-model ablation without executable hypotheses):** `Qwen/Qwen3-8B` selects interventions and predicts held-out outcomes + calibrated probabilities directly in JSON without writing or executing Python transition rules.
6. **`llm_exec_hyp` (Primary executable-hypothesis actor):** `Qwen/Qwen3-8B` proposes $\ge 2$ competing Python `def transition(state, intervention): ...` hypotheses, validates them in `SafeHypothesisSandbox` against $D_t$, chooses the intervention maximizing empirical sandbox disagreement per unit cost (or explicit model choice grounded in sandbox execution table), revises hypotheses after receiving each authoritative simulator outcome, and predicts held-out outcomes strictly by executing surviving hypotheses in `SafeHypothesisSandbox`.
7. **`llm_exec_hyp_smc` (Optional particle-SMC actor over hypotheses, $K = 4$):** `Qwen/Qwen3-8B` samples $K = 4$ executable hypothesis particles per step, weights each particle strictly by exact observation consistency $\Phi_{\text{obs}}(h; D_t) = \mathbf{1}[\forall (a,o)\in D_t, h(a)=o]$, resamples/revises dead particles when effective sample size drops below $0.5 K$, selects interventions maximizing empirical particle predictive entropy per unit cost, and predicts held-out outcomes via consistency-weighted sandbox execution.

---

## 4. Primary Confirmatory Hypothesis Family (`V3D-Q1`–`V3D-Q4`, Holm–Bonferroni $\alpha = 0.05$)

All four primary contrasts evaluate exact paired episodes on `Qwen/Qwen3-8B` using `10,000`-resample paired bootstrap `95%` confidence intervals and `10,000`-iteration two-sided paired sign-flip permutation tests (`seed = 42`), with Holm–Bonferroni family-wise error control at $\alpha = 0.05$:

| Contrast ID | Suite Scope & Paired $N$ | Paired Metric Comparison (A vs. B) | Pre-Registered Prediction & Falsification Boundary |
| :--- | :--- | :--- | :--- |
| **`V3D-Q1`** | `diag_in_family` + `diag_cost_asymmetric` ($N = 180$) | `llm_exec_hyp` vs. `llm_direct_no_exec_hyp` on **held-out intervention accuracy** (`held_out_acc`) | **Executable-hypothesis benefit:** $\Delta > 0$ and $p_{\text{Holm}} < 0.05$. Falsified if $\Delta \le 0$ or n.s. (indicating executable code scaffolding does not improve held-out prediction over direct reasoning on 8B). |
| **`V3D-Q2`** | `diag_in_family` + `diag_cost_asymmetric` ($N = 180$) | `llm_exec_hyp` vs. `random_experiment` on **mean cost-normalized EIG regret** (lower is better; $\Delta = \text{Regret}_B - \text{Regret}_A$) | **Active experiment selection above chance:** `llm_exec_hyp` achieves strictly lower cost-normalized EIG regret than random probing ($\Delta > 0$, $p_{\text{Holm}} < 0.05$). Falsified if $\Delta \le 0$ or n.s. |
| **`V3D-Q3`** | `diag_in_family` + `diag_cost_asymmetric` ($N = 180$) | `active_sysid_eig` vs. `llm_exec_hyp` on **held-out intervention accuracy** (and secondary EIG regret) | **Remaining feasibility gap to exact Bayesian active learning:** Quantifies exact residual gap $\Delta_{\text{gap}}$ between classical exact system ID and 8B executable-hypothesis reasoning (two-sided test; parity defined as $|\Delta| \le 0.03$). |
| **`V3D-Q4`** | `diag_mechanism_shift` ($N = 60$) | `llm_exec_hyp` vs. `llm_direct_no_exec_hyp` on **mechanism-shift overconfident-error rate** (lower is better) and **out-of-family held-out accuracy** (composite shift robustness; primary endpoint: **held-out Brier score reduction**, lower is better) | **Shift calibration & code revision:** Tests whether sandbox-verified falsification of initial hypotheses reduces Brier error under out-of-family shift relative to direct LLM prediction ($\Delta > 0$, $p_{\text{Holm}} < 0.05$). Falsified if $\Delta \le 0$ or n.s. |

### Secondary exploratory analyses (explicitly labelled exploratory, unadjusted CIs)
1. **SMC particle scaling (`llm_exec_hyp_smc` vs. `llm_exec_hyp`):** Paired delta on `held_out_acc`, `initial_consistent_distinct_rate`, `mean_eig_cost_regret`, and inference GPU-seconds/episode.
2. **Cost-asymmetry ablation (`diag_cost_asymmetric`, $N = 60$):** Compare `llm_exec_hyp` vs. `fixed_sequence` and `llm_direct_no_exec_hyp` specifically on total experiment cost and bits-per-unit-cost efficiency.
3. **Syntax-vs-semantics failure decomposition:** Separate syntax-invalid code, sandbox-blocked code, consistent-but-degenerate single-hypothesis outputs (`< 2` functionally distinct hypotheses), and consistent-but-poorly-selected experiments.
4. **PlayWorld-RL transfer probe (`AP1-s42-relaxed` vs. `Qwen3-8B` on `diag_in_family`, $N = 120$):** Tests whether PlayWorld v1 online RL transfers positively or specializes away from Python executable-hypothesis synthesis.

---

## 5. Independent CPU Replay Verification and Provenance Requirements

1. **100% independent CPU sandbox replay:** After the pilot run completes, every recorded episode trace (`action_history`, `synthesized_programs`, `held_out_predictions`) is re-executed independently on CPU against the authoritative hidden simulator and `SafeHypothesisSandbox`, requiring `all_replays_exact_match = true` (`0` mismatches).
2. **Compute & latency accounting:** Every condition logs total GPU-seconds, prompt/completion tokens, sandbox execution time, and episodes/hour on the pinned single GPU (`NVIDIA RTX PRO 6000 Blackwell 96GB` or `NVIDIA A100 80GB`, exact device recorded in manifest).
3. **Reporting discipline:** Negative or null results (e.g., if `llm_exec_hyp` fails to beat `llm_direct_no_exec_hyp`, or lags `active_sysid_eig` widely, or fails under `diag_mechanism_shift`) are reported in full as diagnostic evidence governing whether `v3` requires dedicated executable-hypothesis post-training before wider scale-up.
