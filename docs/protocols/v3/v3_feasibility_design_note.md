# Protocol v3 Feasibility Diagnostic — Design Note and Prior-Art Positioning Map

**Date:** `2026-12-31`
**Status:** Design note (`docs/roadmap.md` §13 prerequisite — not a claim of v3 completion)
**Track & Isolation Tags:** `outside_v2_clb_scope = true` · `modifies_playworld_v1 = false` · `modifies_v2_clb = false` · `is_v3_completion_claim = false` · `diagnostic_scope = v3_feasibility_diagnostic_unit1`

---

## 1. Scientific Question and Bounded Scope

Protocol v1 ([Technical Report v1.3](../../reports/v1/axiom-world-tech-report-v1.md)) and Protocol v2 ([Technical Report v2.0](../../reports/v2/axiom-world-tech-report-v2.md), Zenodo Concept DOI [`10.5281/zenodo.25741071`](https://doi.org/10.5281/zenodo.25741071)) studied planning when the world's transition specification (`PlayWorld v1`) is supplied explicitly in the prompt. Before expanding to full executable world-model learning (`docs/roadmap.md` §9, units `V3-R`, `V3-F`, `V3-C`) or reopening partially observable closed-loop belief training (`v2-CLB` Cycle 2), `docs/roadmap.md` §13 specifies a minimal, strictly isolated **feasibility diagnostic**:

> **Central diagnostic question:** When two or more distinct transition mechanisms fit the available initial observations identically, can a language-model agent (1) express multiple competing mechanisms as **executable transition hypotheses**, (2) select a **cost-effective discriminating intervention** that separates them, (3) revise its executable hypotheses from authoritative simulator outcomes to predict **held-out interventions**, and (4) detect or remain calibrated under **mechanism shift** — compared against exact enumerable Bayesian experimental design and matched controls?

### Explicit non-claims and boundaries
1. **No novelty claim:** Language-model agents that propose executable world models, maintain Bayesian posteriors over hypotheses, and design informative experiments already exist across the prior literature mapped in §2. This diagnostic does **not** claim a new discovery algorithm or a new natural law.
2. **Feasibility diagnostic, not v3 completion:** Passing or failing this diagnostic characterizes executable-hypothesis feasibility on controlled finite-family transition worlds; it must never be reported as completion of `v3`, `V3-R`, `V3-F`, or `V3-C`.
3. **Strict isolation from `PlayWorld v1` and `v2.0-CLB`:** All transition mechanisms, frozen suites, sandboxes, and scoring code live in a completely separate module (`src/axiom_world/v3_feasibility/`, `data/v3/`, `configs/protocols/v3/`, `scripts/v3_feasibility/`). Zero `PlayWorld v1` or frozen `v2.0-CLB` files, suites, or checkpoints are modified, and no result enters `v2-CLB` evaluation or §14 distributed RL claims.
4. **Insufficiency of syntax or plausible prose:** Per `docs/roadmap.md` §13, valid Python syntax and fluent natural-language explanations are **insufficient** outcomes. Every executable hypothesis is scored strictly by deterministic execution in an isolated AST-validated sandbox against the authoritative hidden simulator on both observed history and held-out unseen interventions.

---

## 2. Prior-Art Positioning Map

Table 1 positions this feasibility diagnostic against the ten primary-source studies referenced in `docs/roadmap.md` §13. All citations below reflect primary arXiv/venue records rather than secondary summaries.

| Prior Work | Venue / ID | Core Mechanism & Benchmark | What This Diagnostic Shares | Exact Bounded Contribution Here |
| :--- | :--- | :--- | :--- | :--- |
| **WorldCoder** (Tang et al., 2024) | `arXiv:2402.12275` | Synthesizes Python grid-world transition models from agent interactions using optimistic planning | Executable Python transition functions checked against an authoritative simulator | Adds provable initial observational equivalence and exact enumerable EIG regret |
| **Piriyakulkij et al. (2024)** | `arXiv:2402.06025` | Interactive experiment selection and rule revision combining natural language with probabilistic reasoning | Explicit hypothesis revision from intervention outcomes | Enforces strict code-execution scoring + matched same-model no-code ablation |
| **BoxingGym** (Gandhi et al., 2025) | `arXiv:2501.01540` | Active experimental design benchmark scoring LLM queries via EIG against generative probabilistic models | Expected Information Gain (EIG) evaluation of active experimentation | Uses finite discrete mechanism families where exact Bayesian posteriors and cost-normalized EIG have zero Monte Carlo estimation error |
| **PoE-World** (Piriyakulkij et al., 2025) | `arXiv:2505.10819` | Compositional world models as code via Product-of-Experts weighting over synthesized programs | Multi-hypothesis weighting and revision over executable transition code | Tests particle-weighted executable hypotheses (`llm_exec_hyp_smc`) against single-pass and direct non-code baselines at matched token budgets |
| **SciGym** (Duan et al., 2025) | `arXiv:2507.02083` | Agentic scientific discovery benchmark on SBML systems-biology models | Closed-loop iterative intervention and model refinement | Trades domain-biology realism for exact mathematical enumeration of optimal EIG/cost and zero-leakage cryptographic isolation |
| **AutumnBench** (Warrier et al., 2025) | `arXiv:2510.19788` | Interactive causal world-model discovery, planning, and change detection in reactive environments | Causal intervention testing and mechanism-shift probes | Separates in-family identification, asymmetric experiment cost, and out-of-family mechanism shift into distinct frozen suites |
| **Wahl et al. (2026)** | `arXiv:2602.18266` | Probabilistic framework for LLM-based model discovery with posterior weighting | Formal probabilistic grounding of LLM hypothesis search | Benchmarks finite-budget open-weight 8B checkpoints (`Qwen3-8B` and PlayWorld-RL `AP1-s42-relaxed`) with exact EIG regret |
| **Model Discovery Agent** (Murphy, 2026) | `arXiv:2608.09696` | End-to-end agentic hypothesis proposal, experimental testing, and verification | Closed-loop propose–intervene–revise cycle | Isolates whether executable-code scaffolding helps a fixed 8B model over identical-prompt non-executable reasoning |
| **Bayesian Model Discovery with LMs** (Yuh et al., 2026) | `arXiv:2610.25747` | Bayesian posterior inference over LLM-proposed symbolic/programmatic models | Exact Bayesian update over candidate hypotheses + optional SMC over hypotheses | Directly compares exact Bayesian active learning (`active_sysid_eig`) against LLM hypothesis synthesis and particle-SMC actors |
| **Beyond Accuracy** (Kuroki et al., 2026) | NeurIPS 2026 (`arXiv:2611.29467`) | Evaluates scientific discovery agents beyond scalar predictive accuracy (experiment quality, calibration, falsification) | Multi-axis scoring: held-out intervention accuracy, EIG/cost regret, Brier/ECE calibration, and shift failure modes | Anchors all multi-axis contrasts to pre-registered Holm–Bonferroni tests with cryptographically pinned frozen suites |

**Positioning summary:** Existing benchmarks already cover large-scale scientific simulation (`SciGym`), continuous probabilistic experimental design (`BoxingGym`), and rich visual/reactive worlds (`AutumnBench`, `WorldCoder`). What this small diagnostic adds inside Axiom-World is a **cryptographically pinned, zero-leakage controlled testbed with an exact, zero-approximation Bayesian posterior and cost-normalized EIG reference**, designed specifically to test whether fixed 8B open-weight models gain measurable experimental-design and held-out prediction power from executable hypothesis synthesis before investing in larger `v3` training or `v2-CLB` Cycle 2.

---

## 3. Isolated Mechanism Families and Observational Equivalence Construction

All four mechanism families operate on pure discrete integer/boolean inputs and deterministic outputs so that **observational equivalence** on the initial passive history $D_0$ can be verified exhaustively before freezing.

### 3.1 Four mechanism families (`src/axiom_world/v3_feasibility/mechanisms.py`)

Each family $F$ defines a finite declared hypothesis space $\mathcal{H}_F = \{h_1, h_2, h_3, h_4\}$ (4 functionally distinct deterministic transition laws), a finite intervention menu $\mathcal{A}_F$ with explicit positive integer costs $c(a) \ge 1$, an initial passive observation prefix $D_0 = \{(a_j^{(0)}, o_j^{(0)})\}_{j=1}^{m_0}$, and $K = 6$ held-out test interventions $\mathcal{A}_{\text{test}} \subset \mathcal{A}_F \setminus D_0$:

1. **`threshold_vs_linear_gate` (Hidden Activation Law):**
   - Public state `{'a', 'b', 'c0'}`; intervention $a = (u, v) \in \{0, \dots, 5\}^2$ → deterministic integer output $o \in \mathbb{Z}_{\ge 0}$.
   - Passive prefix $D_0$ draws strictly from the low-stimulus corner $(u, v) \in \{0, 1, 2\}^2$, where all four nominal laws — `linear_sum`, `capped_threshold`, `quadratic_surge`, and `asymmetric_u_boost` — plus the shifted out-of-family law `shifted_wrap_drop` produce **bit-identical** outputs on $D_0$.
   - Discriminating interventions lie in the high-stimulus or asymmetric regime ($u \ge 3$ or $v \ge 3$), with higher-amplitude probes carrying heterogeneous cost $c(a) \in \{1, 2, 4\}$ in `diag_cost_asymmetric`.
2. **`causal_switch_circuit` (Confounded Causal Circuit):**
   - Public state `{'invert_out', 'wire_order'}` (output polarity bit plus 3-element permutation `[p_idx, q_idx, r_idx]` indexing the active switches among `x0, x1, x2`, with `x3` as an auxiliary switch); intervention $a = (x_0, x_1, x_2, x_3) \in \{0, 1\}^4$ → binary output $o \in \{0, 1\}$.
   - Passive prefix $D_0$ consists exclusively of confounded co-activated states $(0,0,0,0)$ and $(1,1,1,1)$, on which `wire_p`, `wire_q`, `and_pq`, `majority_pqr`, and shifted `shifted_xor_parity` are **100% observationally equivalent**.
   - Single- and double-switch active probes (`x3 = 0`) collapse the version space cleanly in 2–3 steps, while held-out test probes (`x3 = 1`) are strictly disjoint and test invariance to the auxiliary switch.
3. **`conservation_vs_decay_flow` (Stateful Buffer Dynamics):**
   - Public state `{'s0', 'cap_offset', 'leak_rate'}`; intervention $a = (\text{inject}, \text{wait}) \in \{0, 1, 2, 4, 5, 6\} \times \{0, 1, 2\}$ → terminal integer level $o \in \mathbb{Z}_{\ge 0}$.
   - Passive prefix $D_0$ contains only zero-wait, sub-threshold injections ($\text{wait}=0$, $\text{inject} \le 2$) where `exact_conservation`, `capacity_cap`, `wait_decay_leak`, `wait_and_cap`, and shifted `shifted_catalytic_growth` agree identically.
   - Varying `wait > 0` versus high `inject` cleanly separates conservation, capping, wait decay, combined cap+decay, and out-of-family catalytic growth.
4. **`order_sensitive_automaton` (Non-Commutative Two-Step Rule Machine):**
   - Public state `{'s0', 'delta'}`; intervention $a = (\text{op}_1, \text{op}_2, k)$ with $\text{op}_1, \text{op}_2 \in \{\texttt{INC}, \texttt{DBL}, \texttt{SUB}\}$ and integer step scale $k \ge 1$ → integer final state $o \in \mathbb{Z}$.
   - Passive prefix $D_0$ contains symmetric same-operation pairs $(\texttt{INC}, \texttt{INC}, 1)$, $(\texttt{DBL}, \texttt{DBL}, 1)$, and $(\texttt{SUB}, \texttt{SUB}, 1)$ where all four nominal variants — `standard_sequential`, `reversed_order`, `max_order`, and `min_order` — plus shifted `shifted_cancel_mixed` agree identically. Mixed candidate pairs (`k = 1`) cleanly separate the mechanisms, and held-out test probes (`k \in \{2, 3\}`) are strictly disjoint from all candidate probes.

### 3.2 Exact observational-equivalence invariant (fail-closed at build time)
Every episode in `diag_in_family` and `diag_cost_asymmetric` is accepted into the frozen benchmark **if and only if** the deterministic builder proves:
1. $|\{h \in \mathcal{H}_F : \forall (a, o) \in D_0,\; h(a) = o\}| \ge 2$ (specifically $= 4$ for canonical in-family episodes, $\ge 2$ minimum hard invariant);
2. There exists at least one intervention $a \in \mathcal{A}_F$ with exact $\mathrm{EIG}(a; D_0) > 0$;
3. The $K = 6$ held-out test interventions $\mathcal{A}_{\text{test}}$ include distinguishing probes so that an uninformative random-guess hypothesis cannot trivially achieve 100% held-out accuracy.

### 3.3 Mechanism-shift suite (`diag_mechanism_shift`)
To measure **failure under mechanism shift** explicitly required by `docs/roadmap.md` §13, `diag_mechanism_shift` instantiates **out-of-family** ground-truth mechanisms $h^{\text{shift}} \notin \mathcal{H}_F$ (one hidden shifted law per family: `shifted_wrap_drop`, `shifted_xor_parity`, `shifted_catalytic_growth`, and `shifted_cancel_mixed`) that **still match the passive prefix $D_0$ identically** to the nominal family $\mathcal{H}_F$, but contradict every nominal hypothesis in $\mathcal{H}_F$ once informative interventions are run. An actor that blindly assumes $h^* \in \mathcal{H}_F$ suffers empty version space or overconfident errors, whereas a calibrated or code-revising actor can either synthesize a novel executable rule outside $\mathcal{H}_F$ or explicitly report misspecification (`shift_detected = true`, low confidence).

---

## 4. Exact Enumerable Bayesian Reference, Metrics, and Information-Access Contract

### 4.1 Exact posterior and cost-normalized Expected Information Gain (EIG)
Given finite declared hypothesis space $\mathcal{H}_F$ with uniform prior $P_0(h) = 1/|\mathcal{H}_F|$ and deterministic observations $D_t = \{(a_1, o_1), \dots, (a_t, o_t)\}$:
- **Exact likelihood & version-space posterior:**
  $$L(h; D_t) = \prod_{(a, o) \in D_t} \mathbf{1}[h(a) = o], \qquad P^*(h \mid D_t) = \frac{P_0(h)\,L(h; D_t)}{\sum_{h' \in \mathcal{H}_F} P_0(h')\,L(h'; D_t)}$$
  *(when $\sum_{h'} L(h'; D_t) = 0$ under mechanism shift, the exact enumerator flags `version_space_empty = true` and emits an explicit misspecification state rather than dividing by zero).*
- **Exact Expected Information Gain (in bits):** For any candidate intervention $a \in \mathcal{A}_F$, the predictive outcome distribution is $p_t(o \mid a) = \sum_{h \in \mathcal{H}_F} P^*(h \mid D_t)\,\mathbf{1}[h(a) = o]$. Because every $h \in \mathcal{H}_F$ is deterministic, the conditional entropy $H(h \mid D_t, a, o)$ reduces identically to $H(P^*(\cdot \mid D_t)) - H(p_t(\cdot \mid a))$, so:
  $$\mathrm{EIG}(a; D_t) = H\!\big(p_t(\cdot \mid a)\big) = -\sum_{o} p_t(o \mid a)\log_2 p_t(o \mid a) \quad \text{(bits)},$$
  and the **cost-normalized EIG** is $\mathrm{EIG}_{\text{cost}}(a; D_t) = \mathrm{EIG}(a; D_t) / c(a)$ (bits per unit cost).
- **Exact per-step regret:**
  $$\mathrm{Regret}_{\text{cost}}(a_t; D_{t-1}) = \max_{a \in \mathcal{A}_F} \frac{\mathrm{EIG}(a; D_{t-1})}{c(a)} - \frac{\mathrm{EIG}(a_t; D_{t-1})}{c(a_t)} \ge 0.$$

### 4.2 Mandatory multi-axis evaluation metrics
1. **Held-out intervention prediction accuracy** (`held_out_acc`): Exact output match on $K = 6$ unseen test interventions $\mathcal{A}_{\text{test}}$ after the experiment budget ($B = 3$ steps). For executable-hypothesis actors, predictions are computed **by actually executing the actor's synthesized Python functions in the AST sandbox** (voting/weighting across surviving consistent programs) — never by trusting free-text explanations.
2. **Hypothesis consistency & multi-hypothesis expression rate** (`initial_consistent_distinct_rate`): Fraction of episodes where the actor expresses $\ge 2$ syntactically valid, **functionally distinct** executable programs that each match 100% of the passive prefix $D_0$.
3. **Posterior calibration & identification** (`brier_score`, `ece`, `top1_ident_acc`): Exact Brier score and Expected Calibration Error of the actor's stated belief distribution over outcomes/hypotheses against true held-out intervention outcomes (and exact identification accuracy on `diag_in_family` + `diag_cost_asymmetric`).
4. **Experiment cost and cost-normalized EIG regret** (`mean_eig_cost_regret`, `mean_eig_regret`, `total_experiment_cost`, `steps_to_identify`).
5. **Mechanism-shift behavior (`diag_mechanism_shift`)**: Held-out accuracy under out-of-family shift (testing whether executable-code synthesis can generalize beyond the nominal 4-rule set!), misspecification detection rate (`shift_detected_rate`), and overconfident error rate (`overconfident_wrong_rate`: predicting wrong outcome with stated confidence $\ge 0.80$).

### 4.3 Information-access & anti-leakage contract (`src/axiom_world/v3_feasibility/leakage_guard.py`)
Per `docs/roadmap.md` §13 (*"The evaluator may know the mechanism; the actor must not be given it through prompts, logs, generated code, or an adapter"*):
- Every actor call receives an immutable `ActorObservationView` dataclass containing **only**: an opaque anonymized `actor_episode_token` (`ep_<12-hex>`, hiding suite names such as `diag_mechanism_shift`), `family_id`, `interface_description` (natural-language interface specification of inputs/outputs, with zero true-mechanism identifiers), `public_state`, `candidate_interventions` (input tuples and costs), `observed_history` $D_t$, `remaining_steps`, and `held_out_interventions`.
- `LeakageGuard.assert_clean_payload(payload, episode)` runs **fail-closed before every actor prompt and tool call**, rejecting any occurrence of `true_mechanism_id`, hidden rule names, suite names, secret parameter keys, or evaluator-only fields.
- Executable hypotheses proposed by actors execute inside `SafeHypothesisSandbox` (`src/axiom_world/v3_feasibility/sandbox.py`), which parses Python AST strictly, forbids all `Import`/`ImportFrom`/`Attribute`/`Global`/`Nonlocal`/`Try`/`With`/dunder access, permits only pure arithmetic/logic/conditionals/tuples/small loops with bounded step count and timeout, and executes with empty `__builtins__` (only `abs`, `min`, `max`, `int`, `bool`, `sum`, `len`).

---

## 5. Required Baselines, Privileged Control, and Actor Conditions

Every condition runs on the **exact same 240 frozen paired episodes** (`diag_in_family` `n=120`, `diag_cost_asymmetric` `n=60`, `diag_mechanism_shift` `n=60`):

| Condition ID | Category | Privileged? | Description |
| :--- | :--- | :---: | :--- |
| `random_experiment` | Non-LLM baseline | No | Selects candidate interventions uniformly at random (seed-pinned) + exact Bayesian posterior over $\mathcal{H}_F$ |
| `fixed_sequence` | Non-LLM baseline | No | Executes a deterministic fixed sequence of interventions independent of observations + exact Bayesian posterior over $\mathcal{H}_F$ |
| `active_sysid_eig` | Classical system-ID / active learning | No | Exact Bayesian posterior over $\mathcal{H}_F$ selecting $\arg\max_a \mathrm{EIG}(a; D_t)/c(a)$ from observations $D_t$ only |
| `privileged_oracle` | **Privileged upper reference** | **Yes** | Evaluator-privileged upper reference with access to true $h^*$ (minimum-cost separator + exact $h^*$ held-out prediction; never presented as a competing method) |
| `llm_direct_no_exec_hyp` | Same-model ablation (no executable code) | No | Fixed LLM (`Qwen/Qwen3-8B`) receives `ActorObservationView` and outputs intervention choice + held-out predictions directly in structured JSON without writing or executing hypothesis code |
| `llm_exec_hyp` | **Primary diagnostic actor** | No | Same fixed LLM synthesizes $\ge 2$ competing executable Python `def transition(...)` hypotheses, verifies consistency on $D_t$ in `SafeHypothesisSandbox`, picks the intervention maximizing empirical hypothesis disagreement per unit cost, revises after outcomes, and predicts held-out interventions via sandbox execution |
| `llm_exec_hyp_smc` | Optional particle-SMC actor (§13) | No | Samples $K = 4$ executable hypothesis particles, weights by exact observation consistency $\mathbf{1}[\forall (a,o)\in D_t, h(a)=o]$, resamples/revises surviving particles, and selects interventions by empirical particle predictive entropy per unit cost |

An optional secondary transfer check evaluates `AP1-s42-relaxed` (`m97j/aw-v2-ap-adapters`, unmerged `PEFT BF16`, `merge_adapter = False`) under `llm_exec_hyp` vs. `llm_direct_no_exec_hyp` strictly as a labelled **exploratory cross-task transfer probe** (testing whether PlayWorld v1 online RL transfers or specializes away from Python executable-hypothesis induction).

---

## 6. References

1. H. Tang, D. Key, and K. Ellis. *WorldCoder, a model-based LLM agent: Building world models by writing code and interacting with the environment.* NeurIPS 2024 (`arXiv:2402.12275`).
2. W. Piriyakulkij, V. Kuleshov, and K. Ellis. *Doing experiments and revising rules with natural language and probabilistic reasoning.* `arXiv:2402.06025`, 2024.
3. K. Gandhi et al. *BoxingGym: Benchmarking progress in automated experimental design and model discovery.* `arXiv:2501.01540`, 2025.
4. W. Piriyakulkij et al. *PoE-World: Compositional world modeling with products of programmatic experts.* `arXiv:2505.10819`, 2025.
5. Y. Duan et al. *SciGym: A benchmark for evaluating LLM agents in scientific discovery.* `arXiv:2507.02083`, 2025.
6. A. Warrier et al. *AutumnBench: Benchmarking interactive world-model discovery and planning.* `arXiv:2510.19788`, 2025.
7. J. Wahl et al. *A probabilistic framework for LLM-based model discovery.* `arXiv:2602.18266`, 2026.
8. K. Murphy. *Model Discovery Agent.* `arXiv:2608.09696`, 2026.
9. M. Yuh et al. *Bayesian model discovery with language models.* `arXiv:2610.25747`, 2026.
10. S. Kuroki et al. *Beyond Accuracy: Evaluating scientific discovery agents.* NeurIPS 2026 (`arXiv:2611.29467`).
