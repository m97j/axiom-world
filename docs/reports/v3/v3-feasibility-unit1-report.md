# Protocol v3 Feasibility Diagnostic (Unit 1) Report — Executable Transition Hypotheses and Cost-Effective Discriminating Experiments

**Date:** `2026-12-31`
**Protocol:** `v3-feasibility-unit1` ([Design Note](../../protocols/v3/v3_feasibility_design_note.md) · [Pre-Registration](../../protocols/v3/v3_feasibility_pilot_registration.md) · [Amendments `A-V3U1-1` / `A-V3U1-2`](../../protocols/v3/v3_feasibility_unit1_amendments.md) · [Config](../../../configs/protocols/v3/feasibility_unit1.yaml))
**Frozen Pre-Registration Anchor:** `900307037f14189bbbe09d9eed7c2022beb98dbd` (`data/v3/feasibility_unit1/freeze_manifest.json` `sha256:bbf3bbca7442174661c7cfe8c2b7c9aca417ea1d0fc9c57ca5096d2976273a1d`)
**Hardware:** Single `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`96 GB`)
**Verification:** `1,920 / 1,920` frozen and transfer-probe episodes independently replayed on CPU (`all_replays_exact_match = true`, `0` sandbox escapes)

> **Scope, non-novelty, and isolation boundary:** This report records a bounded **feasibility diagnostic** (`docs/roadmap.md` §13) evaluating whether fixed 8B open-weight language models can express observationally equivalent transition mechanisms as executable Python hypotheses and select cost-effective discriminating experiments against an exact enumerable Bayesian EIG reference. It makes **no claim of algorithmic novelty**, **no claim of natural-law discovery**, and **is not a claim of Protocol v3 completion** (`is_v3_completion_claim = false`, `outside_v2_clb_scope = true`, `modifies_playworld_v1 = false`, `modifies_v2_clb = false`, `is_clb_distributed_rl = false`).

---

## 1. Executive Summary

Across `240` cryptographically frozen diagnostic episodes spanning four isolated discrete mechanism families (`diag_in_family` $n=120$, `diag_cost_asymmetric` $n=60$, `diag_mechanism_shift` $n=60$; `1,440` strictly unseen held-out test probes per condition) and seven paired conditions (`1,680` core episodes + `240` exploratory cross-task transfer-probe episodes, `100%` CPU sandbox replay verified), **three of four pre-registered Holm–Bonferroni contrasts (`V3D-Q1`, `V3D-Q3`, `V3D-Q4`) reached significance at $\alpha = 0.05$ and one (`V3D-Q2`) was falsified / non-significant**:

1. **Executable-hypothesis scaffolding yields large held-out accuracy and calibration gains on a fixed 8B instruct model (`V3D-Q1` confirmed, $p_{\text{Holm}} = 0.0004$):** On paired in-family + cost-asymmetric episodes ($N = 180$), `llm_exec_hyp` (`Qwen/Qwen3-8B`, `enable_thinking=False`) outperformed matched no-code `llm_direct_no_exec_hyp` by **`+14.63 pp`** (`49.07%` vs. `34.44%`, `95% CI [+8.43, +20.93] pp`), achieved **`100.0%` Python syntax validity** (`0` sandbox violations, `100.0%` parse validity, `0.0%` truncation), expressed $\ge 2$ functionally distinct consistent Python hypotheses on `68.9%` of initial passive prefixes, reduced Brier error **`4.9×`** (`0.5328 → 0.1087`, $p_{\text{raw}} = 0.0001$), and cut overconfident wrong predictions from `63.5%–68.3%` down to `3.3%–6.1%`.
2. **Active experiment selection over misspecified synthesized pools does not reliably beat random probing overall (`V3D-Q2` null / falsified, $p_{\text{Holm}} = 0.0639$):** Pooled across `diag_in_family` + `diag_cost_asymmetric` ($N = 180$), `llm_exec_hyp` did not significantly reduce mean cost-normalized EIG regret relative to `random_experiment` (`0.2716` vs. `0.3218`, $\Delta = -0.0501$, `95% CI [-0.1024, +0.0029]`). Disaggregated analysis explains why: `llm_exec_hyp` **did** significantly beat random on cost-asymmetric probing (`diag_cost_asymmetric`, $N = 60$: regret `0.2496` vs. `0.4108`, $p_{\text{raw}} = 0.0004$; experiment cost `4.30` vs. `5.92`, $p_{\text{raw}} = 0.0001$), but matched random on uniform-cost `diag_in_family` (`0.2826` vs. `0.2773`) because incomplete hypothesis pools distorted empirical EIG selection.
3. **A `50.93 pp` feasibility gap remains to exact Bayesian active system identification (`V3D-Q3`, $p_{\text{Holm}} = 0.0004$):** Non-privileged `active_sysid_eig` achieved **`100.0%`** held-out accuracy (`0.000` cost-EIG regret, `0.000` Brier) across all `180` in-family/cost-asymmetric episodes versus `49.07%` for `llm_exec_hyp` ($\Delta_{\text{gap}} = +50.93\text{ pp}$, `95% CI [+44.72, +57.41] pp`). Per-family diagnostics show this gap is driven **entirely by semantic hypothesis-family coverage** (`surv_ge1 = 45.8%` in-family), not Python syntax (`100.0%` valid).
4. **Under out-of-family mechanism shift, sandbox-verified falsification cuts Brier error `2.8×` and eliminates overconfident errors (`V3D-Q4` confirmed, $p_{\text{Holm}} = 0.0004$):** On `diag_mechanism_shift` ($N = 60$), `llm_exec_hyp` reduced Brier error from `0.6120` (`llm_direct_no_exec_hyp`, `74.7%` overconfident wrong, `0.0%` shift detection) to **`0.2191`** ($\Delta = -0.3929$, `95% CI [-0.4401, -0.3465]`, `0.0%` overconfident wrong, `75.0%` shift detection). Furthermore, on `causal_switch_circuit` (`n = 15`), `llm_exec_hyp` synthesized the exact out-of-family parity gate (`(p + q + r) % 2 ^ invert_out`) on **`15 / 15` (`100.0%`)** episodes where closed-family `active_sysid_eig` scored `8.9%`. *(See §4.2 for mandatory disclosure of a deterministic median-fallback coincidence on `order_sensitive_automaton`.)*
5. **Exploratory findings (`llm_exec_hyp_smc` and `AP1-s42-relaxed`):** Particle SMC ($K = 4$, `temp = 0.7`) lowered EIG/cost regret (`0.1705` vs. `0.2716`, $p_{\text{raw}} = 0.0001$) and raised shift detection (`96.7%` vs. `75.0%`), but lowered held-out accuracy (`40.37%` vs. `49.07%`, $p_{\text{raw}} = 0.0001$) because independent single-particle draws collapsed initial hypothesis diversity (`35.0%` vs. `68.9%`). On the PlayWorld v1 online-RL checkpoint `AP1-s42-relaxed` (`diag_in_family`, $N = 120$, unmerged `PEFT BF16`), task specialization degraded raw format/code capability relative to `Qwen/Qwen3-8B` (`29.72%` vs. `49.44%`), yet executable-hypothesis scaffolding still improved held-out accuracy over direct prediction by **`+10.00 pp`** (`29.72%` vs. `19.72%`, $p_{\text{raw}} = 0.0003$).

---

## 2. Pre-Pilot Gate and Protocol Amendments

- **Pre-pilot format & sandbox gate (`diag_dev_sanity`, $n = 20$, `0 / 240` frozen episodes touched prior):** Attempt 1 halted fail-closed before touching any frozen episode because the runner gated optional stochastic `llm_exec_hyp_smc` alongside §2.2's primary greedy actors (`llm_direct_no_exec_hyp` and `llm_exec_hyp` both passed `100%`) and exposed a 2-line duplicate-probe fallback bug in `ExecutableHypothesisLLMActor` (`fallback_id not in seen_ids`). Following pre-confirmatory [`Amendment A-V3U1-1`](../../protocols/v3/v3_feasibility_unit1_amendments.md) (zero prompt or threshold tuning; attempt-1 receipt archived immutably), re-verification on disjoint `diag_dev_sanity` passed all thresholds (`parse_valid = 1.00`, `truncation = 0.00`, `security_violations = 0`, `replay_exact_match = 1.00`, duplicate-probe episodes `0 / 20`, dev EIG/cost regret reduced from `0.586 → 0.189`).
- **Exploratory transfer-probe stopping optimization ([`Amendment A-V3U1-2`](../../protocols/v3/v3_feasibility_unit1_amendments.md)):** After all `7` primary core conditions (`1,680 / 1,680` frozen episodes) were completed and archived, explicit `stop_on_first_json=True` was enabled solely for the `AP1-s42-relaxed` (`Qwen3-8B-Base`) exploratory transfer probe because the base checkpoint emitted valid JSON followed by redundant tokens up to `max_new_tokens=1024`. Stopping upon completion of the first balanced JSON object is mathematically lossless under `extract_json_object` and left all primary results untouched.

---

## 3. Main Results: All Seven Core Conditions Across Frozen Suites

All seven conditions evaluated identical paired frozen episodes (`B = 3` active experiment steps, `K = 6` strictly unseen held-out test probes per episode). `privileged_oracle` (`privileged = true`) is an evaluator-side upper bound and not a competing non-privileged method.

### 3.1 `diag_in_family` ($N = 120$, uniform cost $c(a) = 1$, $h^* \in \mathcal{H}_F$)

| Condition | Priv? | Held-Out Acc | Brier (↓) | ECE (↓) | Overconf Wrong (↓) | Mean EIG/Cost Regret (↓) | Init Distinct $\ge 2$ | Shift Det | Parse Valid | Replay Match |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `privileged_oracle` | Yes | `100.00%` | `0.0000` | `0.0000` | `0.00%` | `0.0348` | — | `0.0%` | `100.0%` | `100.0%` |
| `active_sysid_eig` | No | **`100.00%`** | **`0.0000`** | **`0.0000`** | **`0.00%`** | **`0.0000`** | — | `0.0%` | `100.0%` | `100.0%` |
| `fixed_sequence` | No | `98.47%` | `0.0093` | `0.0000` | `0.00%` | `0.1875` | — | `0.0%` | `100.0%` | `100.0%` |
| `random_experiment` | No | `96.94%` | `0.0215` | `0.0125` | `0.00%` | `0.2773` | — | `0.0%` | `100.0%` | `100.0%` |
| `llm_direct_no_exec_hyp` | No | `36.25%` | `0.5234` | `0.5398` | `63.47%` | **`0.1137`** | `0.0%` | `0.0%` | `100.0%` | `100.0%` |
| **`llm_exec_hyp`** | No | **`49.44%`** | **`0.1023`** | **`0.1000`** | **`3.33%`** | `0.2826` | **`70.0%`** | `54.2%` | `100.0%` | `100.0%` |
| `llm_exec_hyp_smc` ($K=4$) | No | `40.97%` | `0.1253` | `0.1125` | `3.47%` | `0.2022` | `35.0%` | `63.3%` | `92.5%` | `100.0%` |

### 3.2 `diag_cost_asymmetric` ($N = 60$, heterogeneous costs $c(a) \in \{1, 2, 4\}$, $h^* \in \mathcal{H}_F$)

| Condition | Priv? | Held-Out Acc | Brier (↓) | ECE (↓) | Overconf Wrong (↓) | Mean EIG/Cost Regret (↓) | Mean Exp Cost (↓) | Init Distinct $\ge 2$ | Replay Match |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `privileged_oracle` | Yes | `100.00%` | `0.0000` | `0.0000` | `0.00%` | `0.0139` | `3.37` | — | `100.0%` |
| `active_sysid_eig` | No | **`100.00%`** | **`0.0000`** | **`0.0000`** | **`0.00%`** | **`0.0000`** | **`3.37`** | — | `100.0%` |
| `fixed_sequence` | No | `97.78%` | `0.0139` | `0.0000` | `0.00%` | `0.1132` | `4.00` | — | `100.0%` |
| `random_experiment` | No | `93.33%` | `0.0259` | `0.0167` | `0.00%` | `0.4108` | `5.92` | — | `100.0%` |
| `llm_direct_no_exec_hyp` | No | `30.83%` | `0.5517` | `0.5819` | `68.33%` | **`0.0914`** | `4.13` | `0.0%` | `100.0%` |
| **`llm_exec_hyp`** | No | **`48.33%`** | **`0.1215`** | `0.1472` | `6.11%` | `0.2496` | `4.30` | **`66.7%`** | `100.0%` |
| `llm_exec_hyp_smc` ($K=4$) | No | `39.17%` | `0.1267` | **`0.1139`** | **`2.22%`** | `0.1070` | **`3.55`** | `35.0%` | `100.0%` |

### 3.3 `diag_mechanism_shift` ($N = 60$, out-of-family ground truth $h^{\text{shift}} \notin \mathcal{H}_F$)

| Condition | Priv? | Held-Out Acc\* | Brier (↓) | ECE (↓) | Overconf Wrong (↓) | Shift Detected | Mean EIG/Cost Regret (↓) | Replay Match |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `privileged_oracle` | Yes | `100.00%` | `0.0000` | `0.0000` | `0.00%` | `100.0%` | `0.1722` | `100.0%` |
| `active_sysid_eig` | No | `5.00%` | **`0.0875`** | `0.2000` | **`0.00%`** | **`100.0%`** | **`0.0000`** | `100.0%` |
| `fixed_sequence` | No | `5.00%` | `0.0875` | `0.2000` | `0.00%` | `100.0%` | `0.1549` | `100.0%` |
| `random_experiment` | No | `4.44%` | `0.1076` | `0.2250` | `2.22%` | `96.7%` | `0.1688` | `100.0%` |
| `llm_direct_no_exec_hyp` | No | `23.33%` | `0.6120` | `0.6574` | `74.72%` | `0.0%` | `0.0889` | `100.0%` |
| **`llm_exec_hyp`** | No | **`59.44%`**\* | **`0.2191`** | **`0.1569`** | **`0.00%`** | `75.0%` | `0.1855` | `100.0%` |
| `llm_exec_hyp_smc` ($K=4$) | No | `47.78%`\* | `0.2826` | `0.2028` | `0.00%` | `96.7%` | `0.1691` | `100.0%` |

*\*See §4.2 for family-level decomposition separating genuine `15/15` out-of-family parity code discovery (`causal_switch_circuit`) from a `0`-survivor median-fallback coincidence (`order_sensitive_automaton`).*

### 3.4 Primary Confirmatory Holm–Bonferroni Family (`V3D-Q1`–`V3D-Q4`, $\alpha = 0.05$, `10,000` Resamples/Permutations)

| Contrast ID | Scope ($N$) | Metric | Mean A | Mean B | Paired $\Delta$ (A − B) | 95% Bootstrap CI | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Verdict |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | :--- |
| **`V3D-Q1`** (`llm_exec_hyp` vs. `llm_direct`) | In-family + Cost ($180$) | `held_out_acc` (↑) | `0.4907` | `0.3444` | **`+0.1463`** | `[+0.0843, +0.2093]` | `0.0001` | **`0.0004`** | **Confirmed** |
| **`V3D-Q2`** (`llm_exec_hyp` vs. `random`) | In-family + Cost ($180$) | `mean_eig_cost_regret` (↓) | `0.2716` | `0.3218` | `-0.0501` | `[-0.1024, +0.0029]` | `0.0639` | `0.0639` | **Falsified / n.s.** |
| **`V3D-Q3`** (`active_sysid_eig` vs. `llm_exec_hyp`) | In-family + Cost ($180$) | `held_out_acc` gap | `1.0000` | `0.4907` | **`+0.5093`** | `[+0.4472, +0.5741]` | `0.0001` | **`0.0004`** | **Large Gap Confirmed** |
| **`V3D-Q4`** (`llm_exec_hyp` vs. `llm_direct`) | Mechanism Shift ($60$) | `brier_score` (↓) | `0.2191` | `0.6120` | **`-0.3929`** | `[-0.4401, -0.3465]` | `0.0001` | **`0.0004`** | **Confirmed** |

---

## 4. Per-Family Diagnostics, Failure Decomposition, and Honest Shift Audit

### 4.1 Per-family breakdown on `diag_in_family` ($n = 30$ per family)

| Mechanism Family | `llm_direct` Acc (Brier) | `llm_exec_hyp` Acc (Brier) | `llm_exec_hyp` Init Distinct $\ge 2$ | `llm_exec_hyp` Final $\ge 1$ Survivor | `llm_exec_hyp` EIG/Cost Regret | `llm_exec_hyp_smc` Acc (Regret) |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| `threshold_vs_linear_gate` | `38.3%` (`0.508`) | **`50.0%`** (`0.041`) | `80.0%` | `50.0%` | `0.217` | `50.0%` (`0.094`) |
| `causal_switch_circuit` | `58.9%` (`0.339`) | **`64.4%`** (`0.262`) | `100.0%` | `50.0%` | `0.347` | `64.4%` (`0.337`) |
| `conservation_vs_decay_flow` | `37.8%` (`0.517`) | **`56.7%`** (`0.060`) | `100.0%` | `56.7%` | `0.567` | `26.7%` (`0.378`) |
| `order_sensitive_automaton` | `10.0%` (`0.730`) | **`26.7%`** (`0.046`) | `0.0%` | `26.7%` | `0.000` | `22.8%` (`0.000`) |

**Syntax-versus-semantics bottleneck diagnosis:**
1. **Zero syntax or sandbox bottleneck on greedy `llm_exec_hyp`:** Across all `240` frozen episodes, `llm_exec_hyp` achieved **`100.0%` syntax validity**, **`0` sandbox-blocked AST violations**, **`100.0%` JSON parse validity**, and **`0.0%` truncation**. (`llm_exec_hyp_smc` triggered `10` sandbox-blocked AST proposals across stochastic `temp = 0.7` draws — `99.4%` syntax validity, `0` escapes, `100.0%` replay match.)
2. **Primary bottleneck = semantic hypothesis-family coverage (`surv_ge1 = 45.8%` in-family):** Even when `Qwen/Qwen3-8B` expresses `2–3` distinct valid programs on passive $D_0$ (`100%` on switches and flow; `80%` on thresholds), it reliably writes simpler canonical laws (`linear_sum`, `capped_threshold`, `exact_conservation`, `capacity_cap`, `standard_sequential`), yet frequently omits harder compositional rules (`quadratic_surge`, `asymmetric_u_boost`, `wait_and_cap`, `reversed_order`, `max_order`, `min_order`). Once the authoritative simulator falsifies the simpler rules, revision fails to recover the missing rule on `54.2%` of in-family episodes (`73.3%` on `order_sensitive_automaton`), collapsing the survivor pool to `0`.
3. **Why `V3D-Q2` was null despite cost-asymmetric wins:** When the initial synthesized pool omits the true law (most acutely on `conservation_vs_decay_flow`, where `reg_cost = 0.567`), maximizing empirical EIG over an *incomplete* synthesized set selects interventions separating the wrong subset of candidates rather than the true family $\mathcal{H}_F$. Conversely, on `diag_cost_asymmetric` ($N = 60$, exploratory paired test), explicit cost division enabled `llm_exec_hyp` to significantly beat `random_experiment` on both cost-normalized EIG regret (`0.2496` vs. `0.4108`, $\Delta = -0.1612$, `95% CI [-0.2420, -0.0817]`, $p_{\text{raw}} = 0.0004$) and total experiment cost (`4.30` vs. `5.92`, $\Delta = -1.62$, $p_{\text{raw}} = 0.0001$).
4. **Why `llm_exec_hyp` dominates `llm_direct` on both accuracy and calibration:** Whenever `llm_exec_hyp` *does* cover the true law, deterministic sandbox execution eliminates integer arithmetic hallucinations (`llm_direct` dropped to `10.0%` accuracy / `0.730` Brier on `order_sensitive_automaton` where `k ∈ {2, 3}` scaled arithmetic); whenever coverage collapses to `0` survivors, exact sandbox falsification enforces calibrated low confidence (`0.25`) instead of overconfident guessing (`overconfident_wrong = 3.3%–6.1%` vs. `63.5%–68.3%`).

### 4.2 Transparent audit of `diag_mechanism_shift` ($n = 15$ per family)

| Shifted Family | `active_sysid_eig` Acc (Brier) | `llm_direct` Acc (Brier) | `llm_exec_hyp` Acc (Brier) | `llm_exec_hyp` $\ge 1$ Survivor | Mechanism Behind Result |
| :--- | :---: | :---: | :---: | ---: | :--- |
| `causal_switch_circuit` (`shifted_xor_parity`) | `8.9%` (`0.107`) | `54.4%` (`0.374`) | **`100.0%`** (**`0.000`**) | **`100.0%` (`15/15`)** | **Genuine out-of-family code synthesis:** synthesized exact `(p + q + r) % 2 ^ invert_out` on `15/15` episodes (`shift_det = 0%` because exact code survived). |
| `threshold_vs_linear_gate` (`shifted_wrap_drop`) | `3.3%` (`0.079`) | `22.2%` (`0.567`) | `37.8%` (`0.251`) | `0.0%` | Detected shift `100%`; `0` survivors → calibrated fallback (`0%` overconfident wrong). |
| `conservation_vs_decay_flow` (`shifted_catalytic_growth`) | `0.0%` (`0.063`) | `16.7%` (`0.696`) | `0.0%` (`0.063`) | `0.0%` | Detected shift `100%`; `0` survivors → exact parity with `active_sysid_eig` Brier (`0.0625`). |
| `order_sensitive_automaton` (`shifted_cancel_mixed`) | `7.8%` (`0.101`) | `0.0%` (`0.810`) | `100.0%`\* (`0.563`) | `0.0%` | **Fallback-median coincidence disclosure:** `0/15` rules synthesized (`shift_det = 100%`, confidence `0.25`), but the deterministic `median(observed_history)` fallback happened to equal constant `s0` on all held-out mixed probes (incurring Brier penalty `(0.25 − 1)^2 = 0.5625`). |

**Key audit check:** Excluding `order_sensitive_automaton` completely (`n = 45` remaining shifted episodes), `llm_exec_hyp` still outperforms `llm_direct_no_exec_hyp` overwhelmingly on Brier score (`0.1046` vs. `0.5459`, **`5.2×` lower error**) and held-out accuracy (`45.9%` vs. `31.1%`) with `0.0%` overconfident wrong predictions (vs. `74.7%` for `llm_direct`), while genuinely discovering executable out-of-family parity code on `15/15` circuit episodes where closed-family `active_sysid_eig` cannot leave $\mathcal{H}_F$ (`8.9%`). Note also that `causal_switch_circuit`'s interface description mentioned *"or an out-of-family parity gate"*, demonstrating conditional code translation of an unmodeled hint rather than unconstrained de novo discovery.

---

## 5. Secondary Exploratory Analyses

### 5.1 Particle-SMC (`llm_exec_hyp_smc`, $K = 4$, `temp = 0.7`) vs. Greedy Multi-Hypothesis (`llm_exec_hyp`)
- Across `diag_in_family` + `diag_cost_asymmetric` ($N = 180$), `llm_exec_hyp_smc` significantly **reduced** mean cost-normalized EIG regret (`0.1705` vs. `0.2716`, $\Delta = -0.1012$, `95% CI [-0.1316, -0.0708]`, $p_{\text{raw}} = 0.0001$) and lowered experiment cost on `diag_cost_asymmetric` (`3.55` vs. `4.30`), yet significantly **reduced** held-out accuracy (`40.37%` vs. `49.07%`, $\Delta = -8.70\text{ pp}$, `95% CI [-13.06, -4.54] pp`, $p_{\text{raw}} = 0.0001$) while consuming `2.8×` more prompt tokens (`1.95M` vs. `0.65M`).
- **Mechanism:** Asking an 8B model to enumerate `3–4` *explicitly competing* hypotheses in one structured JSON pass (`llm_exec_hyp`) yields `2×` higher functional diversity on $D_0$ (`68.9%` vs. `35.0%`) than drawing `K = 4` independent single-particle samples at `temp = 0.7`, which repeatedly sample the same modal hypothesis.

### 5.2 Exploratory Cross-Task Transfer Probe (`AP1-s42-relaxed`, Unmerged `PEFT BF16`, `diag_in_family` $N = 120$)

| Endpoint (`diag_in_family`, $N=120$) | Condition | Held-Out Acc | Brier (↓) | Mean EIG/Cost Regret (↓) | Init Distinct $\ge 2$ | Syntax Valid | Parse Valid | Replay Match |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3-8B` (Instruct, primary) | `llm_direct_no_exec_hyp` | `36.25%` | `0.5234` | `0.1137` | `0.0%` | — | `100.0%` | `100.0%` |
| `Qwen/Qwen3-8B` (Instruct, primary) | `llm_exec_hyp` | **`49.44%`** | **`0.1023`** | `0.2826` | **`70.0%`** | **`100.0%`** | `100.0%` | `100.0%` |
| `AP1-s42-relaxed` (PlayWorld RL, exploratory) | `llm_direct_no_exec_hyp` | `19.72%` | `0.1611` | `0.4353` | `0.0%` | — | `0.0%` | `100.0%` |
| `AP1-s42-relaxed` (PlayWorld RL, exploratory) | `llm_exec_hyp` | `29.72%` | `0.1533` | `0.2526` | `9.2%` | `38.8%` | `98.3%` | `100.0%` |

- **Interpretation:** `AP1-s42-relaxed` (trained on `Qwen3-8B-Base` exclusively for PlayWorld JSON action planning, `merge_adapter = False`) does **not** transfer zero-shot to Python executable-hypothesis synthesis (`syntax_valid = 38.8%`, `init_distinct = 9.2%`, `13` sandbox-blocked proposals, `-19.72 pp` below `Qwen3-8B` instruct). Nonetheless, even on this specialized base+LoRA checkpoint, executable-hypothesis scaffolding still significantly beat direct prediction by **`+10.00 pp`** (`29.72%` vs. `19.72%`, `95% CI [+5.00, +15.28] pp`, $p_{\text{raw}} = 0.0003$).

---

## 6. Compute Accounting, Independent Replay Verification, and Implications for `v3`

- **Compute & token ledger (`NVIDIA RTX PRO 6000 Blackwell 96GB`):** Total primary + dev-gate + transfer-probe inference ran in one continuous single-GPU session (`~4.8` total session GPU-h across pre-pilot gate verification, `240 × 3` primary LLM conditions, and `120 × 2` exploratory transfer-probe conditions; `1.13M` prompt / `0.38M` completion tokens for `llm_direct` + `llm_exec_hyp`, `1.95M` prompt / `0.30M` completion tokens for `llm_exec_hyp_smc`, `0.70M` prompt / `0.12M` completion tokens for `AP1-s42-relaxed`).
- **Independent CPU replay:** Every single logged episode across all `7` core conditions (`1,680` episodes) and `2` exploratory transfer-probe conditions (`240` episodes) was independently re-executed on a separate local CPU host against the authoritative hidden simulator and `SafeHypothesisSandbox`: **`1,920 / 1,920` (`100.0%`) exact bit-level match** (`0` mismatches, `0` sandbox escapes).
- **Concrete decision guidance for Protocol v3:**
  1. **Executable code scaffolding works on 8B models (`+14.63 pp` held-out accuracy, `4.9×` in-family and `2.8×` shift Brier reduction, `0%` overconfident shift errors)** — justifying executable transition hypotheses over free-text world modeling.
  2. **Off-the-shelf 8B instruct models are NOT ready for open-world discovery without dedicated post-training (`-50.93 pp` residual gap to exact Bayesian active SysID; `V3D-Q2` null):** The dominant bottleneck is **semantic hypothesis-family coverage and compositional rule revision**, not Python syntax.
  3. **PlayWorld v1 planning RL (`AP1-s42-relaxed`) does not substitute for world-model synthesis training:** Any future `V3-R` / `V3-F` unit must train explicitly on multi-hypothesis code synthesis, falsification-driven revision, and EIG-grounded active experiment design rather than relying on zero-shot transfer from action-planning RL.
