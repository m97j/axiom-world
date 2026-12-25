# Axiom-World: A Pre-Registered Study of Two-Stage Post-Training for Rule-Grounded Planning in a Verifiable Toy World

**Minjae Kim**
Technical Report **v1.3 (Protocol v1.4)** · `2026-12-15`
**DOI:** [10.5281/zenodo.25619727](https://doi.org/10.5281/zenodo.25619727) · **Code:** [github.com/m97j/axiom-world](https://github.com/m97j/axiom-world) · **Artifacts:** [HF Collection](https://huggingface.co/collections/m97j/axiom-world)

---

## Abstract

We present a pre-registered, single-GPU empirical study comparing a **two-stage post-training recipe** — general reasoning supervised fine-tuning (Phase 1: GSM8K + MATH-algebra) followed by task-specific fine-tuning (Phase 2) — against **direct task tuning** for rule-grounded planning in PlayWorld, a deterministically verifiable synthetic planning environment. All experimental arms, evaluation suites, champion-selection criteria, statistical tests, and stop rules were frozen prior to execution, with every deviation logged as a numbered amendment (`A-1`–`A-5`) and all run artifacts cryptographically pinned by SHA-256 lineage. Across five frozen evaluation suites ($5 \times 300$ episodes) and three final-stage training seeds, we establish four main findings. **(1) Two-stage transfer (RQ1):** The two-stage champion (`B4v2`) outperforms the direct-tuning control (`A2v2`) across all `15/15` suite×seed cells ($\Delta\text{pass}$ `+10.0` to `+22.3 pp`; paired permutation $p \le 0.0003$ per cell; Gate G6 PASS), while post-closure audit discloses an adapter-contract asymmetry (`modules_to_save` enabled on Track B but `null` on Track A) that confounds termination differences between routes. **(2) Adapter-contract termination mechanism:** Under attention/MLP-only LoRA on a base checkpoint, models suffered near-100% output truncation invisible to aggregate training loss; an attested bottom-up audit chain (`x09`–`x13`) isolated a rendering-brittle hidden-state workaround and verified robust recovery upon adding directly trainable `lm_head` and `embed_tokens` modules. **(3) Offline preference optimization (RQ2):** Verifier-mined DPO is approximately null on both routes despite higher mining yield on the champion, while the two-stage advantage survives DPO (`10/10` suite-metrics, $p \le 0.0002$). **(4) Verifier-rewarded GRPO regression (RQ3):** Online GRPO regressed the champion under both aggregate (`B6`) and pass-gated (`B6-R`) rewards; episode-level flip diagnostics (`x19`) show that reward gating rescued only the navigation suite (`+15/300` net flips, $p = 0.016$) while advantage starvation (`50–70%` zero-variance groups) and policy entropy collapse ($0.15 \to 0.008$) drove specialization on a narrow scenario pool.

> **Archival Edition Note (v1.3, Amendment A-5):**
> No v1 frozen episode, training run, adapter hash, numerical table, paired delta, p-value, bootstrap CI, or Gate G6 verdict is modified by this edition. Under Protocol Index Rule 3 ([`docs/protocols/README.md`](../../protocols/README.md)), v1.3 documents post-closure code audits clarifying three frozen suite axes (`eval_template_ood`, `eval_rule_ood`, `eval_adversarial`; `eval_comp_ood` remains genuine compositional OOD), discloses the Track-A `modules_to_save: null` asymmetry, confirms `B5`'s verified `B4v2` parent lineage, integrates the full v1 termination and GRPO post-mortem evidence into a single self-contained record, and places detailed revision history in [Appendix D](#appendix-d-revision-notes-and-document-history-v10v13).

---

## 1. Introduction

Post-training pipelines for task-specialized language-model agents face a concrete resource-allocation question: *under a fixed compute budget, should training first invest in general reasoning supervision before task adaptation, or tune directly on the target task?* Although staged post-training recipes are widely used in practice, controlled and seed-replicated comparisons on tasks with exact programmatic verification — and with equally rigorous reporting of negative results and engineering failures — remain scarce at single-GPU scale.

Protocol v1 of Axiom-World evaluates three pre-registered research questions on `Qwen3-8B-Base` using BF16/SDPA LoRA adapters on a single GPU (NVIDIA RTX PRO 6000 Blackwell, 95 GB VRAM):

- **RQ1 (Two-stage transfer):** At matched task-stage data, does two-stage post-training (general reasoning SFT $\to$ task SFT) outperform direct task tuning of the same base model across frozen planning suites?
- **RQ2 (Offline preference optimization):** Does verifier-mined Direct Preference Optimization (DPO) yield measurable gains on top of either route?
- **RQ3 (Verifier-rewarded online RL):** Does online Group Relative Policy Optimization (GRPO) with programmatic verifier rewards improve the two-stage champion further?

**Summary of answers and contributions.**
Our framing is deliberately *comparative*: it measures recipe deltas under matched small budgets rather than claiming absolute task mastery ([§7](#7-threats-to-validity-audit-incidents-and-scope-bounds)). Within this boundary, the study contributes:

1. **Seed-replicated recipe comparison with full confound disclosure ([§4](#4-rq1-two-stage-transfer-vs-direct-tuning)):** Two-stage SFT (`B4v2`) beats direct tuning (`A2v2`) across all `15/15` suite×seed cells (Gate G6 PASS), while post-closure audit ([Amendment A-5](../../protocols/v1/amendments.md)) transparently documents both narrowed suite interpretations and a Track-A adapter-contract confound.
2. **Attested mechanistic diagnosis of LoRA termination collapse ([§5](#5-mechanistic-case-study-chat-template-termination-under-lora), [Appendix A](#appendix-a-parameterization-and-softmax-margin-analysis-of-frozen-head-lora-termination)):** A bottom-up audit chain (`x09`–`x13`) traces near-100% generation truncation on a base model to a rendering-brittle hidden-state workaround under attention/MLP-only LoRA, complemented by a softmax-margin parameterization analysis in Appendix A.
3. **Controlled negative results on DPO and online GRPO ([§6](#6-rq2-and-rq3-offline-dpo-null-and-verifier-rewarded-grpo-regression)):** Offline DPO is $\approx$ null on both routes; online GRPO regresses the champion under two reward designs, with episode-level flip matrices (`x19`) isolating advantage starvation and entropy collapse rather than reward shape as the binding constraint.
4. **Cryptographically enforced experimental hygiene ([Appendices B–C](#appendix-b-runs-of-record-and-cryptographic-provenance)):** Frozen fingerprint-pinned suites, SHA-256 parent-adapter lineage, and mandatory prediction-identity audits (`x20`) caught stale-weight and plumbing incidents before publication.

---

## 2. Environment, Frozen Evaluation Suites, and Statistical Protocol

### 2.1 PlayWorld and Deterministic Verification

PlayWorld is a synthetic, rule-parameterized symbolic planning environment. Each episode specifies a grid-structured world (locations, edges, resources, rules such as movement energy costs, carrying capacity, and preconditions) together with a goal; the model must emit a structured JSON plan containing `actions` and `final_state`. A deterministic transition engine replays every predicted plan against the authoritative world rules through a four-stage verifier chain:

$$\text{schema/format gate} \;\longrightarrow\; \text{per-action legality} \;\longrightarrow\; \text{required-component satisfaction} \;\longrightarrow\; \text{goal achievement}.$$

The primary outcome `passed` $\in \{0, 1\}$ is strict; `score` $\in [0, 1]$ awards graded partial credit; every failing episode receives an exact deterministic reason code (e.g., `malformed_json`, `illegal_action`, `required_component_failed`).

**Observability and claim boundary.**
In PlayWorld v1, the complete world state is supplied in the prompt and each episode is scored from a single model output. PlayWorld v1 is therefore a *fully observable, open-loop* planning benchmark: the model never infers hidden state and never interacts across multiple turns. This design isolates post-training recipe comparisons from state-estimation confounds, and simultaneously bounds all v1 claims to plan generation rather than transition-model acquisition ([§7](#7-threats-to-validity-audit-incidents-and-scope-bounds), item 7).

### 2.2 Frozen Evaluation Suites (with v1.3 Code-Audited Axes)

Five evaluation suites of `300` episodes each (`1,500` total) were generated once at the scenario-family level (ruleset × world template × goal type) and frozen under manifest fingerprint `sha256:3cdcbc30c99e492c...`, which is hard-asserted at load time by every evaluation script. All evaluations use greedy decoding, a fixed chat template, and a fixed empty-think opener defined by the frozen protocol.

Post-closure code inspection of `scripts/data/v1/build_eval_suites.py`, `scripts/data/v1/build_training_data.py`, and `src/axiom_world/worlds/playworld/scenario.py` (Amendment A-5) established that three registered suite labels overstated the held-out axes implemented by the generator, while `eval_comp_ood` remains a genuine compositional-OOD test. Table 1 records both the registered v1.4 label and the exact implemented axis side by side.

**Table 1.** Frozen PlayWorld v1 evaluation suites (`300` episodes each; `freeze_fingerprint sha256:3cdcbc30...`). No episode, fingerprint, or recorded score changed in v1.3; the right column reflects the code-audited axes under Amendment A-5.

| Suite | Registered Label (v1.4) | Code-Audited Implemented Axis (v1.3, A-5) |
| :--- | :--- | :--- |
| `eval_id` | Held-out instances of training families | In-distribution (`movement`, `collection`, `deposit`; 3 training families). |
| `eval_template_ood` | Unseen world templates, seen rules | Additional in-distribution draws from the same `_grid_world` generator (size 6), prompt template, and primitives as `eval_id` / `train-fam0–1` (distinct RNG seed and family ID). |
| `eval_comp_ood` | Unseen compositions of seen rule primitives | **Genuine compositional OOD** (`movement`, `collection`, `capacity`, `deposit`); no training family combines `capacity` and `deposit`. |
| `eval_rule_ood` | $\ge 1$ unseen rule primitive | Second compositional-OOD draw: `energy_budget` already appears in `train-fam3` and is inert in the generator and engine; active mechanics match `eval_comp_ood`. |
| `eval_adversarial` | Hand-written traps and reward-hacking bait | Resource-free `reach_location` navigation (`collection` omitted $\Rightarrow$ `resources=[]`); contains no hand-written traps or rejection-style scoring. |

Because the four collect-and-deposit suites require complete multi-step plans where errors compound across steps whereas `eval_adversarial` omits resources and reduces to shorter navigation trajectories, absolute pass rates are comparable only *within* a suite across models, not across suites.

### 2.3 Statistical Analysis Plan

Every model-to-model comparison is paired at the exact episode level ($n = 300$ per suite) using `10,000`-resample paired bootstrap `95%` confidence intervals and two-sided paired sign-flip permutation tests (`10,000` iterations). Headline comparisons were pre-registered with Holm–Bonferroni family-wise control, with the final family narrowed under Amendment A-3/A-4 ([§7](#7-threats-to-validity-audit-incidents-and-scope-bounds)). Gate **G6** required strict per-suite sign consistency of the champion-versus-control pass-rate delta across all three training seeds `{42, 43, 44}`.

---

## 3. Experimental Arms, Data, and Adapter Contract

**Base model and adapter contract.**
All trained arms start from `Qwen/Qwen3-8B-Base` (pinned revision `49e3418f...`) using LoRA adapters over attention and MLP projections. Following the Phase-1 termination audit ([§5](#5-mechanistic-case-study-chat-template-termination-under-lora), Amendment A-1), Track B (`B1v2` $\to$ `B4v2` $\to$ `B5`/`B6`/`B6-R`) used the *v2 adapter contract* (`modules_to_save = [lm_head, embed_tokens]`, yielding `506` saved adapter tensors). Post-closure audit of the as-run notebooks (`notebooks/protocol_v1/aw_07_b4.ipynb` cell 14) and `configs/protocols/v1/a1_playworld_sft.yaml` revealed that Track A (`A1v2` $\to$ `A2v2`) trained without `modules_to_save` (`modules_to_save: null`, `504` LoRA tensors; Amendment A-5). This asymmetry is carried explicitly through all cross-track interpretations (§4, §5, §7).

**Phase-1 and Phase-2 datasets.**
Phase 1 (`P1`) uses a pre-registered weighted mixture of public math-reasoning corpora with dataset-derived gold answers only (no synthetic LLM labels): GSM8K (`openai/gsm8k`, weight `0.6`) and MATH-algebra (`EleutherAI/hendrycks_math`, weight `0.4`), totaling `8,000` prompt-deduplicated training records plus a frozen `500`-record held-out retention suite enforced as a Stage-1 hard constraint. Phase 1 is intentionally small and math-centric — a controlled transfer intervention rather than a frontier general-capability recipe. Phase 2 uses `2,000` oracle-derived PlayWorld SFT episodes (`sha256:54fcb1d3...`) and verifier-mined preference pairs (`sha256:5856b5c5...`), all frozen on Hugging Face and fetched via SHA-verified scripts.

**Table 2.** Protocol v1.4 experimental arms, recipes, adapter tensor contracts, and experimental roles. "v2" denotes arms re-trained after fixing non-deterministic oracle tie-breaking in the SFT builder (sensitivity check confirmed `A1v2` $\approx$ `A1v1`, all n.s.).

| Arm | Training Recipe | Adapter Contract | Protocol Role |
| :--- | :--- | :--- | :--- |
| **C1** | Qwen3-8B-Instruct (0-shot) | Off-the-shelf | Format/planning baseline |
| **C2** | Qwen3-8B-Instruct (3-shot) | Off-the-shelf | Prompted reference |
| **A1v2** | Base $\to$ PlayWorld SFT | `null` (`504` tensors) | Direct route, stage 1 |
| **A2v2** | `A1v2` $\to$ PlayWorld DPO | `null` (`504` tensors) | **Direct-route control (Track A)** |
| **B1v2 (=P1)** | Base $\to$ GSM8K/MATH SFT | `lm_head, embed` (`506`) | Two-stage route, Phase 1 |
| **B4v2** | `P1` $\to$ PlayWorld SFT | `lm_head, embed` (`506`) | **Two-stage champion (Track B)** |
| **B5** | `B4v2` $\to$ PlayWorld DPO | `lm_head, embed` (`506`) | RQ2 test on champion |
| **B6 / B6-R** | `B4v2` $\to$ GRPO (aggregate / pass-gated) | `lm_head, embed` (`506`) | RQ3 online RL tests |

---

## 4. RQ1: Two-Stage Transfer vs. Direct Tuning

### 4.1 Three-Seed Confirmation (Gate G6)

To verify that the headline contrast was not a single-seed artifact, final-stage training of `B4v2` and `A2v2` was replicated across seeds `{42, 43, 44}` on identical SHA-pinned parents (`P1`: `b1-general-sft-v2-s42-e6e83b`; `A1v2`: `a1v2-playworld-sft-s42-269d0e`) and identical frozen data artifacts (full closure note: [`docs/experiments/v1/g6_seed_closure.md`](../../experiments/v1/g6_seed_closure.md)). Table 3 summarizes the three-seed results.

**Table 3.** Gate G6 three-seed confirmation on the frozen PlayWorld v1 suites (greedy decoding, $n = 300$ per suite per seed). Pass rates are mean $\pm$ sd over training seeds `{42, 43, 44}`; all `15/15` suite×seed paired deltas are positive and statistically significant.

| Suite | B4v2 (Two-Stage) | A2v2 (Direct) | Paired $\Delta$ (`s42 / s43 / s44`) | $p$ (perm., per seed) |
| :--- | :---: | :---: | :---: | :---: |
| `eval_id` | **.393 ± .013** | .186 ± .002 | +.207 / +.223 / +.193 | $\le .0001$ |
| `eval_template_ood` | **.349 ± .005** | .207 ± .003 | +.140 / +.150 / +.137 | $\le .0001$ |
| `eval_comp_ood` | **.329 ± .022** | .139 ± .004 | +.160 / +.203 / +.207 | $\le .0001$ |
| `eval_rule_ood` | **.302 ± .005** | .192 ± .005 | +.100 / +.117 / +.113 | $\le .0003$ |
| `eval_adversarial` | **.851 ± .002** | .651 ± .011 | +.210 / +.203 / +.187 | $\le .0001$ |

**Gate G6 verdict: PASS (`15/15` positive, all $p \le 0.0003$).**
Mean-score deltas mirror pass-rate deltas across all suites (`eval_id` `+.133` to `+.147`; `eval_adversarial` `+.185` to `+.207`; all $p = 0.0001$, with paired-bootstrap `95%` CIs excluding zero everywhere). The smallest per-suite delta across any seed (`+10.0 pp` on `eval_rule_ood` `s42`) is roughly five times larger than the maximum seed standard deviation (`0.022`).

### 4.2 Seed Stability, Error Taxonomy, and Confound Boundary

Direct paired tests comparing reseeded `B4v2` checkpoints (`s43`, `s44`) against the `s42` run of record show zero regressions across all five suites: `18` of `20` suite-metric comparisons are non-significant ($|\Delta\text{pass}| \le .013$, $p \ge .52$), and the only two deviations are slight gains on `eval_comp_ood` (`s43` `+.037`, perm. $p = .063$ / bootstrap CI excluding `0`; `s44` `+.040`, $p = .041$).

Error taxonomies clarify how the two tracks fail. `B4v2`'s errors are almost exclusively semantic (`required_component_failed`; format-gate failures $\approx 0$; `0` truncated outputs), whereas `A2v2` retains both a format-fragility tail (e.g., at `s43`: `57` malformed-JSON failures on `eval_adversarial` and `55` on `eval_rule_ood`) and pervasive output truncation ($\sim 1{,}490/1{,}500$ episodes reaching the token cap with degenerate post-JSON continuations). Across evaluated suites, `B4v2` also exhibits higher legal-action rates ($\approx .69\text{--}.77$ vs. $.66\text{--}.72$), consistent with stronger procedural planning competence. However, because Track B carried `modules_to_save = [lm_head, embed_tokens]` whereas Track A trained with `modules_to_save: null` (Amendment A-5), the clean-termination difference between routes is directly confounded with the adapter-contract asymmetry and cannot be attributed solely to Phase-1 data volume (§5, §7 item 8).

### 4.3 Off-the-Shelf Reference Baselines

Table 4 places the trained endpoints alongside zero-shot (`C1`) and three-shot (`C2`) `Qwen3-8B-Instruct` references at seed `42`.

**Table 4.** Seed-42 pass rates comparing off-the-shelf instruct references (`C1`, `C2`) against direct task SFT (`A1v2`) and the two-stage champion (`B4v2`).

| Suite | C1 (0-shot) | C2 (3-shot) | A1v2 (Task SFT) | B4v2 (Two-Stage) |
| :--- | :---: | :---: | :---: | :---: |
| `eval_id` | .000 | .227 | .167 | **.393** |
| `eval_template_ood` | .000 | .200 | .190 | **.350** |
| `eval_comp_ood` | .000 | .137 | .137 | **.303** |
| `eval_rule_ood` | .000 | .137 | .183 | **.297** |
| `eval_adversarial` | .323 | **.907** | .590 | .853 |

`C1` fails almost completely at the format gate ($\sim 96\%$ malformed JSON on the four collect-and-deposit suites). Three-shot prompting (`C2`) recovers JSON formatting enough to reveal a weak multi-step planner (`eval_id` `.227`, `eval_comp_ood` `.137`) while achieving the highest pass rate on `eval_adversarial` (`.907`), which under the v1.3 suite audit consists of shorter resource-free `reach_location` navigation rather than hand-written rejection traps. This reinforces why `eval_adversarial` cannot be read as a general multi-step planning proxy.

---

## 5. Mechanistic Case Study: Chat-Template Termination under LoRA

A mid-campaign engineering failure in Phase 1 (`aw_05`) produced one of Protocol v1's most generalizable findings for fine-tuning base checkpoints with LoRA (standalone engineering note: [`docs/experiments/v1/adapter_contract_termination.md`](../../experiments/v1/adapter_contract_termination.md)). Rather than merely patching the configuration, we executed a four-stage bottom-up diagnostic chain (`x10`–`x13`) that both localized the failure mechanism and established permanent weight-attestation infrastructure for the project.

### 5.1 Symptom Invisible to Aggregate Training Loss

Early Phase-1 SFT adapters trained with the standard attention/MLP LoRA target set (`q/k/v/o_proj`, `gate/up/down_proj`; `504` tensors) converged smoothly on aggregate cross-entropy loss, yet suffered catastrophic generation-side failure on PlayWorld transfer probes: `B1-probe` (`fd3d91`) truncated on **`1,500 / 1,500`** episodes (`10–65` malformed-JSON failures per suite; `eval_id` pass `.133`), and `B2-probe` (`0276f7`) truncated on **`1,499 / 1,500`** episodes (`119–216` malformed-JSON failures per suite; `eval_id` pass `.070`). Nearly every response ran to the `1,024`-token generation cap because the model failed to emit the ChatML terminal token `<|im_end|>` (token ID `151645`).

### 5.2 Bottom-Up Audit Chain and Measurement Attestation

1. **Stop-logit probe anomaly (`x10`):** Teacher-forcing gold contexts to the terminal position showed the base model placing $p(\texttt{<|im\_end|>}) = 0.0$ (rank `90k–141k`, probability mass on `\n`, `####`, `<|endoftext|>`). Strikingly, the first `x10` run returned *byte-identical* garbage-token distributions for independently trained `B1` and `B2` ($p(\texttt{<|im\_end|>}) \approx 3 \times 10^{-4}$), immediately flagging the measurement path itself as suspect.
2. **Weight-level integrity check (`x11`):** Hashing safetensors files and pairwise tensor deltas proved that `B1` (`a67e274c...`) and `B2` (`f4d158dd...`) differed on all `504/504` tensors ($\max |\Delta| = 0.038$) and confirmed that neither `lm_head` nor `embed_tokens` was trainable. A live forward diff reproduced abnormally flat output entropy (`8.0` vs. `3.7` nats base), isolating a corrupted loading/session state in `x10`.
3. **Weight-attested probing (`x12`):** Re-running the probe while attesting disk SHA, live-LoRA SHA, and outputs resolved the identical-logits artifact (`B1` live `2999b9c4...`, `B2` live `b58df856...`). Under attested loading, both pre-fix adapters still placed only $p \approx 10^{-4}\text{--}10^{-6}$ on `<|im_end|>` under the probe rendering (`B1` rank `45–178`; `B2` rank `332–11,195`).
4. **Trained-rendering token-level NLL (`x13`):** Measuring next-token NLL on the exact training rendering under attested loading separated base deficits from rendering brittleness (Table 5).

**Table 5.** Attested bottom-up termination audit (`x13` token-level NLL and downstream PlayWorld generation probes) before and after widening the adapter contract to `modules_to_save = [lm_head, embed_tokens]`.

| Checkpoint / Contract | Content NLL | $p(\texttt{<\|im\_end\|>})$ | Terminal NLL | Stop Rank | PW Truncations |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base (`Qwen3-8B-Base`) | 1.261 | 0.000 | 21.630 | 90k–127k | — |
| Pre-fix `B1` (`b08a2c`, 504) | 0.170 | 0.922† | 0.082 | 1 | 1,500 / 1,500 |
| Pre-fix `B2` reh. (`10ecce`, 504) | 0.338 | 0.119 | 3.440 | 2–17 | 1,499 / 1,500 |
| Post-fix `B1v2` (`e6e83b`, 506) | — | **0.922** | **0.080** | **1** | **0 / 1,500** |
| Post-fix `B2v2` (`9293e7`, 506) | — | **0.918** | **0.086** | **1** | **0 / 1,500** |

<sub>† Under `x13`'s exact training rendering, pre-fix `B1` reached $p = 0.922$, yet the identical attested adapter collapsed to $p \approx 3 \times 10^{-4}$ (rank `45–178`) under `x12`'s probe rendering. Post-fix Phase-1 held-out retention accuracies reached `.844` (`B1v2`, `4/500` truncations) and `.834` (`B2v2`, `13/500` truncations); post-fix PlayWorld probe evaluations (`a7a47a`, `cd89fd`) recorded `0` truncations and `0` runaways.</sub>

### 5.3 Diagnosis, Fix, and Empirical Scope Boundary

Table 5 rules out a naive impossibility claim: pre-fix `B1` *did* reach rank-1 stop probability ($p = 0.922$) on its exact training rendering through hidden-state adaptation alone, proving that attention/MLP-only LoRA is not mathematically incapable of driving `<|im_end|>`. Rather, leaving the output/embedding vocabulary geometry frozen forced an indirect, rendering-sensitive hidden-state workaround that degraded sharply under slight rendering shifts (`x12`: $0.922 \to 3 \times 10^{-4}$), under the rehearsal data mix (`B2`: $0.922 \to 0.119$), and during free-running PlayWorld generation (`1,500/1,500` truncations).

Making `lm_head` and `embed_tokens` directly trainable alongside LoRA (`modules_to_save: [lm_head, embed_tokens]`; both included because the base model ties word embeddings) provided a direct parameter path into output-vocabulary geometry (formalized in [Appendix A](#appendix-a-parameterization-and-softmax-margin-analysis-of-frozen-head-lora-termination)). On Track B, rehearsal stop probability recovered immediately ($0.119 \to 0.918$, terminal NLL $3.440 \to 0.086$), PlayWorld probe truncations dropped from `100%` to `0/1,500`, and the champion lineage (`B4v2` across seeds `{42, 43, 44}`) maintained $\approx 0$ truncations. As disclosed under Amendment A-5, Track A (`A1v2`/`A2v2`) was later found to have retained `modules_to_save: null`, which directly explains why `A2v2` retained its $\sim 1{,}490/1{,}500$ truncation tail.

---

## 6. RQ2 and RQ3: Offline DPO (Null) and Verifier-Rewarded GRPO (Regression)

### 6.1 RQ2: Offline Preference Optimization Is Approximately Null

Verifier-mined preference pairs were constructed on both routes and used for offline DPO (`B4v2` $\to$ `B5`; `A1v2` $\to$ `A2v2`). Table 6 reports seed-42 pass rates and paired permutation tests across all five frozen suites.

**Table 6.** RQ2 offline DPO comparison at seed 42 ($n = 300$ per suite, paired permutation $p$-values). Preference optimization yields no construction-suite gain on either route while the two-stage advantage fully survives (`B5` $\gg$ `A2v2`, `10/10` suite-metrics).

| Suite | B4v2 | B5 (`B4v2→DPO`) | $\Delta$ `B5−B4v2` ($p$) | A2v2 | $\Delta$ `B5−A2v2` ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `eval_id` | .393 | .380 | −.013 (.59) | .187 | **+.193 (.0001)** |
| `eval_template_ood` | .350 | .337 | −.013 (.64) | .210 | **+.127 (.0001)** |
| `eval_comp_ood` | .303 | .293 | −.010 (.71) | .143 | **+.150 (.0001)** |
| `eval_rule_ood` | .297 | .307 | +.010 (.73) | .197 | **+.110 (.0002)** |
| `eval_adversarial` | .853 | .817 | **−.037 (.047)** | .643 | **+.173 (.0001)** |

On the champion (`B4v2` $\to$ `B5`), no collect-and-deposit suite moves significantly ($|\Delta| \le .013$, all $p \ge .59$), and the sole significant change is a small decrease on `eval_adversarial` (`−.037`, $p = .047$). On the direct route (`A1v2` $\to$ `A2v2`), no suite reaches significance ($|\Delta\text{pass}| \le .017$, all $p \ge .36$). Crucially, verifier-mined pair yield was *higher* on the champion (`.675` vs. `.447`), ruling out pair scarcity as the cause of the null effect. The pre-registered two-stage contrast survives DPO intact on `10/10` suite-metrics ($p \le .0002$; mean-score deltas `+.123` to `+.212`). Because a random-pair control for an approximately null effect is uninformative, `E-RANDPAIR` was formally descoped under Amendment A-3.

### 6.2 RQ3: Verifier-Rewarded GRPO Regresses Across Two Reward Designs

We tested two controlled GRPO variants starting from the exact same `B4v2` parent (seed `42`, `2,000` steps, identical scenario pools, HF `generate` rollouts, differing only in `reward_mode`): `B6` with aggregate graded reward (`verifier_reward_hybrid`), and `B6-R` with a pass-gated reward ($\text{pass} \mapsto 0.5 + 0.5\cdot\text{score}$; $\text{fail} \mapsto 0.1\cdot\text{score}$; closure record: [`docs/experiments/v1/b6_grpo_closure.md`](../../experiments/v1/b6_grpo_closure.md)). Tables 7 and 8 present the audited evaluation outcomes (`8791aa`) and the single-variable reward-gating contrast.

**Table 7.** RQ3 online GRPO outcomes at seed 42 ($n = 300$ per suite, `10,000`-resample paired permutation and bootstrap `95%` CIs for audited `B6-R` `8791aa` vs. `B4v2`). Both GRPO variants regress the champion.

| Suite | B4v2 (`pass / sc.`) | B6 `pass` ($\Delta$, $p$) | B6-R (`pass / sc.`) | $\Delta$ `B6-R−B4v2` `[95% CI]` | $p$ (`B6-R`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `eval_id` | .393 / .593 | .253 (**−.140**, .0002) | .233 / .530 | **−.160** `[−.227, −.090]` | .0001 |
| `eval_template_ood` | .350 / .559 | .210 (**−.140**, .0001) | .213 / .518 | **−.137** `[−.203, −.070]` | .0001 |
| `eval_comp_ood` | .303 / .546 | .217 (**−.087**, .024) | .233 / .533 | −.070 `[−.140, .000]` | .055 |
| `eval_rule_ood` | .297 / .513 | .260 (−.037, .35) | .240 / .513 | −.057 `[−.123, +.010]` | .114 |
| `eval_adversarial` | .853 / .951 | .750 (**−.103**, .0001) | .800 / .929 | **−.053** `[−.100, −.007]` | .032 |

**Table 8.** Single-variable pass-gating contrast (`B6-R` minus `B6`) and episode-level flip audit (`x19`). Pass-gating rescues only `eval_adversarial` and leaves collect-and-deposit regressions unchanged.

| Suite | Pass $\Delta$ (`B6-R − B6`) | $p$ (perm.) | `x19` Net Episode Flips |
| :--- | :---: | :---: | :--- |
| `eval_adversarial` | **+.050** | **.016** | **+15 / 300** (25 fail$\to$pass, 10 pass$\to$fail) |
| `eval_comp_ood` | +.017 | .491 | within $\pm 6$ (noise) |
| `eval_template_ood` | +.003 | 1.000 | within $\pm 6$ (noise) |
| `eval_id` | −.020 | .291 | within $\pm 6$ (noise) |
| `eval_rule_ood` | −.020 | .309 | within $\pm 6$ (noise) |

The audited `B6-R` run of record (`8791aa`) passed the `x09jr` trace check (`1,500` unique rows, truncation rate `0.0007`, `0` empty predictions) and also regressed mean graded score significantly on `eval_id` (`−.063`, $p = .013$) and `eval_adversarial` (`−.022`, $p = .031$). Aggregate-reward `B6` likewise trailed offline-DPO `B5` significantly on ID, template, and adversarial suites (e.g., `eval_id` `−.127`, $p = .0008$).

### 6.3 Mechanistic Post-Mortem: Advantage Starvation and Entropy Collapse

Three lines of telemetry and trace evidence isolate why online GRPO failed despite healthy optimization dynamics (training reward climbed $0.002 \to 0.5\text{--}0.7$, clipped ratio $\to 0$, completion length stable at $\sim 90$ tokens):

1. **Partial-credit reward hacking under `B6` (repaired locally by `B6-R`):** Under aggregate scoring, `40–50%` of failing `eval_adversarial` episodes scored $> 0.8$ — the policy harvested high partial credit without strictly passing. Switching to pass-gated rewards (`B6-R`) produced a significant `+5.0 pp` recovery exclusively on `eval_adversarial` (`+15/300` net flips, $p = .016$; Table 8), while leaving all four collect-and-deposit suites unchanged within $\pm 6$ net flips. A residual near-miss cluster persists under `B6-R` (`6/10` adversarial pass$\to$fail episodes in $[0.8, 1.0)$) but is reward-gated to $\le 0.1\cdot\text{score}$ during training.
2. **Specialization via required-component drop:** Notably, `B6-R`'s mean graded scores stayed close to `B4v2` (`eval_rule_ood` identical at `.513`; legal-action rates higher than `B4v2` at `.77–.99`), yet `100%` of parent-pass $\to$ `B6-R`-fail regressions across all suites failed with `required_component_failed` (bimodal score clusters in $[0.2, 0.4)$ and $[0.8, 1.0)$, with positive length deltas `+23` to `+36` characters ruling out style-shortening).
3. **Binding constraint — advantage starvation and entropy collapse:** During the second half of training, `frac_reward_zero_std` rose to `50–70%` (zero-gradient prompt groups causing frequent `grad_norm = 0` steps), while policy entropy collapsed by nearly $20\times$ ($0.15 \to 0.008$ nats/token). Late updates were driven by a shrinking minority of prompts, over-specializing the policy to the narrow training pool and eroding held-out coverage.

Consequently, the GRPO arm was closed with `B4v2` retained as champion (Amendment A-2). Because advantage-estimator swaps such as RLOO share the same group-relative zero-variance structure, `E-RLOO` was formally descoped (Amendment A-3). Rescuing online RL requires data-side diversity/curriculum and explicit regularization (KL-to-parent, entropy control, SFT replay), all outside Protocol v1 scope and carried forward as pre-registered guardrails in Protocol v2 ([§8](#8-conclusions-and-research-program-outlook)).

---

## 7. Threats to Validity, Audit Incidents, and Scope Bounds

1. **Comparative, not absolute, claims.** Champion pass rates remain modest on the four collect-and-deposit suites (`.30–.39` at 8B/LoRA/`2k`-episode scale). Protocol v1 gates (G1–G6) test comparative recipe deltas under matched small budgets, never absolute task mastery.
2. **Scale and domain scope.** All runs use a single 8B base model, LoRA adapters, one synthetic world, and `300` episodes per suite; external transfer to real-world agent benchmarks is untested here.
3. **Reseeding scope and descoped ablations.** Gate G6 replicated final-stage training of `B4v2` and `A2v2` only; upstream stages (`P1`, `A1v2`, pair mining) and `B5`/`B6`/`C` rows are single-seed. Pre-registered ablations (`E-RLOO`, `E-RANDPAIR`, `E-QLORA`, `E-ATTN`, `E-RULE`, LogosP breadth) were withdrawn under Amendments A-3/A-4 and are recorded explicitly as *not run*.
4. **Documented infrastructure incidents (zero effect on final numbers).**
   - *Stale hub weights (`B6-R`):* Early evaluation `f1854f` scored stale weights, caught immediately by `x20` (`1.0` prediction-identical rate with `B6`) and excluded; the audited run of record is `8791aa`.
   - *Missing baseline fetch (Gate G6):* An interim `x21` aggregation consumed an unmaterialized `b4v2-s42` summary, producing a spurious FAIL; the final record enforces hard-gated per-entry adapter and freeze-fingerprint assertions.
   - *Stability baseline binding:* Two champion-stability analyses initially bound an incorrect baseline and were re-run against verified `s42` evaluation `7308ee`.
5. **Dataset non-determinism (remediated).** Early oracle tie-breaking was non-deterministic; the dataset was frozen once and affected arms were re-trained as "v2" (`A1v2` $\approx$ `A1v1`, all n.s.).
6. **Evaluation suite axes vs. registered labels (Amendment A-5).** As detailed in Table 1, `eval_template_ood` is an additional ID draw, `eval_rule_ood` is a second compositional-OOD draw (inert `energy_budget`), and `eval_adversarial` is resource-free `reach_location` navigation without hand-written traps. Only `eval_comp_ood` (and by mechanics `eval_rule_ood`) tests genuine compositional OOD; Protocol §6 criteria citing `eval_adversarial` or `eval_rule_ood` must be read with this narrowing.
7. **Open-loop, fully observable claim bound.** Because every episode supplies the full world state in one prompt and scores a single plan, v1 establishes recipe transfer for *plan generation*, not acquisition of a *transition model*. Distinguishing the two requires partial observability and closed-loop counterfactual intervention.
8. **Track-A adapter contract asymmetry (Amendment A-5).** Track B carried `modules_to_save = [lm_head, embed_tokens]` (`506` tensors) whereas Track A (`A1v2` $\to$ `A2v2`) trained with `modules_to_save: null` (`504` tensors). Thus `A2v2`'s $\sim 1{,}490/1{,}500$ truncation tail is directly confounded with this contract difference. Within-Track-B comparisons (`B5` vs. `B4v2`; `B6`/`B6-R` vs. `B4v2`) are unaffected because all Track-B arms share the `506`-tensor contract.

---

## 8. Conclusions and Research Program Outlook

**Protocol v1 conclusions.**
Under frozen, deterministically verified planning evaluation at single-GPU LoRA scale:

1. General-reasoning SFT before task SFT (`B4v2`) delivers large, seed-robust gains over direct tuning (`A2v2`) across all `15/15` suite×seed cells, with the termination component explicitly bounded by the Track-A `modules_to_save` confound.
2. Attention/MLP-only LoRA on a base checkpoint exhibits rendering-brittle chat-template termination; widening `modules_to_save` to include `lm_head` and `embed_tokens` restores robust stop behavior across training mixtures.
3. Offline DPO is approximately null on both routes despite high verifier-mined pair yield, while unregularized verifier-rewarded GRPO regresses the champion via advantage starvation and entropy collapse — a failure that reward gating alone relocates rather than resolves.

**Forward program outlook (Protocol v2 and beyond).**
To separate causal axes that Protocol v1 intentionally held fixed, the forward research roadmap ([`docs/roadmap.md`](../../roadmap.md), [`docs/protocols/README.md`](../../protocols/README.md)) organizes Protocol v2 into four attributable subtracks followed by a candidate v3 representation phase (Table 9). Shared simulator, verifier, and lineage machinery may be reused across tracks, while scientific interventions, frozen evaluation suites, and historical baselines remain strictly separated by dated pre-registrations and amendments. In particular, the v1 GRPO diagnostics directly motivate pre-registered zero-variance and entropy abort guardrails in downstream online-RL tracks, and multi-GPU execution is introduced only where genuine rollout/interaction workload scaling demands it rather than through artificial model-size inflation.

**Table 9.** Forward Axiom-World research program as synchronized at Technical Report v1.3 (`2026-12-15`; full specifications maintained in [`docs/roadmap.md`](../../roadmap.md)).

| Track | Status at v1.3 (`2026-12-15`) | Primary Controlled Scientific Axis |
| :--- | :--- | :--- |
| **v2-CLB** | Protocol frozen (`2026-08-30`); Cycle 1 in progress | Partial observability, explicit belief maintenance, closed-loop counterfactual transition error, and calibrated uncertainty from frozen v1 parents (`B4v2`, `A2v2`). |
| **v2-AP** | Planned; first unit planned, not protocolized | General capability and task post-training scaling (starting with regularized verifier-grounded online RL on PlayWorld v1) with the world held fixed. |
| **v2-IT** | Planned; first unit to be registered | Decision-time computation (sequential Monte Carlo and matched search over partial plans on PlayWorld v1) with model weights and world held fixed. |
| **v2-WE** | Planned; not protocolized | World-complexity scaling (horizon, state space, dynamics) with agent capability held fixed across primary comparisons. |
| **v3** | Candidate / later; diagnostic planned | Executable world representations (*world-models-as-code*) and discriminating hypothesis-testing interventions evaluated against deterministic simulators. |

---

## References

1. K. Cobbe et al. "Training Verifiers to Solve Math Word Problems." arXiv:2110.14168, 2021. (GSM8K)
2. D. Hendrycks et al. "Measuring Mathematical Problem Solving with the MATH Dataset." arXiv:2103.03874, 2021.
3. E. J. Hu et al. "LoRA: Low-Rank Adaptation of Large Language Models." arXiv:2106.09685, 2021.
4. R. Rafailov et al. "Direct Preference Optimization: Your Language Model is Secretly a Reward Model." arXiv:2305.18290, 2023.
5. Z. Shao et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." arXiv:2402.03300, 2024. (GRPO)
6. Qwen Team. "Qwen3 Technical Report." arXiv:2505.09388, 2025.
7. L. von Werra et al. "TRL: Transformer Reinforcement Learning." [github.com/huggingface/trl](https://github.com/huggingface/trl), 2020–.
8. S. Mangrulkar et al. "PEFT: Parameter-Efficient Fine-Tuning." [github.com/huggingface/peft](https://github.com/huggingface/peft), 2022–.
9. Y. Zhao et al. "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel." arXiv:2304.11277, 2023.
10. S. Rajbhandari et al. "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models." arXiv:1910.02054, 2019.

---

## Appendix A. Parameterization and Softmax-Margin Analysis of Frozen-Head LoRA Termination

This appendix formalizes the *empirical capacity and parameterization argument* underlying [§5](#5-mechanistic-case-study-chat-template-termination-under-lora) (originally maintained in [`docs/experiments/v1/adapter_contract_termination.md`](../../experiments/v1/adapter_contract_termination.md)). It explains why attention/MLP-only LoRA provides an indirect, rendering-sensitive path for learning terminal control-token emission; it is explicitly **not** a formal impossibility proof.

### A.1 Hidden-State-Only Perturbation and Pairwise Margins

Let $h(x) \in \mathbb{R}^d$ denote the final hidden state at a terminal position and $E \in \mathbb{R}^{V \times d}$ the output projection matrix with vocabulary rows $e_v \in \mathbb{R}^d$. The logit for token $v$ is $z_v = e_v^\top h$, and for the ChatML stop token $s = \texttt{<|im\_end|>}$, $z_s = e_s^\top h$. Under attention/MLP-only LoRA, $e_s$ is outside the directly trainable adapter path, so adaptation acts exclusively through a hidden-state perturbation $h' = h + \Delta h$:

$$\Delta z_s = e_s^\top \Delta h = \|e_s\|\,\|\Delta h\|\cos\theta, \qquad |\Delta z_s| \le \|e_s\|\,\|\Delta h\|.$$

This Cauchy–Schwarz bound does not imply that a large $\Delta z_s$ is impossible; it makes explicit that all change in $z_s$ must be routed through $\Delta h$. Because generation depends on the full softmax over the vocabulary, define the pairwise margin between $s$ and a competing token $v$ as $m_{s,v} = z_s - z_v = (e_s - e_v)^\top h$. After adaptation,

$$\Delta m_{s,v} = (e_s - e_v)^\top \Delta h.$$

Raising terminal stop probability therefore requires shifting $\Delta h$ favorably against all high-mass competing vocabulary rows $e_v$ at terminal positions, while simultaneously remaining behavior-preserving at non-terminal content positions:

$$\Delta h(x) \approx \begin{cases} \text{content-preserving}, & \text{if } x \text{ is non-terminal}, \\ \text{stop-margin-increasing against active competitors}, & \text{if } x \text{ is terminal}. \end{cases}$$

### A.2 Interpreting Terminal NLL and Direct Output-Module Trainability

For target stop token $s$, the terminal negative log-likelihood is

$$L_s = -\log p(s \mid x) = \log \sum_{j=1}^{V} e^{z_j} - z_s = \log\!\left(1 + \sum_{v \ne s} e^{z_v - z_s}\right).$$

Thus the attested `x13` shift from $L_s = 21.63$ (base) to $L_s = 0.082$ ($e^{-0.082} \approx 0.92$, pre-fix `B1`) measures a dramatic improvement in softmax-relative margin rather than an isolated `21.5`-unit shift of $z_s$ alone. Because pre-fix `B1` achieved $p = 0.922$ on the exact training rendering yet collapsed to $p \approx 3 \times 10^{-4}$ under `x12`'s probe rendering — and `B2` dropped to $p = 0.119$ under the rehearsal mixture — the hidden-state-only solution was empirically brittle to rendering and distribution shifts.

When output and embedding modules are made directly trainable (`modules_to_save: [lm_head, embed_tokens]`), the stop-token row itself updates as $e_s' = e_s + \Delta e_s$, introducing a direct optimization path $\Delta z_s = \Delta e_s^\top h$ (even at fixed $h$) alongside upstream low-rank representation updates. In practice, this makes the entire tied output/embedding modules trainable rather than moving a single row in isolation, and coincided with immediate recovery of rehearsal stop probability ($0.119 \to 0.918$, $L_s: 3.440 \to 0.086$) and PlayWorld generation termination (`100%` $\to$ `0%` truncation).

### A.3 Claim-Strength Boundary

The recorded measurements support the claim that attention/MLP-only LoRA produced a rendering- and distribution-brittle workaround for `<|im_end|>` termination, whereas direct output/embedding trainability restored robust termination. They do *not* establish that attention/MLP-only LoRA is mathematically incapable of robust termination, that control-token rows are universally undertrained across base models, or that the fix acts solely by shifting a single vocabulary vector.

---

## Appendix B. Runs of Record and Cryptographic Provenance

**Table B1.** Protocol v1.4 runs of record, adapter SHA-256 digests, and frozen data fingerprints.

| Artifact | Run Identifier / Cryptographic Pin |
| :--- | :--- |
| Champion training (`B4v2`) | `20260814-023603-b4v2-playworld-sft-from-p1-s42-c56ed2` (repo `m97j/aw-runs-b4`); adapter `sha256:d4fcacdd...` |
| Champion eval (`s42`) | `20260814-032546-eval-playworld-s42-7308ee` |
| Control training (`A2v2`) | `20260814-114257-a2v2-playworld-dpo-s42-ef1e20` (repo `m97j/aw-runs-a2`); adapter `sha256:cc23345f...` |
| Control eval (`s42`) | `20260814-120733-eval-playworld-s42-61d7cd` |
| Pinned parents | `P1`: `20260807-225109-b1-general-sft-v2-s42-e6e83b` (`sha256:747e5757...`); `A1v2`: `20260814-022256-a1v2-playworld-sft-s42-269d0e` (`sha256:70c2ecb9...`) |
| Seed runs (`aw-runs-seeds`) | `b4v2-s43` `20260817-151254-...-c04b9c`; `a2v2-s43`, `b4v2-s44`, `a2v2-s44` (cards in repo) |
| Seed evals | `s43`: `20260818-100258-...-304567` (`b4v2`), `20260818-101023-...-44a500` (`a2v2`); `s44`: `20260818-105059-...-082b2a` (`b4v2`), `20260818-105846-...-40b6f2` (`a2v2`) |
| Seed analyses | `analysis_b4v2_vs_a2v2_s43/s44.json`, `analysis_b4v2_s43/s44_vs_s42.json`, `runs/seed_variance_report.json` (`x21`; Gate G6 PASS) |
| `B5` run / eval | `20260814-115239-b5-playworld-dpo-s42-4c45da` / `20260814-124224-eval-playworld-s42-f77cd8` (repo `m97j/aw-runs-b5`; verified parent `B4v2 c56ed2` / `sha256:d4fcacdd...` in `aw_08_b5.ipynb`; static comment in `b5_playworld_dpo.yaml` citing pre-freeze `B4 72f4f6` is stale) |
| `B6` run / eval | `20260815-150717-b6-playworld-grpo-s42-6e6c45` / `20260816-004824-...-274abd` (repo `m97j/aw-runs-b6`; adapter `sha256:5286a89f...`) |
| `B6-R` run / eval | `20260816-155851-b6r-playworld-grpo-gated-s42-de963e` (adapter `sha256:385c58c2...`) / `20260816-201107-...-8791aa` (`x20`-audited); invalid eval `f1854f` excluded (§7); flip artifact `x19_b6r_vs_b6_flip.json` |
| `C1` / `C2` evals | `20260802-053440-...-e6cb05` (`C1`), `20260802-060802-...-67cf20` (`C2`) |
| Frozen eval suites | `freeze_fingerprint sha256:3cdcbc30c99e492c...` (`5 × 300` episodes) |
| Data fingerprints | `P1`: GSM8K `0.6` + MATH-algebra `0.4` (`8k` train / `500` holdout, `data/p1`); PlayWorld SFT `sha256:54fcb1d3...` (`2,000` episodes); preference `sha256:5856b5c5...` |

---

## Appendix C. Diagnostic and Integrity Tooling (`x09`–`x21`)

Each engineering or measurement incident encountered during Protocol v1 produced a reusable audit script preserved chronologically alongside the as-run campaign notebooks (`notebooks/protocol_v1/aw_01`–`aw_11`):

**Table C1.** Diagnostic and integrity scripts introduced during Protocol v1 (`scripts/diagnostics/v1/` and `scripts/audits/`).

| Script(s) | Purpose and Triggering Incident |
| :--- | :--- |
| `x09`–`x13` | Termination audit, stop-logit probe, weight-level tensor diff, weight-attested probe, and trained-rendering token NLL ([§5](#5-mechanistic-case-study-chat-template-termination-under-lora)). |
| `x15`–`x16` | SFT dataset diff and provenance resolver isolating oracle tie-breaking non-determinism prior to the v2 freeze ([§7](#7-threats-to-validity-audit-incidents-and-scope-bounds)). |
| `x17`, `x19` | GRPO scenario-pool audit and episode-level pass/fail flip matrices separating reward-gating recovery from specialization ([§6.2](#62-rq3-verifier-rewarded-grpo-regresses-across-two-reward-designs)). |
| `x20` | Evaluation prediction-identity audit; caught stale hub weights in `B6-R` eval `f1854f` (`1.0` identical predictions with `B6`); promoted to permanent `scripts/audits/`. |
| `x21` | Hard-gated three-seed variance aggregation asserting per-entry adapter paths and freeze fingerprints for Gate G6 ([§4](#4-rq1-two-stage-transfer-vs-direct-tuning)). |

---

## Appendix D. Revision Notes and Document History (`v1.0`–`v1.3`)

Under Protocol Index Rule 3 ([`docs/protocols/README.md`](../../protocols/README.md)), closed protocol records are immutable in place; documentary revisions state explicitly what changes and what does not while preserving all earlier Zenodo versions under Concept DOI [10.5281/zenodo.22052148](https://doi.org/10.5281/zenodo.22052148) (this v1.3 edition supersedes v1.2, [10.5281/zenodo.22177402](https://doi.org/10.5281/zenodo.22177402)).

**Itemized changes in v1.3 (`2026-12-15`; Amendment A-5; Version DOI [10.5281/zenodo.25619727](https://doi.org/10.5281/zenodo.25619727)):**

1. **Three v1 suite descriptions narrowed (Table 1):** Code audit of `scripts/data/v1/build_eval_suites.py`, `build_training_data.py`, and `scenario.py` showed `eval_template_ood` is an additional ID draw, `eval_rule_ood` is a second compositional-OOD draw (inert `energy_budget`), and `eval_adversarial` is resource-free `reach_location` navigation; `eval_comp_ood` remains genuine compositional OOD.
2. **Track-A adapter-contract disclosure (§3, §4, §7):** As-run notebook and config audit established `modules_to_save: null` (`504` tensors) on Track A vs. `[lm_head, embed_tokens]` (`506` tensors) on Track B, explicitly bounding interpretation of `A2v2`'s truncation tail.
3. **`B5` parent lineage verified (Appendix B):** `aw_08_b5.ipynb` confirmed `B5` (`4c45da`) launched from verified `B4v2` (`c56ed2`, `sha256:d4fcacdd...`); only the static YAML comment citing `B4 72f4f6` is stale.
4. **Self-contained archival consolidation (§5, §6, Appendix A):** Integrated the attested `x09`–`x13` termination audit, Appendix A softmax-margin analysis, and exact `B6-R` paired CIs and `x19` flip contrasts directly into this final v1 edition, synchronized the v2 roadmap summary (`v2.0-CLB` frozen `2026-08-30`; four v2 subtracks including `v2-IT`), and moved historical revision notes to this appendix.

**Table D1.** Complete document revision history under Concept DOI `10.5281/zenodo.22052148`.

| Ver. | Date | Summary of Documentary Change |
| :--- | :--- | :--- |
| `v1.0` | `2026-08-23` | Initial publication under Protocol v1.4. Zenodo Version DOI `10.5281/zenodo.22052149`. |
| `v1.1` | `2026-08-27` | Documentary revision only (no numbers changed): added §7 item 7 (open-loop claim bound), re-ordered Future Work to prioritize partial observability, converted GRPO diagnostics into successor abort rules, added FSDP/ZeRO references, and updated paths for repository restructure tag `v1.0.1` (legacy stubs preserved). |
| `v1.2` | `2026-08-30` | Documentary revision only (Version DOI `10.5281/zenodo.22177402`): reclassified successor `v3.0-CLB` to `v2.0-CLB`, organized v2 into separable axes (`v2-CLB`, `v2-AP`, `v2-WE`) with frozen `B4v2`/`A2v2` entry points, and clarified workload-driven multi-GPU positioning. |
| `v1.3` | `2026-12-15` | Final archival documentary revision (Version DOI `10.5281/zenodo.25619727`; Amendment A-5; zero v1 results changed): narrowed three suite descriptions, disclosed Track-A `modules_to_save: null` asymmetry, confirmed `B5` parent lineage, consolidated v1 termination (§5, Appendix A) and GRPO flip evidence (§6), and synchronized the four-subtrack v2 outlook (`v2.0-CLB` frozen `2026-08-30`; `v2-IT` added). |
