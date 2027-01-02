# Axiom-World

> **Pre-registered studies of post-training transfer, decision-time computation, and verifier-grounded online RL for rule-grounded planning in a deterministically verifiable world.**

Does general-reasoning SFT before task tuning transfer better than direct task tuning, and how should a fixed single-GPU compute budget be allocated between decision-time search over frozen weights and regularized verifier-grounded online RL? Axiom-World tests both questions with frozen, fingerprint-pinned evaluation suites, SHA-256 artifact lineage, independent CPU replay verification, and full reporting of negative and falsified results.

- **Technical Reports:** **[v2.0 Tech Report](docs/reports/v2/axiom-world-tech-report-v2.md)** ([Zenodo v2.0 DOI](https://doi.org/10.5281/zenodo.25741072) · [v2 Concept DOI](https://doi.org/10.5281/zenodo.25741071)) · **[v1.3 Tech Report](docs/reports/v1/axiom-world-tech-report-v1.md)** ([Zenodo v1.3 DOI](https://doi.org/10.5281/zenodo.25619727) · [v1 Concept DOI](https://doi.org/10.5281/zenodo.22052148))
- **Component Records:** [v2-IT Unit 1](docs/reports/v2/v2-it-unit1-smc-report.md) · [Feynman–Kac Formal Note](docs/reports/v2/v2-it-feynman-kac-formal-note.md) · [v2-AP Unit 1](docs/reports/v2/v2-ap-unit1-rl-report.md) · [v2-AP Unit 1b](docs/reports/v2/v2-ap-unit1b-rl-report.md) · [v3 Feasibility Unit 1](docs/reports/v3/v3-feasibility-unit1-report.md) · [V3-R Unit 1](docs/reports/v3/v3-r-unit1-report.md)
- **Program & Artifacts:** [Protocol Index](docs/protocols/README.md) · [Research Roadmap](docs/roadmap.md) · [HF Collection](https://huggingface.co/collections/m97j/axiom-world) ([`aw-playworld-v2`](https://huggingface.co/datasets/m97j/aw-playworld-v2), [`aw-v2-ap-adapters`](https://huggingface.co/m97j/aw-v2-ap-adapters), [`aw-qwen3-8b-v1`](https://huggingface.co/m97j/aw-qwen3-8b-v1), [`aw-playworld`](https://huggingface.co/datasets/m97j/aw-playworld), [`axiom-general-posttrain`](https://huggingface.co/datasets/m97j/axiom-general-posttrain))

---

## Program Status & Protocols

Every quantitative claim in this repository is attributable to a single pre-registered protocol frozen in git before its first canonical run; every post-freeze deviation is logged as a numbered amendment.

| Protocol | Status | Core Question | Records |
| :--- | :--- | :--- | :--- |
| **v1.4** | Closed (`v1.3` archival edition) | Does two-stage post-training outperform direct task tuning? Where do offline DPO and verifier-rewarded GRPO help or fail? | [`docs/protocols/v1/`](docs/protocols/v1/), [v1.3 report](docs/reports/v1/axiom-world-tech-report-v1.md) |
| **v2.0-CLB** | Cycle 1 closed early ([`v2.4-CLB`](docs/protocols/v2/amendments.md), `2026-12-16`) | Under partial observability, does explicit belief maintenance improve closed-loop success and counterfactual transition accuracy? *(Zero Cycle-1 checkpoints passed strict Stage-1 adjudication; §14 distributed RL recorded `not run`.)* | [`docs/protocols/v2/`](docs/protocols/v2/), [`catastrophe_adjudication_v2.md`](docs/protocols/v2/catastrophe_adjudication_v2.md) |
| **v2-IT (Unit 1)** | **Completed (`2026-12-21`)** | With model weights and PlayWorld v1 held fixed, how much competence does sequential Monte Carlo and matched decision-time search unlock across post-training strata? | [`v2_it_unit1_registration.md`](docs/protocols/v2/v2_it_unit1_registration.md), [Unit 1 report](docs/reports/v2/v2-it-unit1-smc-report.md) |
| **v2-AP (Unit 1)** | **Completed (`2026-12-28`)** | With Phase 1 unchanged and v1 GRPO prerequisites in place, can regularized single-GPU verifier-grounded online RL improve `B4v2` without OOD or general-retention loss, and where does it sit on the unified `v2-IT` Pareto frontier? | [`v2_ap_unit1_registration.md`](docs/protocols/v2/v2_ap_unit1_registration.md), [`A-AP1`](docs/protocols/v2/v2_ap_unit1_amendments.md), [Unit 1 report](docs/reports/v2/v2-ap-unit1-rl-report.md) |
| **v2-AP (Unit 1b)** | **Completed (`2026-12-29`)** | Across fresh paired-parent seeds (`43, 44`), does the `BoN(4)` vs. `BoN(16)` crossover replicate confirmatorily with zero math forgetting, and how does relaxed KL (`0.01`, `400` updates) shift the unified compute Pareto frontier? | [`v2_ap_unit1b_registration.md`](docs/protocols/v2/v2_ap_unit1b_registration.md), [`A-AP1b-1`](docs/protocols/v2/v2_ap_unit1b_amendments.md), [Unit 1b report](docs/reports/v2/v2-ap-unit1b-rl-report.md) |
| **v3-feasibility (Unit 1)** | **Completed (`2026-12-31`, diagnostic)** | On isolated discrete transition families with provable passive equivalence (`240` frozen episodes), do executable Python hypotheses improve held-out accuracy, cost-normalized EIG regret, and out-of-family shift calibration over direct reasoning? *(Feasibility diagnostic, not v3 completion.)* | [`design note`](docs/protocols/v3/v3_feasibility_design_note.md), [`registration`](docs/protocols/v3/v3_feasibility_pilot_registration.md), [`amendments`](docs/protocols/v3/v3_feasibility_unit1_amendments.md), [diagnostic report](docs/reports/v3/v3-feasibility-unit1-report.md) |
| **v3-r (Unit 1)** | **Completed (`2027-01-02`, bounded unit)** | Trained strictly on six disjoint mechanism families ($\mathcal{H}_{\text{train}}$), do dedicated SFT and exact-verifier/EIG online RL transfer zero-shot to the four completely unseen frozen `v3-feasibility-unit1` families while preserving shift calibration and `P1` math? *(Not v3 completion.)* | [`design note`](docs/protocols/v3/v3_r_unit1_design_note.md), [`registration`](docs/protocols/v3/v3_r_unit1_registration.md), [`amendments`](docs/protocols/v3/v3_r_unit1_amendments.md), [unit 1 report](docs/reports/v3/v3-r-unit1-report.md) |

Planned next tracks in [`docs/roadmap.md`](docs/roadmap.md): **v2-WE** (world-complexity scaling) and dedicated **v3** post-training (`V3-R` / `V3-F` / `V3-C`).

---

## Headline Results: Protocol v1.4 (Post-Training Recipes, `Qwen3-8B-Base` LoRA)

Greedy pass rate across 3 final-stage training seeds (`42 / 43 / 44`, `n = 300` frozen episodes per suite; comparative recipe deltas under matched small budgets, not absolute mastery — see [v1.3 Report §7](docs/reports/v1/axiom-world-tech-report-v1.md)):

| Suite | **B4v2: two-stage** (general SFT → task SFT) | A2v2: direct (task SFT → DPO) | Code-Audited Axis (A-5) |
| :--- | :---: | :---: | :--- |
| `eval_id` | **.393 ± .013** | .186 ± .002 | In-distribution |
| `eval_template_ood` | **.349 ± .005** | .207 ± .003 | Additional ID draw\* |
| `eval_comp_ood` | **.329 ± .022** | .139 ± .004 | **Genuine compositional OOD** |
| `eval_rule_ood` | **.302 ± .005** | .192 ± .005 | Second compositional-OOD draw\* |
| `eval_adversarial` | **.851 ± .002** | .651 ± .011 | Resource-free navigation\* |

- **Two-stage transfer (RQ1, Gate G6 PASS):** `B4v2` beats `A2v2` across all `15/15` suite×seed cells (`+10.0` to `+22.3 pp`, paired permutation $p \le 0.0003$ per cell).
- **Offline DPO (RQ2, ≈ null):** Verifier-mined DPO yields no construction-suite gain on either route despite higher mining yield on `B4v2` (`.675` vs. `.447`), while the two-stage advantage survives intact (`B5 ≫ A2v2`, `10/10` suite-metrics, $p \le 0.0002$).
- **Online GRPO (RQ3, diagnosed regression):** Verifier-rewarded GRPO regressed `B4v2` under both aggregate (`B6`) and pass-gated (`B6-R`) rewards; episode-level flip diagnostics (`x19`) isolated advantage starvation (`50–70%` zero-variance groups) and entropy collapse ($0.15 \to 0.008$) rather than reward shape ([v1.3 Report §6](docs/reports/v1/axiom-world-tech-report-v1.md)).

> **\*Documentary disclosure (Tech Report v1.3, [Amendment A-5](docs/protocols/v1/amendments.md)):**
> No frozen episode, run, or recorded score changed, and `eval_comp_ood` remains genuine compositional OOD. Post-closure code audit established that three suite labels overstated the generator's implemented axes (noted in the right column above) and that Track B (`B4v2`) carried `modules_to_save: [lm_head, embed_tokens]` (`506` tensors) whereas Track A (`A1v2`/`A2v2`) trained with `modules_to_save: null` (`504` LoRA tensors), confounding termination-discipline differences between routes ([v1.3 Report §4.2, §5, §7](docs/reports/v1/axiom-world-tech-report-v1.md)).

---

## Headline Results: Protocol v2-IT Unit 1 (Decision-Time Computation, Fixed Weights)

Pre-registered at commit `eb8badd` prior to execution ([registration](docs/protocols/v2/v2_it_unit1_registration.md), [technical report](docs/reports/v2/v2-it-unit1-smc-report.md)), Protocol v2-IT Unit 1 evaluated **5 frozen v1 strata** across **5 non-privileged decision-time methods** plus a privileged BFS upper reference on all 5 frozen PlayWorld v1 suites (`275 / 275` cells, `82,500` episodes, `1.386B` tokens, `100%` independent CPU replay match; pooled pass rate over $N = 1{,}500$ episodes):

| Frozen Stratum | `greedy(1)` | `constrained_greedy(1)` | `best_of_n(16)` | `legality_pruned_beam(16)` | `smc(16)` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`B4v2`** (two-stage SFT) | `43.9%` | `76.0%` | `79.9%` *(N=64: **`89.9%`**)* | `81.9%` | `72.0%` |
| **`B5`** (two-stage + DPO) | `43.4%` | `75.5%` | `79.4%` | `81.1%` | `68.1%` |
| **`B6-R`** (two-stage + GRPO) | `35.1%` | `76.1%` | `58.6%` | **`81.9%`** | `51.6%` |
| **`A2v2`** (direct SFT → DPO) | `27.1%` | `61.1%` | `47.9%` | **`82.1%`** | `57.4%` |
| **`C2_instruct`** (3-shot Qwen3-8B) | `20.9%` | **`75.3%`** | `53.9%` | `44.1%` | `0.0%` |

Key verified findings (Holm–Bonferroni family-wise $\alpha = 0.05$, $N = 1{,}500$ paired):

- **Proposal-quality crossover (`Q1`/`Q2` falsified):** On well-calibrated `B4v2`, `best_of_n(16)` (`79.9%`) and `legality_pruned_beam(16)` (`81.9%`) significantly beat step-synchronous `smc(16)` (`72.0%`, $p_{\text{Holm}} = 0.0005$), and `best_of_n(64)` reached **`89.9%`** (`85.0%` on genuine compositional OOD `eval_comp_ood`). On poorly terminated `A2v2`, the ordering reversed: `smc(16)` beat `best_of_n(16)` by **`+9.5 pp`** (`57.4%` vs. `47.9%`) at `1.7×` lower latency.
- **Double dissociation of v1 GRPO entropy collapse (`Q4`, $p_{\text{Holm}} = 0.0005$):** `B6-R` trailed `B4v2` by `-20.4 pp` under `smc(16)` (`3.7×` higher full-particle collapse on `eval_id`) and `-21.3 pp` under `best_of_n(16)`, yet recovered to exact **`81.9%`** parity under deterministic `legality_pruned_beam(16)` — showing unregularized binary-verifier GRPO collapsed stochastic support rather than legal-action ordering.
- **Joint compute dominance (`Q3`, $p_{\text{Holm}} = 0.0005$):** `B4v2` with `constrained_greedy(1)` (`76.0%`, `0.21 s/query`) strictly dominates `B6-R` `greedy(1)` (`35.1%`, `15.5` vs. `3.5` training GPU-h), and `B4v2` `best_of_n(16)` (`79.9%`) retains net total-compute savings over `B6-R` for up to **`34,053` queries**.
- **Pre-grid serving parity gate:** Before running any evaluation cell, the mandatory 300-episode parity check caught `-9.7 pp` accuracy drift under PEFT `merge_and_unload()` on `modules_to_save` checkpoints (`B4v2`, `B5`), locking all `275` cells to exact unmerged `PEFT BF16`.

---

## Headline Results: Protocol v2-AP Unit 1 (Regularized Single-GPU Online RL & Unified Pareto)

Pre-registered at commit `a4f1284` prior to execution ([registration](docs/protocols/v2/v2_ap_unit1_registration.md), [pre-confirmatory Amendment A-AP1](docs/protocols/v2/v2_ap_unit1_amendments.md), [technical report](docs/reports/v2/v2-ap-unit1-rl-report.md)), Protocol v2-AP Unit 1 initialized from frozen `B4v2` (`Phase 1` unchanged) and trained sealed endpoint `AP1` (`ckpt-step0160`, `5.29` cumulative training GPU-h) using parent pass-rate curriculum (`2,400` leakage-gated prompts), dynamic zero-variance group filtering, unbiased centered advantages, parent KL anchoring, adaptive entropy control, and disjoint PlayWorld + Phase-1 SFT replay (`30 / 30` frozen PlayWorld cells = `9,000` episodes, `100%` independent CPU replay match, plus `500`-record paired Phase-1 GSM8K/MATH holdout):

| Endpoint | Train GPU-h | `greedy(1)` | `best_of_n(4)` | `best_of_n(16)` | `constrained_greedy(1)` | `beam(16)` | P1 Holdout (`n = 500`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`AP1`** (regularized online RL) | `5.29` | **`45.1%`** | **`60.9%`** *(comp-OOD **`50.7%`**)* | `76.7%` | `75.2%` | `81.5%` | **`82.2%`** (`+0.6 pp`) |
| **`B4v2`** (two-stage SFT parent) | `3.50` | `43.9%` | `55.1%` *(comp-OOD `40.7%`)* | **`79.9%`** | **`76.0%`** | **`81.9%`** | `81.6%` |
| **`B6-R`** (unregularized v1 GRPO) | `15.50` | `35.1%` | `48.7%` *(comp-OOD `42.0%`)* | `58.6%` | `76.1%` | `81.9%` | — |

- **v1 GRPO recovery & zero forgetting (`AP-Q1`, `AP-Q4` confirmed, $p_{\text{Holm}} = 0.0005$; `AP-Q5` preserved):** `AP1` recovered **`+10.07 pp`** under `greedy(1)` and **`+18.07 pp`** under `best_of_n(16)` over `B6-R` at one-third the training compute, cut effective zero-variance groups to **`2.13%`**, and preserved Phase-1 math accuracy (`82.2%` vs. `81.6%`, `0.0%` truncation).
- **Sharpening-versus-diversity crossover (`AP-Q2` null, $p_{\text{Holm}} = 0.8063$; `AP-Q3` preserved):** Greedy gain over `B4v2` was non-significant overall (`+1.27 pp`, concentrated in `eval_adversarial` `+7.67 pp`), yet exploratory paired analysis showed `AP1` significantly boosted low-budget stochastic search **`best_of_n(4)` by `+5.80 pp`** pooled ($p = 0.0001$) and **`+10.00 pp`** on genuine compositional OOD `eval_comp_ood` ($p = 0.0014$), before higher-entropy `B4v2` overtook `AP1` at `best_of_n(16)` (`-3.27 pp`, $p = 0.0010$).
- **Unified compute Pareto frontier & §8 secondary single-GPU systems profile:** Across all deployment horizons ($1\text{k}$–$100\text{k}$ queries) when an exact legality simulator is available, `B4v2` + decision-time search (`constrained_greedy(1)` `76.0%` → `best_of_n(64)` `89.9%`) remains the global non-dominated frontier; without legality masking, `AP1:best_of_n(4)` strictly dominates `B6-R:best_of_n(16)` (`3.76×` faster, `10.2` fewer GPU-h). Single-GPU RL step profiling (`secondary_single_gpu_only`, `is_clb_distributed_rl = false`) isolated autoregressive rollout generation (`60.5%`) as the primary wall-clock bottleneck versus `0.04%` CPU verification.

---

## Headline Results: Protocol v2-AP Unit 1b (3-Seed Paired Replication & Relaxed-KL Scaling)

Pre-registered at commit `5e445e0` prior to execution ([registration](docs/protocols/v2/v2_ap_unit1b_registration.md), [pre-confirmatory Amendment A-AP1b-1](docs/protocols/v2/v2_ap_unit1b_amendments.md), [technical report](docs/reports/v2/v2-ap-unit1b-rl-report.md)), Protocol v2-AP Unit 1b replicated `AP1` on two fresh paired-parent seeds (`B4v2-s43 → AP1-s43`, `B4v2-s44 → AP1-s44`, yielding 3-seed recipe `{42, 43, 44}`) and tested relaxed KL + doubled updates (`AP1-s42-relaxed`: `β_KL = 0.01`, `400` updates, zero amendment) across `130 / 130` frozen PlayWorld v1 cells (`39,000` episodes, `100%` independent CPU replay match) and `2,500` frozen Phase-1 holdout checks:

| Stratum / Endpoint | Train GPU-h | `greedy(1)` | `best_of_n(4)` | `best_of_n(4)` `comp_ood` | `best_of_n(16)` | `constrained_greedy(1)` | P1 Holdout (`n = 500`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B4v2` (3-seed mean ± sd) | `3.50` | `44.6 ± 0.8%` | `55.1 ± 1.7%` | `38.9 ± 2.5%` | `80.3 ± 0.4%` | `75.6 ± 0.7%` | `82.2 ± 0.9%` |
| **`AP1`** (3-seed mean ± sd, `β=0.04, 200`) | `5.30` | **`48.2 ± 3.3%`** (`3/3` +) | **`63.6 ± 2.8%`** (`3/3` +) | **`51.4 ± 1.6%`** (`3/3` +) | `79.9 ± 2.8%` (`2/3` +) | `75.8 ± 0.7%` | `81.9 ± 0.3%` |
| **`AP1-s42-relaxed`** (`β=0.01, 400`, zero amend.) | `6.71` | **`57.8%`** (`+13.9 pp`) | **`72.1%`** (`+17.0 pp`) | **`66.0%`** (`+25.3 pp`) | **`81.9%`** (`+1.9 pp`) | **`79.0%`** (`+3.0 pp`) | **`82.6%`** (`+1.0 pp`) |

- **Prospective fresh-seed confirmation & `N = 16` reversal falsification (`AP1b-Q1a`–`Q3`, fresh `{43, 44}`, $N = 3{,}000$):** `AP1` confirmed `best_of_n(4)` sharpening (**`+9.80 pp`**, $p_{\text{Holm}} = 0.0005$; **`+13.83 pp`** on `eval_comp_ood`, $p_{\text{Holm}} = 0.0005$; unamended `s44` alone `+9.73` / `+13.33 pp`), recovered **`+22.87 pp`** over `B6-R` at `best_of_n(16)` ($p_{\text{Holm}} = 0.0005$), and preserved Phase-1 math accuracy (`-0.70 pp`, $p_{\text{Holm}} = 0.6053$). Crucially, **`AP1b-Q1c` (`BoN(16)` diversity reversal) was falsified** (`+0.97 pp`, $p_{\text{Holm}} = 0.1976$; both `s43` and `s44` preserved `N = 16` diversity).
- **Relaxed-KL Outcome A breakthrough & unified Pareto entry (`AP1b-S1`–`S4`, zero amendment):** `AP1-s42-relaxed` unlocked **`+13.93 pp`** greedy (`+16.67 pp` `eval_comp_ood`), **`+17.00 pp`** `BoN(4)` (**`+25.33 pp`** `eval_comp_ood`), and **`+5.20 pp`** `BoN(16)` recovery over `AP1-s42` ($p_{\text{Holm}} = 0.0004$ each) with zero Phase-1 forgetting (`82.6%` vs. `81.6%`). Both `AP1-s44` and `AP1-s42-relaxed` enter the unified `v2-IT` + `v2-AP` Pareto frontier from $N \ge 10\text{k}$ queries (`AP1-s42-relaxed:constrained_greedy(1)` `79.0%` at `0.20 s/q`; without legality masking, `AP1-s42-relaxed:greedy(1)` surpasses `B4v2:BoN(4)` at $N^* = 63{,}265$ queries).

---

## Headline Results: Protocol v3 Feasibility Diagnostic (Unit 1, Isolated `§13` Testbed)

Pre-registered at commit `9003070` prior to execution ([design note](docs/protocols/v3/v3_feasibility_design_note.md), [registration](docs/protocols/v3/v3_feasibility_pilot_registration.md), [amendments `A-V3U1-1`/`A-V3U1-2`](docs/protocols/v3/v3_feasibility_unit1_amendments.md), [diagnostic report](docs/reports/v3/v3-feasibility-unit1-report.md); explicitly a bounded **feasibility diagnostic**, not a claim of v3 completion), Unit 1 evaluated `7` paired conditions on `240` frozen episodes across four isolated transition-mechanism families (`diag_in_family` `120`, `diag_cost_asymmetric` `60`, `diag_mechanism_shift` `60`) plus an exploratory `AP1-s42-relaxed` transfer probe (`1,920 / 1,920` episodes `100%` independently CPU-replayed):

- **Executable-hypothesis benefit (`V3D-Q1` confirmed, $p_{\text{Holm}} = 0.0004$):** On `Qwen/Qwen3-8B`, AST-sandboxed executable Python hypotheses (`llm_exec_hyp`) beat matched no-code `llm_direct_no_exec_hyp` by **`+14.63 pp`** (`49.07%` vs. `34.44%`, `100.0%` syntax valid, `0` sandbox violations, `68.9%` initial multi-hypothesis expression) and cut Brier error **`4.9×`** (`0.5328 → 0.1087`).
- **Active EIG bottleneck & residual Bayesian gap (`V3D-Q2` n.s., $p_{\text{Holm}} = 0.0639$; `V3D-Q3` `+50.93 pp` gap, $p_{\text{Holm}} = 0.0004$):** `llm_exec_hyp` beat `random_experiment` on cost-asymmetric probing (`0.250` vs. `0.411` regret, $p_{\text{raw}} = 0.0004$; cost `4.30` vs. `5.92`) but matched random under uniform cost due to incomplete hypothesis-pool coverage, leaving a `50.93 pp` gap to exact non-privileged `active_sysid_eig` (`100.0%`).
- **Mechanism-shift calibration (`V3D-Q4` confirmed, $p_{\text{Holm}} = 0.0004$):** Under out-of-family shift, `llm_exec_hyp` cut Brier error from `0.6120` (`74.7%` overconfident wrong) to **`0.2191`** (`0.0%` overconfident wrong) and synthesized exact out-of-family parity code on `15 / 15` circuit episodes (with a deterministic median-fallback coincidence on `order_sensitive_automaton` disclosed in [§4.2](docs/reports/v3/v3-feasibility-unit1-report.md)).

---

## Headline Results: Protocol V3-R Unit 1 (Zero-Leak Unseen-Family Hypothesis Post-Training)

Pre-registered at commit `688c9dd` prior to execution ([design note](docs/protocols/v3/v3_r_unit1_design_note.md), [registration](docs/protocols/v3/v3_r_unit1_registration.md), [pre-execution Amendment `A-V3R1-1`](docs/protocols/v3/v3_r_unit1_amendments.md), [report](docs/reports/v3/v3-r-unit1-report.md); bounded unit, not v3 completion), `V3-R Unit 1` trained `V3R-SFT` and `V3R-RL` (`Qwen/Qwen3-8B`, unmerged `PEFT BF16`, DAPO + Dr.GRPO + Schulman k3 KL + `15%` disjoint `P1` replay) exclusively on six disjoint training families ($\mathcal{H}_{\text{train}}$) and evaluated zero-shot across four frozen axes (`1,800 / 1,800` episodes `100%` CPU replay verified + `1,500` `P1` checks):

- **In-family mastery (`V3R-Q3` confirmed, $p_{\text{Holm}} = 0.0006$):** Both `V3R-SFT` and `V3R-RL` reached **`100.0%`** held-out accuracy (`+38.06 pp` over `V3R-Base` `61.94%`, `0.000` Brier, `0.000` EIG-cost regret) on frozen `eval_v3r_id` ($N = 120$).
- **Zero-shot experimental-design transfer reverses `V3D-Q2` (`V3R-Q2b` confirmed, $p_{\text{Holm}} = 0.0006$):** On completely unseen `eval_v3_unseen_family` ($N = 180$), `V3R-RL` slashed cost-normalized EIG regret **`51.3%`** relative to `random_experiment` (`0.1568` vs. `0.3218`, $\Delta = -0.1650$, $p_{\text{Holm}} = 0.0006$; `V3R-SFT` `0.1800` vs. `V3R-Base` `0.2716`).
- **Generalization boundary on unseen-family synthesis (`V3R-Q1` & `V3R-Q2a` falsified / n.s.):** `V3R-SFT` showed zero unseen-family accuracy transfer (`49.17%` vs. `49.07%` Base), while `V3R-RL` reached `53.43%` (`+4.35 pp` vs. Base, $p_{\text{Holm}} = 0.3338$; `+4.26 pp` vs. SFT, $p_{\text{Holm}} = 0.2922$) — improving circuits (`+7.8 pp`), flows (`+7.4 pp`), and thresholds (`+2.6 pp`), but exposing OOD truncation (`23.3%`, `+75%` unseen completion length) on `order_sensitive_automaton` and `29` sandbox-blocked AST proposals (`0` escapes) on `causal_switch_circuit`.
- **Shift calibration & math retention preserved (`V3R-Q4`, `V3R-Q5`):** Mechanism-shift Brier stayed non-inferior (`0.2389` vs. `0.2191`, `overconfident_wrong = 1.11%`), and `P1` math holdout reached **`80.4%`** (`V3R-RL`) vs. `79.6%` (`V3R-SFT`) and `51.2%` (`V3R-Base`, format-unaligned).

---

## Why This Exists & Design Guarantees

Most post-training codebases report that a score went up. Axiom-World fixes — **before any experiment runs** — its research questions, falsification rules, experiment matrix, champion-selection criteria, statistical tests (paired bootstrap, sign-flip permutation, Holm–Bonferroni), and cryptographic artifact contracts. Every deviation is logged as a numbered amendment ([`docs/protocols/v1/amendments.md`](docs/protocols/v1/amendments.md), [`docs/protocols/v2/amendments.md`](docs/protocols/v2/amendments.md)), and engineering incidents are preserved in the as-run notebooks and audits.

| Guarantee (Enforced by Code, Verified by Tests) | Implementation |
| :--- | :--- |
| A Phase-2 run cannot train unless its parent adapter is **byte-identical** (SHA-256) to the recorded parent champion | `core/lineage.py` |
| A run missing any required artifact can never reach `completed` | `core/context.py` |
| Frozen datasets that change after freeze **hard-fail** at load (fingerprint mismatch) | `data/bundle.py` |
| Training data from an evaluation scenario family is rejected at load (leakage gate) | `data/bundle.py` |
| Rewards come only from the deterministic transition engine; infra errors are never counted as model failures | `verifiers/`, `training/reward_bridge.py` |
| Evaluations are audited against stale-weights accidents (prediction-identity gate) | `scripts/audits/x20_eval_identity_audit.py` |
| Serving acceleration is gated on 300-episode parity before grid runs; every `v2-IT` cell is independently CPU-replayed | `src/axiom_world/inference_time/`, `scripts/v2_it/` |
| Canonical Track-B runs use SDPA/BF16 LoRA with `modules_to_save: [lm_head, embed_tokens]` (Track-A asymmetry disclosed in v1.3 / A-5) | `core/schemas.py`, failure analyses below |

---

## Engineering & Failure Analyses

If you fine-tune base models with LoRA or run verifier-guided RL / search, start with these standalone diagnostics:

- [Chat-template termination under adapter-only LoRA](docs/experiments/v1/adapter_contract_termination.md) — bottom-up `x09`–`x13` audit chain and softmax-margin parameterization analysis explaining why attention/MLP-only LoRA produced rendering-brittle `<|im_end|>` termination on `Qwen3-8B-Base` (also consolidated in [v1.3 Report §5 & Appendix A](docs/reports/v1/axiom-world-tech-report-v1.md)).
- [B6 / B6-R GRPO arm closure](docs/experiments/v1/b6_grpo_closure.md) — partial-credit reward hacking, pass-gated reward control, `x19` episode-level flip matrices, advantage starvation, and entropy collapse.
- [Gate G6 3-seed closure](docs/experiments/v1/g6_seed_closure.md) — final-stage reseeding design, verdict, and the documented baseline-plumbing incident.
- [v2-IT Unit 1 serving parity & SMC post-mortem](docs/reports/v2/v2-it-unit1-smc-report.md) — `merge_and_unload()` `-9.7 pp` drift on `modules_to_save` LoRA checkpoints and step-synchronous SMC failure modes under finite branching.

---

## Repository Layout

```text
configs/                # base/, protocols/{v1,v2_it,v2_ap,v3,v3_r}/, releases/
src/axiom_world/
  core/                 # config, context, manifest, lineage, fingerprints (the contract)
  runtime/              # environment audit + strict policy
  worlds/               # world registry + worlds/playworld/ (spec, transition engine, scenarios)
  verifiers/            # tiered deterministic verifiers + aggregation
  data/                 # canonical records + build_data_bundle (single entrypoint)
  generation/           # backend abstraction, preference pair mining
  inference_time/       # v2-IT potentials, SMC/BoN/beam/constrained engines, paired stats
  v2_ap/                # v2-AP curriculum, regularized RL objective, guardrails, profiler, Pareto
  v3_feasibility/       # isolated §13 mechanism families, exact EIG, AST sandbox, actors, replay
  v3_r/                 # V3-R disjoint H_train families, leakage guards, non-learned rewards, SFT/RL trainers
  training/             # TRL boundary, dataset adapter, verifier→GRPO reward bridge
  evaluation/           # runner, bootstrap CIs, paired comparisons, failure taxonomy
  models/               # adapter loading and serving-overlay helpers
  analysis/             # aggregation and statistical reporting
scripts/                # audits/, common/, data/v1/, diagnostics/v1/, publish/v1/, v2_it/, v2_ap/, v3_feasibility/, v3_r/
hf_cards/               # versioned Hugging Face model and dataset cards (SSOT)
notebooks/protocol_v1/  # as-run campaign notebooks (aw_01–aw_11), outputs preserved
tests/                  # CPU contract, inference-time, v2-AP, v3 feasibility, and V3-R tests
docs/                   # protocols/, reports/{v1,v2,v3}/, experiments/v1/, specs/, roadmap.md
```

Records are layered by protocol version; machinery (`src/`, `tests/`, `scripts/common/`, `scripts/audits/`) is shared across protocols. See [`docs/README.md`](docs/README.md) and [`docs/protocols/README.md`](docs/protocols/README.md).

---

## Reproducing

Run the CPU contract, `v2-IT`, and `v2-AP` unit test suite on any machine:

```bash
pip install -e ".[dev]" && pytest tests -q
```

Reproduce a frozen Protocol v1 evaluation on a single GPU (e.g., `NVIDIA RTX PRO 6000 Blackwell` / `requirements/colab-g4.lock.txt`):

```bash
pip install -e . -r requirements/colab-g4.lock.txt
python scripts/common/audit_runtime.py
python scripts/common/fetch_run.py --repo m97j/aw-runs-b4 \
  --run-id 20260814-023603--b4v2-playworld-sft-from-p1--s42--c56ed2   # champion, sha-verified
python scripts/common/run_evaluation.py --config configs/protocols/v1/eval_playworld.yaml \
  --adapter-dir runs/<run>/artifacts/final_adapter                     # frozen suites, greedy
```

Protocol v2-IT Unit 1 entrypoints live under `scripts/v2_it/` (`run_v2_it_equivalence_gate.py`, `run_v2_it_eval.py`, `run_v2_it_unit1_grid.py`) with pinned configuration [`configs/protocols/v2_it/unit1_playworld_v1.yaml`](configs/protocols/v2_it/unit1_playworld_v1.yaml), and Protocol v2-AP Units 1 & 1b entrypoints live under `scripts/v2_ap/` (`build_v2_ap_prompt_pool.py`, `run_v2_ap_unit1_train.py`, `run_v2_ap_unit1_eval_and_pareto.py`, `run_v2_ap_unit1b_analysis.py`) with pinned configurations [`configs/protocols/v2_ap/unit1_playworld_v1.yaml`](configs/protocols/v2_ap/unit1_playworld_v1.yaml) and [`configs/protocols/v2_ap/unit1b_playworld_v1.yaml`](configs/protocols/v2_ap/unit1b_playworld_v1.yaml). Every reported v1 number maps to a SHA-pinned run identifier in [v1.3 Report Appendix B](docs/reports/v1/axiom-world-tech-report-v1.md), and every v2 campaign receipt is anchored in [v2.0 Tech Report](docs/reports/v2/axiom-world-tech-report-v2.md); public v2 prompt pools, verified results, and 920-step RL telemetry live in [`m97j/aw-playworld-v2`](https://huggingface.co/datasets/m97j/aw-playworld-v2), unmerged `v2-AP` PEFT BF16 adapters live in [`m97j/aw-v2-ap-adapters`](https://huggingface.co/m97j/aw-v2-ap-adapters), and public v1 parent run artifacts live in `m97j/aw-runs-b4` and `m97j/aw-runs-seeds`.

---

## Citation & License

See [`CITATION.cff`](CITATION.cff). Please cite the relevant archival technical report — **Protocol v2:** Concept DOI [10.5281/zenodo.25741071](https://doi.org/10.5281/zenodo.25741071) (Technical Report v2.0: [10.5281/zenodo.25741072](https://doi.org/10.5281/zenodo.25741072), separate record continuing Protocol v1); **Protocol v1:** Concept DOI [10.5281/zenodo.22052148](https://doi.org/10.5281/zenodo.22052148) (v1.3 archival edition: [10.5281/zenodo.25619727](https://doi.org/10.5281/zenodo.25619727)) — and/or this repository.

Code is released under the **MIT License** ([`LICENSE`](LICENSE)). PlayWorld data is fully synthetic; the Phase-1 mixture derives from GSM8K and MATH (both MIT-licensed; see [`hf_cards/v1/`](hf_cards/v1/) and [`hf_cards/v2/`](hf_cards/v2/)).
