# Axiom-World

> **Pre-registered studies of post-training transfer and decision-time
> computation for rule-grounded planning in a deterministically verifiable world.**

Does general-reasoning SFT before task tuning transfer better than direct task
tuning, and how much competence does decision-time search unlock when model
weights and world dynamics are held fixed? Axiom-World answers these questions
with frozen, fingerprint-pinned evaluation suites, enforced artifact lineage,
independent CPU replay verification, and honestly documented negative and
falsified results.

**[v2-IT Unit 1 Tech Report](docs/reports/v2/v2-it-unit1-smc-report.md)** ·
[Feynman–Kac Formal Note](docs/reports/v2/v2-it-feynman-kac-formal-note.md) ·
**[v1.3 Tech Report](docs/reports/v1/axiom-world-tech-report-v1.md)** ·
[Protocol Index](docs/protocols/README.md) ·
[Research Roadmap](docs/roadmap.md) ·
[v1 Concept DOI: 22052148](https://doi.org/10.5281/zenodo.22052148) (Zenodo) ·
[HF Collection](https://huggingface.co/collections/m97j/axiom-world) (champion adapter [`m97j/aw-qwen3-8b-v1`](https://huggingface.co/m97j/aw-qwen3-8b-v1), datasets
[`m97j/aw-playworld`](https://huggingface.co/datasets/m97j/aw-playworld), [`m97j/axiom-general-posttrain`](https://huggingface.co/datasets/m97j/axiom-general-posttrain))

## Headline results: Protocol v1.4 (Qwen3-8B-Base, LoRA, seeds 42/43/44, greedy pass rate)

| Suite             | **B4v2: two-stage** (general SFT → task SFT) | A2v2: direct (task SFT → DPO) |
| ----------------- | --------------------------------------------------- | ------------------------------ |
| in-distribution   | **.393 ± .013**                              | .186 ± .002                   |
| template-OOD      | **.349 ± .005**                              | .207 ± .003                   |
| compositional-OOD | **.329 ± .022**                              | .139 ± .004                   |
| rule-OOD          | **.302 ± .005**                              | .192 ± .005                   |
| adversarial       | **.851 ± .002**                              | .651 ± .011                   |

All 15 suite×seed deltas positive (paired permutation p ≤ 0.0004 each; Gate G6
sign-consistency PASS). Further: offline DPO is ≈ null on both routes while the
two-stage advantage fully survives it (B5 ≫ A2v2, 10/10, p ≤ .0002); verifier-
rewarded GRPO *regressed* the champion under two reward designs — diagnosed as
advantage starvation + entropy collapse, not reward shape (report §6).

Claims are **comparative** (recipe deltas under a fixed small budget), not
absolute task mastery — see report §7.

> **Documentary correction (Tech Report v1.3, [Amendment A-5](docs/protocols/v1/amendments.md)):**
> No frozen episode, run, or recorded score above changed, and `compositional-OOD`
> remains a genuine compositional-OOD test. Code audit established that three suite
> labels overstated the axes implemented by the generator: `template-OOD` draws
> additional in-distribution instances from the same generator and primitives as
> `in-distribution`; `rule-OOD` adds an inert `energy_budget` flag already present
> in training (making it a second compositional-OOD draw); and `adversarial` omits
> resources and tests `reach_location` navigation without hand-written traps.
> In addition, Track B (`B4v2`) carried `modules_to_save: [lm_head, embed_tokens]`
> (506 adapter tensors) whereas Track A (`A2v2`) trained without `modules_to_save`
> (504 LoRA tensors), confounding termination-discipline differences between routes
> (see report §4.2, §7).

## Headline results: Protocol v2-IT Unit 1 (decision-time computation, fixed weights)

Pre-registered at commit `eb8badd` prior to execution ([registration](docs/protocols/v2/v2_it_unit1_registration.md), [technical report](docs/reports/v2/v2-it-unit1-smc-report.md)), Protocol v2-IT Unit 1 evaluated **5 frozen strata** (`B4v2`, `B5`, `B6-R`, `A2v2`, `C2_instruct`) across **5 non-privileged decision-time methods** plus a privileged BFS upper reference on all 5 frozen PlayWorld v1 suites (`275 / 275` cells, `82,500` episodes, `1.386B` tokens, `100%` independent CPU replay match; pooled pass rate across `N = 1,500` episodes):

| Frozen Stratum | `greedy(1)` | `constrained_greedy(1)` | `best_of_n(16)` | `legality_pruned_beam(16)` | `smc(16)` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`B4v2`** (two-stage SFT) | `43.9%` | `76.0%` | `79.9%` *(N=64: **`89.9%`**)* | `81.9%` | `72.0%` |
| **`B5`** (two-stage + DPO) | `43.4%` | `75.5%` | `79.4%` | `81.1%` | `68.1%` |
| **`B6-R`** (two-stage + GRPO) | `35.1%` | `76.1%` | `58.6%` | **`81.9%`** | `51.6%` |
| **`A2v2`** (direct SFT → DPO) | `27.1%` | `61.1%` | `47.9%` | **`82.1%`** | `57.4%` |
| **`C2_instruct`** (3-shot Qwen3-8B) | `20.9%` | **`75.3%`** | `53.9%` | `44.1%` | `0.0%` |

Key verified findings (Holm–Bonferroni family-wise $\alpha = 0.05$, $N = 1,500$ paired):

- **Pre-registered `Q1`/`Q2` falsified with a proposal-quality crossover:** On well-calibrated `B4v2`, `best_of_n(16)` (`79.9%`) and `legality_pruned_beam(16)` (`81.9%`) significantly beat step-synchronous `smc(16)` (`72.0%`, $p_{\text{Holm}} = 0.0005$), and `best_of_n(64)` reached **`89.9%`** (`85.0%` on genuine compositional OOD `eval_comp_ood`). On poorly terminated `A2v2`, the ordering reversed: `smc(16)` beat `best_of_n(16)` by **`+9.5 pp`** (`57.4%` vs. `47.9%`) at `1.7×` lower latency.
- **Double dissociation of v1 GRPO entropy collapse (`Q4`, $p_{\text{Holm}} = 0.0005$):** `B6-R` trailed `B4v2` by `-20.4 pp` under `smc(16)` (`3.7×` higher full-particle collapse on `eval_id`) and `-21.3 pp` under `best_of_n(16)`, yet recovered to exact **`81.9%`** parity under deterministic `legality_pruned_beam(16)` — showing unregularized binary-verifier GRPO collapsed stochastic support rather than legal-action ordering.
- **Joint compute dominance (`Q3`, $p_{\text{Holm}} = 0.0005$):** `B4v2` with `constrained_greedy(1)` (`76.0%`, `0.21 s/query`) strictly dominates `B6-R` `greedy(1)` (`35.1%`, `15.5` vs. `3.5` training GPU-h), and `B4v2` `best_of_n(16)` (`79.9%`) retains net total-compute savings over `B6-R` for up to **`34,053` queries**.
- **Pre-grid serving parity gate:** Before running any evaluation cell, the mandatory 300-episode parity check caught `-9.7 pp` accuracy drift under PEFT `merge_and_unload()` on `modules_to_save` checkpoints (`B4v2`, `B5`), locking all `275` cells to exact unmerged `PEFT BF16`.

## Why this exists

Most post-training projects report "the score went up." This project fixed,
**before any experiment ran**: the research questions and falsification
conditions, the full experiment matrix, the champion-selection rule, the
statistical analysis plan (paired bootstrap, permutation tests,
Holm–Bonferroni), and the artifact/lineage contract every run must satisfy.
Every deviation is a numbered amendment ([`docs/protocols/v1/amendments.md`](docs/protocols/v1/amendments.md),
A-1–A-5; historical v1.0–v1.4 log in `docs/protocols/v1/experiment_protocol_v1.md` §13); every incident is preserved in the as-run notebooks.

## Design guarantees (enforced by code, verified by tests)

| Guarantee                                                                                                                 | Where                                         |
| ------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| A Phase-2 run cannot train unless its parent adapter is**byte-identical** (SHA-256) to the recorded parent champion | `core/lineage.py`                           |
| A run missing any required artifact can never reach`completed`                                                          | `core/context.py`                           |
| Frozen datasets that change after freeze**hard-fail** at load (fingerprint mismatch)                                | `data/bundle.py`                            |
| Training data from an eval scenario family is rejected at load (leakage gate)                                             | `data/bundle.py`                            |
| Rewards come only from the deterministic transition engine; infra errors are never counted as model failures              | `verifiers/`, `training/reward_bridge.py` |
| Evaluations are audited against stale-weights accidents (prediction-identity gate)                                        | `scripts/audits/x20_eval_identity_audit.py` |
| Serving acceleration is gated on 300-episode parity before grid runs; every `v2-IT` cell is independently CPU-replayed    | `src/axiom_world/inference_time/`, `scripts/v2_it/` |
| Canonical Track-B runs are SDPA/BF16-LoRA with the v2 adapter contract (`modules_to_save: [lm_head, embed_tokens]`; Track-A `A1v2`/`A2v2` asymmetry disclosed in v1.3 / A-5) | `core/schemas.py`, failure analysis below |

## Failure analyses (read these first if you fine-tune base models with LoRA)

- [Chat-template termination under adapter-only LoRA](docs/experiments/v1/adapter_contract_termination.md)
  — why attention/MLP-only LoRA provided a brittle, indirect path for learning
  robust `<|im_end|>` termination in this Base-model setting, with the full
  x09–x13 audit chain and a parameterization/capacity analysis.
- [B6/B6-R GRPO arm closure](docs/experiments/v1/b6_grpo_closure.md)
  — aggregate-reward hacking, pass-gated reward control, episode-level flip
  analysis, advantage starvation + entropy collapse.
- [Gate G6 3-seed closure](docs/experiments/v1/g6_seed_closure.md)
  — reseeding design, verdict, and the (documented) baseline-plumbing incident.

## Repository layout

```text
configs/             # base/, protocols/{v1,v2_it}/, releases/
src/axiom_world/
  core/              # config, context, manifest, lineage, fingerprints (the contract)
  runtime/           # environment audit + strict policy
  worlds/            # world registry + worlds/playworld/ (spec, transition engine, scenarios)
  verifiers/         # tiered deterministic verifiers + aggregation
  data/              # canonical records + build_data_bundle (single entrypoint)
  generation/        # backend abstraction, preference pair mining
  inference_time/    # v2-IT potentials, SMC/BoN/beam/constrained engines, paired stats
  training/          # TRL boundary, dataset adapter, verifier→GRPO reward bridge
  evaluation/        # runner, bootstrap CIs, paired comparisons, failure taxonomy
  models/            # adapter loading and serving-overlay helpers
  analysis/          # aggregation and statistical reporting
scripts/             # audits/, common/, data/v1/, diagnostics/v1/, publish/v1/, v2_it/
notebooks/protocol_v1/  # as-run campaign notebooks (aw_01–aw_11), outputs preserved
tests/               # CPU contract and inference-time tests
docs/                # protocols/, reports/{v1,v2}/, experiments/v1/, specs/, roadmap.md
```

## Reproducing

```bash
pip install -e ".[dev]" && pytest tests -q          # contract & v2-IT CPU tests, any machine
```

Reproducing a frozen v1 evaluation on a single GPU (e.g., `NVIDIA RTX PRO 6000 Blackwell` / `requirements/colab-g4.lock.txt`):

```bash
pip install -e . -r requirements/colab-g4.lock.txt
python scripts/common/audit_runtime.py
python scripts/common/fetch_run.py --repo m97j/aw-runs-b4 \
  --run-id 20260814-023603--b4v2-playworld-sft-from-p1--s42--c56ed2   # champion, sha-verified
python scripts/common/run_evaluation.py --config configs/protocols/v1/eval_playworld.yaml \
  --adapter-dir runs/<run>/artifacts/final_adapter                     # frozen suites, greedy
```

Protocol v2-IT Unit 1 entrypoints live under `scripts/v2_it/` (`run_v2_it_equivalence_gate.py`, `run_v2_it_eval.py`, `run_v2_it_unit1_grid.py`) with pinned configuration [`configs/protocols/v2_it/unit1_playworld_v1.yaml`](configs/protocols/v2_it/unit1_playworld_v1.yaml). Every number in the v1 tech report maps to a run id in its Appendix A; run artifacts live in `m97j/aw-runs-b4` and `m97j/aw-runs-seeds` (public). The as-run notebooks under `notebooks/protocol_v1/` are the chronological research log, incidents included.

## Status

`v2.0.0` (repository) / **Tech Report v1.3** / **Protocol v2-IT Unit 1 Completed (`2026-12-21`)**.

- **Protocol v1.4:** Closed (documentary correction A-5 / Tech Report v1.3 published). Champion: **B4v2** (two-stage).
- **Protocol v2.0-CLB (Closed-Loop Belief):** Frozen `2026-08-30`; Cycle 1 closed early at reduced exploratory scope by dated amendment ([`v2.4-CLB`](docs/protocols/v2/amendments.md), `2026-12-16`) after zero Cycle-1 checkpoints passed strict Stage-1 adjudication ([`catastrophe_adjudication_v2.md`](docs/protocols/v2/catastrophe_adjudication_v2.md)). Protected §14 canonical distributed RL and unrun arms are recorded explicitly as `not run`.
- **Protocol v2-IT (Inference-Time Computation):** **Unit 1 completed (`2026-12-21`)** — `275 / 275` cells (`82,500` episodes, `100%` independent CPU replay match) reported in [`docs/reports/v2/v2-it-unit1-smc-report.md`](docs/reports/v2/v2-it-unit1-smc-report.md).
- **Planned next tracks:** **v2-AP** (first unit: verifier-grounded online RL on PlayWorld v1), **v2-WE** (world-complexity scaling), and **v3** feasibility diagnostic (`§13` executable hypotheses).

See [`docs/roadmap.md`](docs/roadmap.md) for the full research roadmap.

## Protocols roadmap

Every quantitative claim in this repository is attributable to exactly one
pre-registered protocol, frozen in git before its first canonical run.

| Version | Status | Question | Records |
| --- | --- | --- | --- |
| **v1.4** | closed (v1.3 documentary correction) | Does staged post-training beat direct task tuning in a deterministically verifiable world? Where do DPO and verifier-rewarded RL help or fail? | [`docs/protocols/v1/`](docs/protocols/v1/), [v1.3 report](docs/reports/v1/axiom-world-tech-report-v1.md) |
| **v2.0-CLB** | Cycle 1 closed early (`v2.4-CLB`, `2026-12-16`) | Under partial observability, does explicit belief-state maintenance improve closed-loop success and transition-model knowledge? *(Protected §14 distributed RL and unrun arms recorded `not run`.)* | [`docs/protocols/v2/`](docs/protocols/v2/), [amendments](docs/protocols/v2/amendments.md) |
| **v2-IT (Unit 1)** | **completed (`2026-12-21`)** | With model weights and PlayWorld v1 held fixed, how much competence does sequential Monte Carlo and matched decision-time search buy across post-training recipes? | [`v2_it_unit1_registration.md`](docs/protocols/v2/v2_it_unit1_registration.md), [report](docs/reports/v2/v2-it-unit1-smc-report.md) |

The broader v2 program separates closed-loop interaction (**v2-CLB**),
agent-capability scaling (**v2-AP**), decision-time computation (**v2-IT**),
and world-complexity scaling (**v2-WE**).

See [`docs/roadmap.md`](docs/roadmap.md) for the authoritative roadmap.

Records are layered by protocol version; machinery (`src/`, `tests/`,
`scripts/common/`, `scripts/audits/`) is shared. See
[`docs/protocols/README.md`](docs/protocols/README.md).

## Citation

See `CITATION.cff`. Please cite the tech report (Concept DOI: [10.5281/zenodo.22052148](https://doi.org/10.5281/zenodo.22052148), latest version v1.3) and/or
this repository (`v1.0.0` for the original v1 release tree).

## License

MIT (see `LICENSE`). PlayWorld data is fully synthetic; the Phase-1 mixture
derives from GSM8K and MATH (both MIT-licensed), see the dataset cards.
