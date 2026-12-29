# Axiom-World Roadmap

**Status:** Revised 2026-12-29. This is a protocol-level research roadmap (directions, questions, sequencing principles and status labels); it is not a protocol, a registration, a progress log or a results report.

Experimental contracts are maintained in [the protocol index](protocols/README.md); selected, curated findings belong in research and engineering reports. Implementation progress, working notes, execution queues, run counts and costs are not roadmap entries.

## What this project is establishing

Axiom-World investigates whether claims about a language-model agent's competence can be made *checkable*.

The project therefore treats the world, simulator, verifier, evaluation protocol, model lineage, data lineage, and failure record as first-class research artifacts:

* the world the agent acts in is explicitly constructed;
* the simulator defines the authoritative transition dynamics;
* deterministic verification is preferred wherever the target quantity is exactly computable;
* confirmatory evaluation decisions are fixed before the corresponding observations, while exploratory iterations retain exact as-run records;
* model and dataset lineage are cryptographically recorded;
* counterfactual behavior is measured where exact replay is possible;
* inference-time and training-time compute are accounted together where a study compares them, so that a competence gain can be attributed to the computation that produced it;
* failures, null results, and aborted experiments are retained and reported rather than silently discarded.

The long-term research direction is to move from **verifiable plan generation** toward **closed-loop world interaction**, and ultimately toward systems that can represent, construct, and revise executable models of the worlds in which they operate.

The roadmap is organized as research phases rather than as a strictly linear sequence of independent protocols. A phase may contain multiple subtracks with different scientific questions. A roadmap entry is not automatically an active experiment: confirmatory claims require a prospective contract, while exploratory findings must identify their scope and provenance. Existing frozen contracts change only through explicit, dated amendments.

Protocol versions and public release versions are independent. Research cycles retain closure records; meaningful milestones receive curated reports and selected artifacts. A release may draw on one or several protocols. Existing v1 release names, citations and artifacts remain intact.

---

## 1. Track Sequence

| Track | Scientific question | Status |
| --- | --- | --- |
| **v1 — Verifiable Recipe Comparison** | Which post-training recipe transfers to rule-grounded planning, and why? | **Closed.** Two-stage initialization wins on 5 suites × 3 seeds; DPO is approximately null; verifier-rewarded GRPO regresses and its failure mechanism is documented. Three suite descriptions and a Track-A adapter-contract asymmetry were documented in the v1.3 report (§2). |
| **v2 — Closed-Loop World Interaction** | Can a post-trained language model maintain state, act sequentially, and reason under incomplete observation in a verifiable world? | **Current research phase.** |
| **v2-CLB — Closed-Loop Belief** | Does explicit belief-state maintenance improve closed-loop competence and counterfactual transition prediction under partial observability? | **Protocol frozen (2026-08-30); Cycle 1 closed early at reduced exploratory scope (`v2.4-CLB`, 2026-12-16).** Zero Cycle-1 checkpoints passed strict Stage-1 adjudication (`catastrophe_adjudication_v2.md`); protected §14 canonical distributed RL and unrun arms are recorded explicitly as `not run` (§3). |
| **v2-AP — Agent Capability Scaling** | How far can general-purpose reasoning and agent-workflow capability, followed by task post-training, be improved while keeping the world/evaluation axis controlled? | **Units 1 & 1b completed (2026-12-28–29).** Regularized verifier-grounded online RL on PlayWorld v1 across three paired-parent seeds and relaxed-KL scaling ([Unit 1](reports/v2/v2-ap-unit1-rl-report.md), [Unit 1b](reports/v2/v2-ap-unit1b-rl-report.md), consolidated in [Tech Report v2.0](reports/v2/axiom-world-tech-report-v2.md); §4). |
| **v2-IT — Inference-Time Computation** | With the model and the world held fixed, how much competence does computation at decision time buy, and how does it compare with what post-training buys? | **Unit 1 completed (2026-12-21).** Sequential Monte Carlo and matched decision-time search over partial plans on PlayWorld v1 ([registration](protocols/v2/v2_it_unit1_registration.md), [formal note](reports/v2/v2-it-feynman-kac-formal-note.md), [report](reports/v2/v2-it-unit1-smc-report.md); §5). |
| **v2-WE — World Extension** | How does learned capability change as the world becomes longer-horizon, larger, and more interactive? | **Planned.** Not yet protocolized. |
| **v3 — Executable World Models** | Can the model represent, construct, inspect, and revise executable world dynamics whose behavior remains exactly checkable? | **Candidate / later.** Research units (§9) are proposed, not registered. A feasibility diagnostic on executable hypotheses is planned, starting with its design (§13). |

---

## 2. Why v2 Is a Research Phase Rather Than One Experiment

Protocol v1 established a recipe-level result on a fully observable, open-loop PlayWorld.

The strongest result was obtained by the two-stage route:

```text
Base
  ↓
Phase 1: general-reasoning SFT
  ↓
Phase 2: PlayWorld SFT
  ↓
B4v2 champion
```

The direct route remained substantially weaker, while DPO was approximately null and the initial verifier-rewarded GRPO experiments regressed (see the [GRPO closure note](experiments/v1/b6_grpo_closure.md)).

This establishes two important facts.

First, **Phase 1 matters** for the tested task and should not be treated as disposable infrastructure.

Second, v1's environment does not establish whether the model maintains an evolving representation of partially observed world state. The world is fully supplied and each episode is evaluated from a single model output. The [v1 technical report](reports/v1/axiom-world-tech-report-v1.md) therefore deliberately bounds its claims to recipe transfer for rule-grounded planning rather than transition-model acquisition.

v2 therefore separates three axes:

1. **v2-CLB changes the observation and interaction regime.**
2. **v2-AP changes the capability/training regime while controlling the world.**
3. **v2-WE changes the world itself while retaining the established interaction/evaluation contract.**

A fourth track, **v2-IT**, added in this revision, holds the model and the world fixed and changes only the computation spent at decision time (§5). It leaves the frozen CLB protocol, which names the three axes above, unchanged.

These tracks may share infrastructure, but their headline scientific claims must remain attributable to the variable actually changed.

### Known limitation of three v1 evaluation suites (corrected in report v1.3)

The v1 protocol registered, and the v1 report, the repository README and the published model and dataset cards describe, three of the five frozen evaluation suites with held-out axes that the suite and training-data generators and the PlayWorld engine do not implement: the template-OOD suite (registered as unseen world templates with seen rules), the rule-OOD suite (registered as containing at least one unseen rule primitive) and the adversarial suite (registered as hand-written traps). The README and the model card carry the suite labels, and the dataset card repeats the trap description. The protocol's champion-selection rule also uses the adversarial suite for its reward-hacking constraint and the rule-OOD suite as its first tie-breaker.

A documentary correction was published as [technical report v1.3](reports/v1/axiom-world-tech-report-v1.md) (concept DOI `10.5281/zenodo.22052148`), with an appended entry (A-5) in the [v1 amendment log](protocols/v1/amendments.md) for the protocol's suite descriptions (the protocol itself is not edited in place) and updated README and cards. It changes no frozen episode, run or recorded score: the arm-to-arm comparisons were computed on the same frozen episodes and remain as recorded, and what narrows is the held-out axis that these three suites can be said to test. Technical report v1.3 and Amendment A-5 also disclose that Track B carried `modules_to_save: [lm_head, embed_tokens]` (506 saved tensors) whereas Track A (`A1v2`/`A2v2`) trained without `modules_to_save` (504 LoRA tensors), bounding interpretation of the termination contrast. The v1 record's per-suite readings of surface robustness, rule extrapolation and trap avoidance, and the selection criteria that use these suites, are read with these limitations.

---

## 3. v2-CLB — Closed-Loop Belief

### Central question

> Can a language model maintain and exploit an explicit belief about an incompletely observed world while interacting with that world sequentially?

The first v2 experiment therefore changes **observability and interaction**, not general-purpose model capability.

### Primary research questions

**RQ-A — Belief**

Does explicit belief-state emission improve closed-loop task success and counterfactual transition prediction relative to an otherwise matched action-only policy?

**RQ-B — Phase-1 transfer**

Does the two-stage transfer advantage established in v1 survive when the same initialization is evaluated in a partially observable closed-loop environment?

**RQ-C — Calibration**

Can the model express calibrated uncertainty over unobserved state?

**RQ-D — Verifier-grounded online RL**

After incorporating the failure-mode prerequisites identified by the v1 GRPO post-mortem, can verifier-grounded online RL improve the closed-loop policy without unacceptable loss of general or OOD capability?

**RQ-E — Rollout/training scaling**

How does closed-loop RL capability change as simulator interactions, rollout diversity, trajectory count, and training workload increase, and what distributed execution regime is required to sustain that workload?

### Phase-1 and initialization policy in v2-CLB

The **upstream Phase-1 source** is frozen to the v1 `B1v2/P1` run of record.
However, `B1v2/P1` is **not itself the canonical v2-CLB initialization**.

The canonical two-stage initialization entering v2-CLB is the frozen v1
champion endpoint **B4v2**, which already contains:

```text
Base
  ↓
v1 B1v2 / P1 general-reasoning SFT
  ↓
v1 PlayWorld SFT
  ↓
B4v2 frozen champion
  ↓
v2-CLB two-stage branch
```

The matched direct-route initialization is the frozen v1 endpoint **A2v2**:

```text
Base
  ↓
v1 PlayWorld SFT
  ↓
v1 PlayWorld DPO
  ↓
A2v2 frozen direct-route endpoint
  ↓
v2-CLB direct-route control
```

Thus the canonical v2-CLB comparison is:

```text
B4v2  ─┐
       ├──→ matched partial-observability training and evaluation
A2v2  ─┘
```

v2-CLB does **not** attempt to improve or replace the upstream general-purpose
Phase-1 recipe. This is deliberate: RQ-B asks whether the v1 two-stage transfer
result survives a new observation/interaction regime. Changing Phase 1 at the
same time would confound the effect of closed-loop partial observability with the
effect of a stronger upstream capability model.

Phase-1 capability expansion is reserved for **v2-AP**.

Training seeds apply to the trained arms; they do not reseed the frozen v1
parents. Repeated deterministic evaluation of an unchanged parent does not
create independent trained endpoints.

### Status and remaining scope

The [v2.0-CLB protocol](protocols/v2/experiment_protocol_v2.0-CLB.md) was frozen
on 2026-08-30 and remains the unedited scientific anchor of this track,
including the B4v2/A2v2 parent comparison. An exploratory development record
of Cycle 1 is archived in
[the CLB pre-selection exploratory record](reports/v2/clb-pre-selection-exploratory-record.md),
and the deterministic Stage-1 adjudication procedure is registered in
[the catastrophic-failure adjudication procedure](protocols/v2/catastrophe_adjudication_v2.md)
(registered 2026-12-15, strict parent v1.4 binding).

**Cycle 1 closed early (`v2.4-CLB`, 2026-12-16):** Under the unrelaxed Stage-1
adjudication rule, every validated Cycle-1 `P2-B` checkpoint from update
`1,163` through `4,652` failed Clause C (`CF rollout error == 1.0`, 100% CF
probe format failure), and late updates (`4,071`, `4,652`) additionally
violated §23's `max_identical_action_streak <= 10` limit, yielding zero
Stage-1-eligible checkpoints. By dated amendment
([`v2.4-CLB`](protocols/v2/amendments.md)), Cycle 1 closed early at reduced
exploratory scope without relaxing Stage-1 criteria. All recorded Cycle-1
observations are labelled **exploratory**; every unrun registered component —
including `P1-B`, `P2-A`, `P1-A`, seeds 43–44, full OOD selection evaluations,
Gates `G6`–`G8`, confirmatory tests `RQ-A`–`RQ-E`, and the **protected §14
canonical distributed RL stage (`P3`, Gate `G7`)** — is recorded explicitly as
**`not run`**, never silently dropped and never replaced by a single-GPU
substitute. Any future Cycle 2 requires resolving the diagnosed CF probe format
collapse and late-training action-loop regression under a fresh pre-registration.

Any future cycle or protocol change follows these rules:

* It is made by a dated amendment that records what had been observed before it. An implementation file or a roadmap edit does not change the scientific contract.
* Registered work that is not run is recorded as not run, never silently dropped.
* Results whose analysis or scope was decided after the relevant observations, including results from a reduced scope, are labelled exploratory.
* Compared arms keep the same checkpoint-selection procedure and evaluation cadence.
* A contrast at a single training seed is reported as a comparison of trained endpoints, not as a recipe-level result.
* Canonical distributed RL starts only after the stages it depends on: the offline-arm results (gate G5), the selected offline champion it starts from, RL readiness (gate G6) and a registered workload. No single-GPU or reduced substitute is reported as its result.

Operational choices that the frozen text does not fix, such as history window,
observation visibility, horizon, belief supervision, counterfactual-probe
fairness, RL workload and statistical aggregation, are recorded explicitly
before the runs or analyses that depend on them. A development profile is not
their canonical freeze, and a choice that changes the scientific contract
requires an amendment.

---

## 4. v2-AP — Agent Capability Scaling

v2-AP is the explicit successor to the capability-improvement portion of the former v2a plan.

Its purpose is not merely to maximize the PlayWorld score. It asks how improvements in general-purpose reasoning and agent workflow capability affect downstream closed-loop/task competence.

### Central question

> How much capability can be gained by improving the general-purpose post-training stack while keeping the downstream world and evaluation contract sufficiently controlled to attribute the improvement?

### Phase-1 capability axis

The current v1 Phase-1 intervention is deliberately small and math-centric:

```text
GSM8K       0.6
MATH        0.4
```

with approximately 8,000 training records and a frozen general-retention holdout. The v1 report explicitly characterizes this as a transfer intervention rather than a frontier general model.

v2-AP may therefore investigate:

* harder mathematical reasoning;
* broader scientific reasoning;
* formal and symbolic reasoning;
* verified code generation;
* structured JSON generation;
* function/tool calling;
* API-use workflows;
* retrieval/search workflows;
* longer-context training;
* long-context data construction;
* improved instruction-following;
* planning and decomposition;
* verifier-grounded reasoning;
* appropriate online RL;
* improved reward functions;
* improved objective/loss design;
* curriculum learning;
* replay and regularization;
* data mixture and data-quality effects.

These are **candidate research axes**, not automatically pre-registered interventions.

Each major intervention must be separately specified so that:

```text
Phase-1 capability
        ↓
Phase-2 task adaptation
        ↓
downstream competence
```

can be distinguished from:

```text
unchanged Phase-1
        ↓
better Phase-2 training
        ↓
downstream competence
```

### Required control principle

A stronger Phase-1 checkpoint must not be silently substituted for the v1 checkpoint in later experiments.

The v1 checkpoint remains the historical baseline.

A v2-AP checkpoint becomes a **new capability baseline** only after its own protocol is frozen and its provenance is recorded.

### Sub-axes

v2-AP should eventually separate at least three levels:

#### AP-1 — General-purpose capability

Improve Phase 1 while evaluating general retention and general reasoning capability independently of PlayWorld.

#### AP-2 — Agent workflow capability

Add structured outputs, tool/function calls, retrieval/API workflows, coding, and multi-step tool-use behavior.

#### AP-3 — Downstream transfer

Measure whether these improvements transfer to the fixed PlayWorld / closed-loop environment.

The purpose is to prevent a PlayWorld score increase from being automatically interpreted as evidence that the general-purpose model became better.

### First unit (Pre-registered 2026-12-28): verifier-grounded online RL on the v1 PlayWorld

The first v2-AP unit ([pre-registration](protocols/v2/v2_ap_unit1_registration.md)) returns to the question that the v1 GRPO arms left open: once the prerequisites named by the v1 post-mortem are in place, can verifier-grounded online RL improve the v1 two-stage champion on the v1 PlayWorld without unacceptable loss of general or OOD capability? The v1 record places these prerequisites outside the v1 protocol and lists them as future work ([v1 technical report](reports/v1/axiom-world-tech-report-v1.md)): a diversified prompt pool with a curriculum, here ordered by the parent's pass rate; KL regularization toward the supervised parent; entropy control; and supervised replay. The v1 report carries them forward into the CLB protocol, whose RL arm includes them; this unit applies them to task post-training in the v1 PlayWorld, outside that comparison.

* Phase 1 is unchanged and only task post-training changes, so the unit sits on the "unchanged Phase-1 → better Phase-2 training" side of the distinction above; general retention is measured beside task competence.
* Reward-group variance and policy entropy are monitored throughout, with stop rules fixed before the run.
* The rollout workload will be registered before the main run, and that workload, not model size, sets the number of GPUs (§8).
* Results are compared with the recorded v1 GRPO endpoints on the frozen v1 suites, read with the limitation described in §2, and quality is reported against rollouts, updates and accelerator time.
* The unit may share infrastructure with the CLB protocol's protected canonical distributed RL stage (§7). It is not that protocol's RL development, its RL-readiness gate G6 or its canonical RL, and no setting chosen in it enters the CLB protocol except through that protocol's own development stage or a dated amendment. Its records are kept separate from CLB records and are never reported as CLB evidence for RQ-D or RQ-E or as completion of that protocol's gates G6 or G7.

Verifier-rewarded reinforcement learning of language models, and the loss of learning signal when every sampled answer to a prompt passes or every one fails, are known in prior work. The unit is framed as a replication and extension in this world and makes no novelty claim; it will be registered before its runs.

References: [HybridFlow / verl](https://arxiv.org/abs/2409.19256) (Sheng et al., EuroSys 2025); [DAPO](https://arxiv.org/abs/2503.14476) (Yu et al., 2025); [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) (Liu et al., COLM 2025); [SkyRL-Agent](https://arxiv.org/abs/2511.16108) (Cao et al., 2025).

---

## 5. v2-IT — Inference-Time Computation

### Central question

> With the model and the world held fixed, how much competence does computation at decision time buy, and how does it compare with what post-training buys?

v2-IT changes neither the model nor the world. It varies only the computation spent when the agent decides, so its effects stay separate from observability (CLB), capability (AP) and the world (WE). It starts on the v1 PlayWorld, which is fully observable and open-loop; its endpoints are frozen, and its evaluation suites and verifier are public.

### First unit (Pre-registered 2026-12-16; completed 2026-12-21): sequential Monte Carlo over partial plans

The first unit evaluates sequential Monte Carlo and matched decision-time search over partial plans on the v1 PlayWorld
([pre-registration](protocols/v2/v2_it_unit1_registration.md);
[companion Feynman–Kac formal note](reports/v2/v2-it-feynman-kac-formal-note.md);
[technical report](reports/v2/v2-it-unit1-smc-report.md)).

* **Potentials** are computed only from information the agent is given: validity of the output prefix against the plan grammar, legality of the action prefix by replay in the authoritative engine, and the terminal verifier. A potential derived from a classical planner is reported only as a labelled privileged upper reference (§11).
* **Comparisons** are made at matched per-query compute against greedy decoding, grammar-constrained decoding, best-of-N sampling with verifier selection and legality-pruned beam search.
* **Models** are frozen v1 endpoints trained from the same base model by supervised fine-tuning, preference optimization and verifier-rewarded RL, with an untuned instruct model of the same family as a reference. Each endpoint is reported as a separate fixed-model stratum; the unit trains no model.
* **Compute** per query is reported as tokens, accelerator time and verifier calls. The one-time training compute of each endpoint is reported beside it as a separate line, with the number of queries at which added inference compute matches the training compute it is compared with.
* **Data.** Settings are tuned on training-family prompts only. The frozen v1 suites are used once, for the comparison fixed in the registration, and are read with the limitation described in §2.
* **Registration.** Design, splits, compute grid, predictions and analysis are pre-registered in [`docs/protocols/v2/v2_it_unit1_registration.md`](protocols/v2/v2_it_unit1_registration.md) (§10) prior to the unit's first run, tuning runs included.

Its questions include whether the sampling distribution of the supervised endpoint already contains passing plans that verifier-rewarded RL failed to reinforce, and whether the entropy collapse documented for the v1 RL endpoint removes the gain that decision-time computation gives the other endpoints.

A formal note inside the unit restates the group-relative advantage of verifier-rewarded GRPO and the weights of sequential Monte Carlo in one Feynman–Kac notation for exact binary verifiers, derives when a sampled group carries no reward variance and when a particle set degenerates, and audits these predictions against the recorded v1 GRPO runs. It is a restatement and audit, not a new method.

The frozen CLB protocol places test-time optimization as a substitute for training outside its scope (its §22), so this track never enters the CLB comparison, and its records are kept separate from CLB records. A decision-time procedure studied here is not applied inside another track's comparison unless that track's protocol specifies it. Later units, each registered separately, may carry the question to the closed-loop, partially observed world after the CLB champion selection, on separately generated episodes; none uses the CLB protocol's frozen evaluation suites before that protocol's own evaluation of them.

Inference-time steering of language models and agents, including sequential Monte Carlo, is established in prior work. The unit is framed as a replication and extension in an exactly verifiable world and makes no novelty claim.

References: [Sequential Monte Carlo Steering of Large Language Models using Probabilistic Programs](https://arxiv.org/abs/2306.03081) (Lew et al., 2023); [Syntactic and Semantic Control of Large Language Models via Sequential Monte Carlo](https://arxiv.org/abs/2504.13139) (Loula et al., ICLR 2025); [Self-Steering Language Models](https://arxiv.org/abs/2504.07081) (Grand et al., COLM 2025); [Rollout Roulette](https://arxiv.org/abs/2502.01618) (Puri et al., NeurIPS); [The Limits of Inference Scaling Through Resampling](https://arxiv.org/abs/2411.17501) (Stroebl et al., 2024); [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837) (Yue et al., NeurIPS); [Unifying Inference-Time Planning Language Generation](https://arxiv.org/abs/2505.14763) (Kagitha et al., 2025); [Power-SMC](https://arxiv.org/abs/2602.10273) (Azizi et al., 2026); [Reject, Resample, Repeat](https://arxiv.org/abs/2603.07887) (Golowich et al., 2026); [Agentic Monte Carlo](https://arxiv.org/abs/2606.05296) (Hwang et al., ICML 2026); [Risk-Calibrated Proposal Transport for Finite-Particle Diffusion Steering](https://arxiv.org/abs/2610.04171) (Lee et al., 2026).

---

## 6. v2-WE — World Extension

v2-WE addresses the environmental scaling axis.

Candidate extensions include:

* longer interaction horizons;
* larger state spaces;
* richer spatial layouts;
* additional persistent state;
* additional action types;
* NPC or environment entities;
* richer state transitions;
* more complex task dependencies;
* stronger partial observability;
* a second observation channel: the same PlayWorld states rendered as images beside the text observation, for multimodal agents;
* families of transition mechanisms that stay observationally equivalent until an intervention separates them (shared with the §13 diagnostic);
* richer narrative/event structure;
* eventually more general 2-D environments.

Each major extension should be introduced as a separately frozen evaluation axis rather than modifying the original benchmark in place. A rendered observation channel changes the world side only; evaluating an agent that reads it is an optional modality intervention under §13, taken up for a measured observation bottleneck, and the agent stays fixed across channels for the primary comparison (§7).

The v2-CLB simulator and step contract are intended to serve as the infrastructure for these extensions.

---

## 7. Relationship Between v2 Subtracks

| Subtrack | Primary change | Main scientific question |
| --- | --- | --- |
| **v2-CLB** | Observation + interaction regime | Can the agent maintain and use a belief about an incompletely observed world? |
| **v2-AP** | General capability + post-training | How much can general reasoning and agent workflow capability be improved and transferred? |
| **v2-IT** | Decision-time computation (model and world fixed) | What does computation at decision time buy, and at what compute cost? |
| **v2-WE** | World complexity | Does the resulting capability survive increasingly complex worlds? |

The tracks may share:

* simulator infrastructure;
* verifier infrastructure;
* data-generation machinery;
* checkpoint formats;
* rollout infrastructure;
* evaluation tooling.

They must not silently share **scientific interventions**.

### Cross-track inheritance and control rule

Shared infrastructure may be reused across v2 subtracks, but **checkpoint or
dataset reuse does not silently redefine the scientific baseline**.

#### v2-CLB → v2-AP

The frozen v1/v2-CLB initialization remains a historical control. If v2-AP
introduces a stronger Phase-1 checkpoint, downstream transfer must include a
matched control using the previous frozen parent under the same downstream
training and evaluation conditions.

A v2-AP checkpoint becomes a new capability baseline only after its own protocol
has been frozen, completed, and its lineage has been recorded.

#### v2-AP → v2-WE

When world complexity is changed, **agent capability is held fixed for the
primary world-complexity comparison**. If both a historical v2-CLB checkpoint
and a later v2-AP checkpoint are evaluated, they are reported as separate
fixed-agent strata rather than pooled into one effect.

Training data introduced specifically for a new world-complexity condition must
not be incorporated into an older frozen-world comparison.

#### Data inheritance

Frozen evaluation data are never promoted into training data. Training datasets
may be reused only when their exact fingerprints and scientific roles are
unchanged. Any enriched, regenerated, or reweighted dataset is a new intervention
and requires an appropriate matched control when used in a causal comparison.

In short:

```text
checkpoint reuse     ≠ automatic baseline replacement
infrastructure reuse ≠ scientific-intervention reuse
dataset reuse        ≠ permission to mutate a frozen artifact
```

---

## 8. Multi-GPU Principle

Multi-GPU is not introduced merely to satisfy an engineering credential.

At the Qwen3-8B + LoRA scale, ordinary Phase-1 SFT and offline behavior cloning do not intrinsically require multi-GPU model parallelism.

Therefore:

```text
Phase 1 SFT              → single GPU baseline
Phase 2 offline SFT/BC   → single GPU baseline
small RL development     → single GPU allowed
canonical online RL      → distributed multi-GPU
```

The canonical multi-GPU requirement arises from the **scale of closed-loop RL**, including:

* many concurrent trajectories;
* longer interaction horizons;
* larger rollout pools;
* simulator concurrency;
* repeated verifier evaluation;
* counterfactual probes;
* repeated policy updates.

The objective is therefore:

```text
research workload scaling
        ↓
rollout/simulator bottleneck
        ↓
parallel execution
        ↓
distributed RL
```

rather than:

```text
artificially larger model
        ↓
forced multi-GPU
```

### Registered and planned distributed execution

The CLB protocol registers its canonical online-RL stage as distributed
execution on at least two GPUs and designates that stage as protected; it
starts only after the stages it depends on (§3).

v2-AP's first unit, verifier-grounded online RL on the v1 PlayWorld (§4),
depends on none of those stages. Its development stage runs on one GPU, as the
principle above allows. Its rollout workload will be registered before the main
run, and that workload, not model size, sets the number of GPUs. If one GPU
suffices for the registered workload, the unit runs on one GPU; a multi-GPU run
is then made only as a separately labelled systems characterization that meets
the rules below, and it is not part of the unit's result. The unit is not the
CLB protocol's canonical distributed RL and is never reported as such.

### Systems characterization outside the CLB comparison

A separately labelled systems characterization may use Axiom-World models,
public data and the deterministic verifier as its workload. Such a study:

* addresses a question about the project's own evidence or about the configuration of its future canonical distributed RL that one GPU cannot answer (for example, whether verifier-scored outcomes are invariant to the parallel layout), and states its predictions before it runs;
* reports systems quantities (throughput, memory, communication share, save-and-restore behavior, cost per useful token or rollout) together with the quality checks needed to interpret them;
* never changes the canonical single-GPU configuration of the CLB comparison;
* is labelled as a systems characterization wherever it is published, and its records are kept separate from CLB records;
* is never reported as CLB evidence (including RQ-E or the online-RL arm P3), as completion of the CLB protocol's gates G6 or G7, or as a substitute for canonical distributed RL;
* makes no efficacy claim about belief states, post-training recipes or RL.

A workload made heavier only so that it needs sharding, such as full-parameter
training where the project's recipe uses LoRA, is not published as an
Axiom-World study.

This extends the v1 report's rule for systems measurements: they are secondary
systems results, not evidence for the belief-state hypothesis. Until canonical
distributed RL has run, the project claims no distributed or multi-GPU result
for v2-CLB.

---

## 9. v3 — Executable World Models

v3 is reserved for a qualitatively different representation-level question:

> Can a model construct, inspect, modify, and execute representations of world dynamics whose behavior can be compared against an authoritative simulator?

Possible intermediate representations include:

* programmatic geometry;
* SVG/vector-based environments;
* structured world descriptions;
* executable transition rules;
* world-models-as-code.

The closed-loop infrastructure established in v2 is a prerequisite because executable world representations are only scientifically meaningful when their predicted dynamics can be executed and compared against an authoritative transition system.

### Candidate v3 research units

The v3 direction is refined into three **proposed research units**. They are
candidates, not registered studies:

* **V3-R — Executable representation:** infer or generate transition descriptions; compare validity, held-out dynamics, interventions and rollouts against an authoritative simulator and matched predictive baselines.
* **V3-F — Specification fidelity:** distinguish generated programs, behaviorally faithful extracted specifications, and specifications supported by interventions on the learned model's internal computation.
* **V3-C — Verified control and revision:** compare direct policies, runtime-guarded policies and specification-mediated control, including violations, latency, state restoration and revision costs.

Each unit needs an information-access contract, baselines, evidence boundaries
and a versioned protocol before confirmatory experiments. Oracle rule access
must be declared. A proved property applies to its specified object and
assumptions; it does not establish all neural predictions or real-world
transfer.

These proposals preserve AP as the capability axis and WE as the world axis.
They add no from-scratch architecture, new modality or new world rules to the
frozen CLB study. Stable execution and lineage contracts are prerequisites for
meaningful v3 evaluation; completing every optional AP or WE experiment is not.
A separately labelled feasibility study can be considered once those
dependencies exist, and it is not reported as completion of v3. The first one
planned, a diagnostic on executable hypotheses, is described in §13.

The historical protocol name `v3.0-CLB` denotes today's `v2.0-CLB`, not this
future v3.

---

## 10. Protocol Discipline

A roadmap item is not a protocol.

The project distinguishes:

1. **Roadmap** — research direction identified; experimental design open.
2. **Draft protocol** — design sufficiently specified for internal review.
3. **Pre-registered protocol** — design committed to this repository before the relevant experiment (not a filing with an external registry).
4. **Frozen protocol** — post-freeze changes require explicit amendments and versioning.

A protocol committed after its first run is not a pre-registration of that run,
and a freeze made after observing results is an as-run record, not a
pre-registration.

Current status:

```text
v1       → completed / closed; three suite descriptions corrected (report v1.3, Amendment A-5)
v2       → active research phase
v2-CLB   → protocol frozen 2026-08-30 / Cycle 1 closed early at reduced exploratory scope (Amendment v2.4-CLB, 2026-12-16); protected §14 distributed RL and unrun arms recorded as not run
v2-AP    → Unit 1 pre-registered 2026-12-28 (regularized verifier-grounded online RL on PlayWorld v1)
v2-IT    → Unit 1 pre-registered 2026-12-16 and completed 2026-12-21 (PlayWorld v1 SMC; technical report published)
v2-WE    → planned / not protocolized
v3       → candidate / later; units proposed, not registered; feasibility diagnostic planned (design first)
```

No future subtrack should be described as pre-registered unless its protocol was committed before the relevant experiment, or as frozen before its freeze.

The header of the frozen v2.0-CLB protocol file retains a pre-freeze sentence
("It has not yet been frozen") next to its FROZEN status, freeze date and
freeze commit. The explicit status, date and commit govern, and the frozen file
is not edited in place.

---

## 11. Longitudinal Experimental Invariants

Across future protocols:

* the deterministic simulator remains authoritative where exact computation is possible;
* learned judges do not control headline metrics;
* evaluation sets and confirmatory decisions are frozen before the relevant training and observations;
* dataset lineage is fingerprinted;
* model lineage is SHA-verified;
* failed and negative experiments remain part of the record;
* corrections to closed records are dated and versioned, and earlier versions remain available;
* historical checkpoints are never silently replaced;
* a stronger model is not substituted into an old experiment without explicit protocol treatment;
* arms compared in one contrast share their checkpoint-selection procedure and evaluation cadence;
* privileged controls (a planner-derived potential, lookahead in the true simulator) are labelled upper references and are never presented as competing methods;
* world-complexity changes are separated from training-capability changes;
* Phase-1 capability changes are separated from Phase-2 task-training changes;
* compute scaling is reported with quality and resource consumption;
* inference-time and training-time compute are reported together where a comparison involves both;
* distributed systems measurements are distinguished from efficacy claims.

---

## 12. Current Recommended Sequence

With `v2-CLB` Cycle 1 closed early at reduced exploratory scope (`v2.4-CLB`,
2026-12-16) and **v2-IT Unit 1** (`2026-12-21`) plus **v2-AP Units 1 & 1b**
(`2026-12-28`–`2026-12-29`) completed on PlayWorld v1 and consolidated in
[Technical Report v2.0](reports/v2/axiom-world-tech-report-v2.md) (separate
Zenodo Concept DOI `10.5281/zenodo.25741071` / v2.0 `10.5281/zenodo.25741072`,
continuing v1), the next planned
research unit is the **§13 v3 executable-hypothesis feasibility diagnostic**
(starting with its design note and prior-work map). Any future `v2-CLB` Cycle 2
begins only under a fresh pre-registration after resolving the diagnosed
Cycle-1 CF probe format collapse and late-training action-loop regression
(`docs/protocols/v2/amendments.md`). Each study is closed before its scope
expands, and the repository's fit for a new question is reviewed before that
question is taken up (§13).

```text
v1
│
│ Fully observable
│ Open-loop
│ Recipe comparison
│
▼
v2 — Closed-Loop World Interaction
│
├── v2-CLB
│     B4v2 / A2v2 frozen v1 endpoint initializations
│     Partial observability
│     Belief state
│     Counterfactual prediction
│     Closed-loop RL
│     Canonical distributed RL
│
├── v2-AP
│     Phase-1 general capability scaling
│     Agent workflow scaling
│     Phase-2 transfer
│     RL / curriculum / data scaling
│     First unit: verifier-grounded online RL on the v1 PlayWorld
│
├── v2-IT
│     Frozen endpoints; model and world fixed
│     Decision-time computation at matched compute
│     Exact potentials from information the agent is given
│     Inference and training compute accounted together
│
└── v2-WE
      Longer horizons
      Larger state spaces
      Richer interactions
      NPC/environment dynamics
      Harder partial observability
│
▼
v3
│
├── structured world representations
├── programmatic geometry / SVG
├── executable dynamics
├── world-models-as-code
└── executable hypotheses and discriminating experiments (feasibility diagnostic planned, §13)
```

This sequence deliberately preserves causal separation:

```text
v2-CLB:
"What happens when the world becomes partially observable?"

v2-AP:
"What happens when the agent becomes more capable?"

v2-IT:
"What does computation at decision time buy when the model and the world are fixed?"

v2-WE:
"What happens when the world becomes more complex?"

v3:
"What happens when the model itself represents the world's dynamics?"
```

Each study changes one axis and holds the others fixed.

---

## 13. Research Direction: Executable Hypotheses and Discovery

This section proposes future scope. It does not amend frozen v2-CLB files,
register AP, WE or v3 experiments, authorize runs, or replace historical
parents.

### Scientific reasoning within the existing axes

Scientific reasoning does not require a new track. The existing separation of
tracks is preserved: AP may study general scientific reasoning or
experiment-selection capability with the world axis controlled; WE may introduce
independently controlled changes in world complexity; v3 may test executable
hypotheses about unknown transition mechanisms, their prediction fidelity,
discriminating interventions and evidence-based revision.

Completing every optional AP and WE treatment is not a prerequisite for a
separate v3 feasibility study. Its actual dependencies are reliable execution,
lineage, observation boundaries and a frozen evaluation contract. A minimal
feasibility study must not be reported as completion of v3.

### First question: a v3 feasibility diagnostic (Planned)

The first question is planned as a v3 feasibility diagnostic: when two
mechanisms fit the available observations, can the model express both as
executable hypotheses and select a cost-effective experiment that distinguishes
them? The evaluator may know the mechanism; the actor must not be given it
through prompts, logs, generated code, or an adapter. The first step is a design
note with a map of prior work; a pilot follows only under its own registration.

The diagnostic uses families of transition mechanisms that stay observationally
equivalent until an intervention separates them. They are defined in a separate
module, so the v1 world and the frozen CLB study are unchanged. For such
families, the posterior over the declared hypotheses and the expected
information gain of each candidate experiment can be computed exactly by
enumeration; these exact quantities are the references against which the
actor's beliefs and experiment choices are scored. Sequential Monte Carlo over
hypotheses is one optional actor design.

Measure prediction on held-out interventions, identification or calibrated
uncertainty over observationally equivalent hypotheses, experiment cost, regret
against the information-gain reference, and failure under mechanism shift.
Compare with random experiments, fixed experiment sequences, a suitable
system-identification or active-learning method, the same model without
executable hypotheses, and an explicitly privileged oracle control. Program
syntax validity and plausible explanations are insufficient outcomes.

This is a diagnostic, not a discovery claim. Language-model agents that propose
and test hypotheses, benchmarks for automated experimental design and model
discovery, and agents that write world models as code already exist — such as
Model Discovery Agent, "Beyond Accuracy", Bayesian Model Discovery with
Language Models, ModelSMC, BoxingGym, SciGym, WorldCoder, PoE-World,
AutumnBench, and Piriyakulkij et al. — and the question itself has been posed
in prior work. The design note positions the diagnostic against them; what it
can add is a controlled world with an exactly solvable reference. Toy mechanism
recovery is a bounded discovery benchmark, not a claim of a new natural law. A
later real-science study needs domain-valid data, domain baselines, appropriate
validation, and a clear distinction between simulation and evidence about the
physical system. Any study in this direction begins with a review of existing
benchmarks for automated experimentation and discovery and positions itself
against them; this roadmap makes no novelty claim.

References: [WorldCoder](https://arxiv.org/abs/2402.12275) (Tang et al., 2024); [Doing Experiments and Revising Rules with Natural Language and Probabilistic Reasoning](https://arxiv.org/abs/2402.06025) (Piriyakulkij et al., 2024); [BoxingGym](https://arxiv.org/abs/2501.01540) (Gandhi et al., 2025); [PoE-World](https://arxiv.org/abs/2505.10819) (Piriyakulkij et al., 2025); [SciGym](https://arxiv.org/abs/2507.02083) (Duan et al., 2025); [AutumnBench](https://arxiv.org/abs/2510.19788) (Warrier et al., 2025); [A Probabilistic Framework for LLM-Based Model Discovery](https://arxiv.org/abs/2602.18266) (Wahl et al., 2026); [Model Discovery Agent](https://arxiv.org/abs/2608.09696) (Murphy, 2026); [Bayesian Model Discovery with Language Models](https://arxiv.org/abs/2610.25747) (Yuh et al., 2026); [Beyond Accuracy](https://arxiv.org/abs/2611.29467) (Kuroki et al., NeurIPS 2026).

### Project identity and optional modalities

Axiom-World's durable research role is explicit knowledge, reasoning,
hypotheses and executable representations. This role is not a permanent
commitment to a pretrained base model or to language-only input.

SVG and programmatic geometry are possible representations and inspection tools;
better rendering is not the main success criterion. Additional modalities, a
different base model, or a learned encoder are optional interventions motivated
by a measured observation or reasoning bottleneck. No multimodal architecture is
committed or frozen by this roadmap.

### Optional model-internal research

Mathematical analysis, compression, structured editing and topology-informed
methods can be investigated when they yield a specific falsifiable intervention.
Specify whether a method uses weights only, calibration inputs, activations,
gradients, finetuning or external supervision; "without retraining" does not
mean "without data". Include calibration, search and verification in total cost.

An exactly function-preserving reparameterization does not improve the unchanged
input-output function, although efficiency can enable a different inference
budget. Approximate pruning or editing requires retention and generalization
tests. For topology-based methods, state the object, metric or filtration,
invariant or statistic, parameterization dependence, and the concrete edit it
determines. Compare with appropriate simpler pruning, low-rank or
calibration-based methods. Describing a representation as topological is not
evidence of improved reasoning.

This is a separately controlled branch, not a prerequisite for scientific
reasoning or a promise of data-free general capability improvement.

### Integration and continuation criteria

Begin with typed observation, hypothesis, experiment and evidence interfaces
between components. Add a shared latent space, cross-model adapter, joint
training or distillation only when it improves held-out prediction, intervention
or control over explicit-interface baselines at accounted total cost. Preserve
component-level evaluation, historical checkpoints, negative results and task
retention.

Long-term continuity belongs to the research questions and reusable evidence,
not to a fixed architecture or a predetermined combination of systems. Close
each study before expanding its scope, and review whether the repository still
serves a new question before taking it up; units outside the CLB comparison
follow §12.

References: [SparseGPT](https://proceedings.mlr.press/v202/frantar23a.html)
(Frantar and Alistarh, ICML 2023);
[Zeroth-Order Topological Insights into Iterative Magnitude Pruning](https://arxiv.org/abs/2206.06563)
(Balwani and Krzyston, 2022).
