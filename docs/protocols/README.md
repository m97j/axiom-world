# Protocols — Index and Lineage

Every quantitative claim in this repository is attributable to exactly one
pre-registered protocol. A protocol is frozen in git *before* its first run; the
freezing commit is the protocol's anchor. Post-freeze changes are numbered
amendment entries, never in-place edits.

## Lineage

| Version            | Status | Frozen      | Question it settles                                                                                                                                                                         | Records       |
| ------------------ | ------ | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| **v1.4**     | closed | 2026-07-23  | Does staged post-training (general-reasoning SFT → task SFT) beat direct task tuning in a deterministically verifiable planning world? Where do DPO and verifier-rewarded RL help or fail? | [`v1/`](v1/experiment_protocol_v1.md) |
| **v2.0-CLB** | Cycle 1 closed early (`v2.4-CLB`, 2026-12-16) | 2026-08-30  | Under partial observability, does maintaining an explicit belief state improve closed-loop success and the model's transition knowledge, measured through counterfactual prediction error? (Cycle 1 closed early at reduced exploratory scope; protected §14 canonical distributed RL and unrun arms recorded as `not run`.) | [`v2/`](v2/experiment_protocol_v2.0-CLB.md), [`amendments`](v2/amendments.md) |
| **v2-IT (Unit 1)** | completed (2026-12-21) | 2026-12-16 | With model weights and PlayWorld v1 held fixed, how much competence does sequential Monte Carlo over partial plans buy across post-training recipes at matched decision-time compute? | [`v2_it_unit1_registration.md`](v2/v2_it_unit1_registration.md), [report](../reports/v2/v2-it-unit1-smc-report.md) |
| **v2-AP (Unit 1)** | completed (2026-12-28) | 2026-12-28 | With Phase 1 unchanged and v1 GRPO prerequisites (pass-rate curriculum, parent KL, entropy control, supervised replay, zero-variance filtering) in place, can single-GPU verifier-grounded online RL improve `B4v2` without general-retention or compositional-OOD degradation, and where does it sit on the unified `v2-IT` compute Pareto frontier? | [`v2_ap_unit1_registration.md`](v2/v2_ap_unit1_registration.md), [`A-AP1`](v2/v2_ap_unit1_amendments.md), [report](../reports/v2/v2-ap-unit1-rl-report.md) |
| **v2-AP (Unit 1b)** | completed (2026-12-29) | 2026-12-28 | Across two fresh paired-parent seeds (`43, 44`, pre-calibrated entropy thresholds), does the `BoN(4)` sharpening vs. `BoN(16)` diversity crossover replicate confirmatorily with zero math forgetting, and how does relaxing KL (`0.04 → 0.01`, `400` updates) shift the greedy / diversity / retention Pareto trade-off? | [`v2_ap_unit1b_registration.md`](v2/v2_ap_unit1b_registration.md), [`A-AP1b-1`](v2/v2_ap_unit1b_amendments.md), [report](../reports/v2/v2-ap-unit1b-rl-report.md) |
| **v3-feasibility (Unit 1)** | completed (2026-12-31; feasibility diagnostic, not v3 completion) | 2026-12-31 | On isolated discrete transition-mechanism families with provable passive equivalence (`240` frozen episodes), do executable Python hypotheses improve held-out accuracy, cost-normalized EIG regret, and out-of-family mechanism-shift calibration over direct reasoning, and what gap remains to exact Bayesian active system identification? | [`design note`](v3/v3_feasibility_design_note.md), [`registration`](v3/v3_feasibility_pilot_registration.md), [`amendments`](v3/v3_feasibility_unit1_amendments.md), [report](../reports/v3/v3-feasibility-unit1-report.md) |
| **v3-r (Unit 1)** | completed (2027-01-02; bounded post-training unit, not v3 completion) | 2027-01-01 | When dedicated SFT and exact-verifier/EIG online RL (`V3R-SFT` vs. `V3R-RL`) are trained strictly on six disjoint mechanism families ($\mathcal{H}_{\text{train}}$), do executable hypothesis synthesis and cost-normalized experiment design transfer zero-shot to the four completely unseen frozen `v3-feasibility-unit1` families while preserving shift calibration and `P1` math? | [`design note`](v3/v3_r_unit1_design_note.md), [`registration`](v3/v3_r_unit1_registration.md), [`amendments`](v3/v3_r_unit1_amendments.md), [report](../reports/v3/v3-r-unit1-report.md) |

The current research program is organized under Protocol v2:

- **v2-CLB — Closed-Loop Belief:** observation, belief state, sequential interaction, and verifier-grounded online RL.
- **v2-AP — Agent Capability Scaling:** general-purpose and agent-capability improvements, including Phase-1 and task post-training interventions.
- **v2-IT — Inference-Time Computation:** decision-time computation with the model and world held fixed (outside the canonical v2-CLB comparison).
- **v2-WE — World Extension:** controlled scaling of world complexity while capability is held fixed within each primary comparison.

The `v3.0-CLB` designation used in the earlier frozen documentation is retained
in git history for provenance. It was superseded before canonical experimental
execution by the current `v2.0-CLB` organization.

See [`../roadmap.md`](../roadmap.md) for the full research-program roadmap.

## What each version owns

Records are version-scoped. Machinery is not.

```
docs/protocols/vN/     pre-registration + amendment log
docs/reports/vN/       technical report
docs/experiments/vN/   arm closure notes and post-mortems
configs/protocols/vN/  experiment configurations
scripts/data/vN/       dataset construction for that protocol
scripts/diagnostics/vN/  diagnostics written for that protocol
data/vN/               frozen eval suites and manifests
hf_cards/vN/           model and dataset cards
notebooks/protocol_vN/ as-run notebooks, outputs included

src/                   shared machinery — NOT version-scoped
tests/                 contract tests — NOT version-scoped
scripts/common/        shared utilities — NOT version-scoped
scripts/audits/        always-on integrity audits — NOT version-scoped
```

A diagnostic that proves generally useful is promoted from `scripts/diagnostics/vN/`
to `scripts/audits/`; promotion is a machinery change and is recorded in
`CHANGELOG.md`, not in an amendment.

## Rules

1. **Freeze before run 1.** A protocol document committed after its first run is
   not a pre-registration and must not be described as one.
2. **Amend, never edit.** Every deviation gets a numbered entry with date,
   reason, and what it does and does not affect.
3. **Records are immutable after closure.** A closed record is never edited in
   place; a documentary correction is issued as a new dated version that states
   what it changes and what it does not, and earlier versions remain available.
4. **Claims name their protocol.** A number without a protocol version is not a
   result.
