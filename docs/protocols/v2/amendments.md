# Protocol v2.0-CLB — Amendment Log

The frozen scientific anchor for this track is [`experiment_protocol_v2.0-CLB.md`](experiment_protocol_v2.0-CLB.md) (frozen `2026-08-30`). The frozen protocol file is never edited in place. Substantive changes, operational amendments, and cycle-closure decisions are recorded below as dated, numbered entries with explicit prior-observation disclosures and scope boundaries ([Protocol Index Rule 2](../README.md); [`docs/roadmap.md`](../../roadmap.md) §3).

---

## Prior development-branch operational amendments (`v2.1-CLB` – `v2.3-CLB`)

Three operational amendments were registered on the unpublished CLB development branch during Cycle-1 preparation and baseline execution. Their full texts and run-level seals remain preserved on that branch and are summarized here for complete lineage continuity:

- **`v2.1-CLB` (`2026-09-27`, SHA-256 `7893a5379aff90b66530acbe7c49370a5cc3881f890a54fd60594942b3a621e7`):** Serving-engine amendment affecting §10.1 only, permitting `HF/PEFT` original-adapter execution under one matched, pinned profile; scientific treatments and parent lineage unchanged.
- **`v2.2-CLB` (`2026-10-01`, SHA-256 `4111146b0929898a092b594c7fb8c297e12fc1b17baea68241cceb67c9d19f0a`):** Fixed-control measurement gate separating complete measurement of unchanged `P0-A`/`P0-B` parents from learned-model compliance.
- **`v2.3-CLB` (`2026-10-09`, SHA-256 `1697fe0aa5dc4edb0e9070e0a89b6df5fde8cc9c62c98b8ea682b07c1d408465`):** Post-observation fixed-control scope amendment selecting a paired, stratified `128`-primary-scenario core for `P0` zero-shot controls and reclassifying `F5` on that reduced core as exploratory; all original `1,650`-row contracts and evidence preserved.

---

## Amendment `v2.4-CLB` (`2026-12-16`) — Early Closure of Cycle 1 at Reduced Scope

**Date:** `2026-12-16`
**Affected sections of `experiment_protocol_v2.0-CLB.md`:** §14 (protected canonical distributed RL stage), §23 (Stage-1 screening and offline champion selection), §30 (Gates `G5`–`G8`), and research-question closure scope (`RQ-A`–`RQ-E`) for Cycle 1 only.
**Governing adjudication anchor:** [`catastrophe_adjudication_v2.md`](catastrophe_adjudication_v2.md) (`clb-catastrophic-audit-v2`, registered `2026-12-15`, strict parent v1.4 binding).
**Exploratory evidence record:** [`../../reports/v2/clb-pre-selection-exploratory-record.md`](../../reports/v2/clb-pre-selection-exploratory-record.md).

### 1. Decision and scientific rationale

Cycle 1 of `v2.0-CLB` is closed early at its current reduced exploratory scope without running additional offline BC arms, champion-selection OOD evaluations, or Cycle-1 online RL.

This closure follows directly from enforcing the unrelaxed parent v1.4 catastrophic-failure constraint ([`../v1/experiment_protocol_v1.md`](../v1/experiment_protocol_v1.md) §6 Stage 1) registered in [`catastrophe_adjudication_v2.md`](catastrophe_adjudication_v2.md) (`clb-catastrophic-audit-v2`):

1. Under Clause C of `clb-catastrophic-audit-v2`, output collapse covers both closed-loop policy outputs and one-step counterfactual (CF) probe outputs (`cf_format_failure_rate > 0.05`).
2. Across every validated quarter of the `P2-B` seed-42 belief-action offline BC trajectory from update `1,163` through update `4,652`, CF probe format failure was `100%` (`CF rollout error == 1.0` across all `821` probes).
3. In addition, late checkpoints (`4,071` on Blackwell and `4,652` on A100 80GB) independently violated §23 Stage 1's behavioral bound (`max_identical_action_streak = 31 > 10`), and update `4,071` fell below the legal-action bound (`0.890 < 0.90`).
4. Consequently, **zero validated `P2-B` checkpoints pass strict Stage-1 eligibility (`eligible = false`)**. Running matched `P1-B`, `P2-A`, and `P1-A` arms or full OOD selection evaluations against a training/prompt pipeline that already exhibits `100%` CF probe format collapse from update `1,163` onward would expend compute without yielding an eligible Cycle-1 champion or a valid counterfactual test (`RQ-A`).

Rather than relaxing the pre-registered catastrophic-failure definition post-observation to force a Cycle-1 selection, Cycle 1 is closed transparently at reduced scope with all prior observations preserved and every unrun component explicitly inventoried below.

### 2. Mandatory prior-observation disclosure (observations known before this amendment)

All experimental observations already known when this amendment was enacted are summarized verbatim from [`clb-pre-selection-exploratory-record.md`](../../reports/v2/clb-pre-selection-exploratory-record.md) and [`catastrophe_adjudication_v2.md`](catastrophe_adjudication_v2.md):

- **Zero-shot frozen parents (`P0`, reduced 128-scenario core):** Both `B4v2` and `A2v2` scored `0/128` episode successes and `0/4,992` schema-valid interaction steps under the closed-loop PO step contract.
- **`P2-B` seed 42 on NVIDIA RTX PRO 6000 Blackwell (updates `582`–`4,071`):**
  - Update `582`: ID success `243/300` (`81.0%`).
  - Updates `1,163`–`4,071`: ID success `282–293/300` (`94.0%–97.7%`), general retention `401–403/500` vs. matched Blackwell base `410/500`, and `CF rollout error = 1.0` (`821` probes, `100%` format failure) at every validated quarter from update `1,163` onward.
  - Update `4,071`: legal action rate `0.890` (`< 0.90`), `max_identical_action_streak = 31` (`> 10`), `207` no-op loop steps.
- **`P2-B` seed 42 on NVIDIA A100 80GB (update `4,652`, `2026-12-11`, mixed-hardware disclosure):**
  - Evaluated on single NVIDIA A100 80GB (`batch = 8`, `kv_blocks = 1280`), where matched A100 base general retention scored `405/500` vs. `410/500` on Blackwell (`31` differing items); ledger flags `status = "verified_quarter_only"`, `mixed_hardware_comparison_requires_disclosure = true`, `canonical_admission_granted = false`.
  - Metrics: ID success `296/300` (`98.7%`), valid trajectories `282/300` (`94.0%`), closed-loop schema validity `1,972/1,972` (`100.0%`), legal action rate `1,871/1,972` (`0.9488`), output truncations `0`, `max_identical_action_streak = 31` (`> 10`), no-op loop steps `90` (`4.56%`), belief F1 `0.6146`, Brier score `0.0460`, `CF rollout error = 1.0` (`821` probes), general retention `401/500` (`-0.8 pp` vs. A100 base `405/500`), verified by independent CPU replay.

### 3. Explicit disposition of protected §14 canonical distributed RL and all registered Cycle-1 components

Per [`docs/roadmap.md`](../../roadmap.md) §3, no registered component of `experiment_protocol_v2.0-CLB.md` is silently dropped, and the **protected §14 canonical distributed RL stage** is explicitly accounted for:

| Protocol component / Gate | Registered scope (`v2.0-CLB`) | Cycle-1 disposition |
|---|---|---|
| `P0-A` / `P0-B` zero-shot baselines (`G4`) | Frozen `B4v2` & `A2v2` zero-shot controls | **Reduced core measured (`128` scenarios each; `0/128` success, exploratory under `v2.3-CLB`)**; full `1,650`-row control sweep **not run** |
| `P2-B` offline BC (seed `42`, `B4v2` parent) | Belief-action BC + full selection evaluation | **Quarter-validation trajectory recorded (exploratory); `0` Stage-1-eligible checkpoints under strict `clb-catastrophic-audit-v2`**; full OOD selection evaluation **not run** |
| `P1-B` offline BC (seed `42`, `B4v2` parent) | Matched action-only control arm | **Not run** |
| `P2-A` & `P1-A` offline BC (seed `42`, `A2v2` parent) | Matched direct-route parent arms | **Not run** |
| Multi-seed offline replication (seeds `43`, `44`) | `3`-seed replication of offline arms | **Not run** |
| Gate `G5` — Offline arms & champion selection (§23) | Eligible offline champion selected across arms | **Closed without eligible champion** (zero checkpoints pass strict Stage 1) |
| Gate `G6` — RL readiness | Variance, curriculum, KL, entropy, distributed smoke | **Not run** |
| **Protected §14 — Canonical distributed RL (`P3`, Gate `G7`)** | **Distributed multi-GPU online RL (`≥ 2` GPUs) from selected offline champion** | **Not run.** Explicitly deferred out of Cycle 1 because prerequisite Gate `G5` yielded no eligible offline champion; never replaced by a single-GPU or reduced substitute |
| Gate `G8` — Final confirmation | Frozen held-out confirmation across all suites | **Not run** |
| Research questions `RQ-A`, `RQ-B`, `RQ-C`, `RQ-D`, `RQ-E` | Confirmatory hypothesis tests | **Unsettled / not tested confirmatory in Cycle 1** |

### 4. Epistemic classification and claim boundaries

1. **Exploratory label:** Every metric recorded in Cycle 1 (`P0` reduced core and `P2-B` seed-42 quarter validations) is strictly classified as **exploratory development evidence**.
2. **Prohibited claims:** Cycle 1 establishes **no** claim regarding belief-state efficacy (`RQ-A`), Phase-1 transfer under partial observability (`RQ-B`), calibrated belief uncertainty (`RQ-C`), closed-loop online RL (`RQ-D`), distributed rollout scaling (`RQ-E`), or completion of protocol gates `G5`–`G8`.
3. **Immutability and retention:** The frozen protocol text (`experiment_protocol_v2.0-CLB.md`), the strict adjudication specification (`catastrophe_adjudication_v2.md`), the exploratory development record (`clb-pre-selection-exploratory-record.md`), and all archived private training/evaluation artifacts remain intact and unedited.
4. **Independence of other v2 tracks:** Closing Cycle 1 of `v2-CLB` affects neither the frozen PlayWorld v1 record nor independent tracks operating on PlayWorld v1 (`v2-IT` and `v2-AP`), which remain strictly separated from `v2-CLB` records and checkpoints.

### 5. Entry prerequisites for any future Cycle 2

Any future second cycle of `v2-CLB` requires a separate, prospective pre-registration committed before Cycle-2 runs begin. Before opening Cycle 2, the following diagnosed Cycle-1 failure modes must be addressed and verified in isolated development checks:

1. **Counterfactual probe format contract:** Isolate and eliminate the cause of `100%` CF probe output-format collapse observed from update `1,163` onward (verifying prompt/training mixture alignment and schema validity on held-out development probes before launching full BC training).
2. **Late-training behavioral loop regression:** Diagnose and prevent the `max_identical_action_streak = 31` no-op loop regression observed at updates `4,071` and `4,652`.
3. **Hardware-profile homogeneity:** Run matched selection evaluations across compared arms under one homogeneous GPU and serving profile (or register an explicit multi-hardware control protocol in advance).
