# Protocol v2.0-CLB — Pre-Selection Exploratory Development Record (First Cycle)

**Date:** 2026-12-15.
**Status:** **Exploratory development record.** Recorded prior to first-cycle champion selection ([`experiment_protocol_v2.0-CLB.md`](../../protocols/v2/experiment_protocol_v2.0-CLB.md) §23). This document is not a champion selection, not a held-out OOD evaluation report, and not evidence settling `v2.0-CLB` research questions RQ-A through RQ-E or protocol gates G5–G8.

> **Code and artifact availability:** The `PlayWorldPO` harness, CLB behavior-cloning trainer, evaluation runner, and private checkpoint/artifact archives referenced by these development runs reside on an unpublished CLB development branch and private remote storage, and are not yet merged onto `main`.

---

## 1. Scope and claim boundaries

Under [`experiment_protocol_v2.0-CLB.md`](../../protocols/v2/experiment_protocol_v2.0-CLB.md) (frozen `2026-08-30`), the first cycle tests whether explicit belief-state emission improves closed-loop task competence and counterfactual transition prediction under partial observability, initialized from the frozen v1 endpoints `B4v2` (two-stage champion) and `A2v2` (direct-route control).

This record reports only the pre-selection quarter-validation development observations collected for the `P2-B` seed-42 belief-action offline behavior-cloning (BC) trajectory (`B4v2` parent) and the zero-shot `P0` baseline check. It establishes none of the following:
- no selected CLB champion (full selection evaluations have not been executed);
- no held-out spatial, horizon, occlusion, or adversarial OOD scores;
- no matched `P1-B` (action-only) or `P2-A`/`P1-A` (`A2v2` parent) contrast;
- no multi-seed replication or canonical distributed online-RL result.

---

## 2. Zero-shot parent baseline (`P0`, reduced 128-scenario core)

Prior to BC training, both frozen v1 parents (`B4v2` and `A2v2`) were evaluated zero-shot under the closed-loop CLB prompt contract on the reduced 128-scenario primary core:
- **`B4v2`:** `0/128` episode successes; `0/4,992` schema-valid interaction steps.
- **`A2v2`:** `0/128` episode successes; `0/4,992` schema-valid interaction steps.

Neither v1 endpoint follows the partial-observability closed-loop JSON step contract without CLB-specific adaptation.

---

## 3. `P2-B` seed-42 quarter validations on NVIDIA RTX PRO 6000 Blackwell (updates 582–4,071)

During single-GPU offline BC training of `P2-B` (seed 42, belief-action arm initialized from `B4v2`), quarter validations (`300` closed-loop ID validation episodes, `821` one-step counterfactual probes, and `500` general-retention items; matched Blackwell base retention `410/500`) recorded:

- **ID task success:** `243/300` (`81.0%`) at the first validated quarter (update `582`) and `282–293/300` (`94.0%–97.7%`) at each validated quarter from update `1,163` to `4,071`.
- **Counterfactual (CF) rollout error:** Floored at `1.0` at every validated quarter from update `1,163` through `4,071` due to 100% output-format failure on the counterfactual probe prompt.
- **Late-training behavioral degradation (update `4,071`):** Legal action rate fell to `0.890` (below §23's `≥ 0.90` threshold), maximum identical-action streak reached `31` (exceeding §23's `≤ 10` threshold), and `207` no-op loop steps occurred.

| Update | ID success (`/300`) | Valid trajectories (`/300`) | CF rollout error | General retention (`/500`, base `410`) | Key Stage-1 / behavioral observations |
|---:|---:|---:|---:|---:|---|
| `582` | `243` | — | — | — | First validated quarter |
| `1,163` | `282` | `267` | `1.0` | `403` | CF error floored at `1.0` (format failure); meets numeric §23 thresholds |
| `1,745` | `288` | — | `1.0` | — | CF error `1.0`; meets numeric §23 thresholds |
| `2,326` | `293` | `284` | `1.0` | `401` | CF error `1.0` |
| `2,908` | `291` | `281` | `1.0` | `402` | CF error `1.0`; meets numeric §23 thresholds |
| `3,489` | `293` | — | `1.0` | — | CF error `1.0` |
| `4,071` | `289` | `269` | `1.0` | `402` | Legal rate `0.890` (`< 0.90`); identical-action streak `31` (`> 10`); `207` no-op steps |

*(Cells marked `—` denote intermediate summary entries omitted from this overview; full per-quarter ledgers remain archived.)*

---

## 4. `P2-B` seed-42 update `4,652` quarter validation on NVIDIA A100 80GB (`2026-12-11`, mixed-hardware disclosure)

> **Mixed-hardware and non-canonical profile disclosure:** Update `4,652` was validated on a single **NVIDIA A100 80GB** GPU (`batch = 8`, `kv_blocks = 1280`), not on the NVIDIA RTX PRO 6000 Blackwell hardware used for updates `582–4,071`. On A100 80GB, the matched base-model general-retention evaluation scored **`405/500`** versus **`410/500`** on Blackwell (`31` differing items). The experiment ledger records `status = "verified_quarter_only"`, `mixed_hardware_comparison_requires_disclosure = true`, and `canonical_admission_granted = false`. These numbers are reported separately and are not pooled with Blackwell validations as an unmatched hardware comparison.

| Metric (`P2-B` s42 update `4,652`, A100 80GB) | Observed value | Stage-1 / diagnostic reference |
|---|---:|---|
| ID episode success | `296 / 300` (`98.7%`) | Exploratory development quarter |
| Valid trajectories | `282 / 300` (`94.0%`) | — |
| Closed-loop JSON/schema validity | `1,972 / 1,972` (`100.0%`) | `≥ 0.95` |
| Legal action rate | `1,871 / 1,972` (`0.9488`) | `≥ 0.90` |
| Output truncations | `0` | `0` |
| Max identical-action streak | **`31`** | **Exceeds §23 `≤ 10` hard limit** |
| No-op loop steps | `90` (`4.56%` of steps) | Diagnostic behavioral failure |
| Belief F1 / Brier score | `0.6146` / `0.0460` | Exploratory belief telemetry |
| Counterfactual rollout error (`821` probes) | **`1.0`** | Floored by CF output-format failure |
| General retention (`500` items) | `401 / 500` (`-0.8 pp` vs. A100 base `405`) | Within `≤ 3 pp` drop vs. matched A100 base |

Independent CPU replay verified the episode traces and metrics against the authoritative simulator.

---

## 5. Open scientific findings prior to selection

1. **Counterfactual output-format collapse (`CF error = 1.0` from update `1,163` onward):** Despite `94.0%–98.7%` ID closed-loop success and `100.0%` closed-loop schema validity at update `4,652`, every validated checkpoint from update `1,163` through `4,652` failed the one-step counterfactual probe's output format (`100%` CF error). Under the registered strict catastrophic-failure adjudication rule ([`catastrophe_adjudication_v2.md`](../../protocols/v2/catastrophe_adjudication_v2.md)), this constitutes CF probe output collapse (Clause C).
2. **Behavioral loop failure at late updates:** Both update `4,071` (Blackwell) and update `4,652` (A100 80GB) exhibited `max_identical_action_streak = 31`, exceeding §23's `≤ 10` Stage-1 bound even while ID episode success remained high (`289–296/300`).
