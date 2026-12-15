# Protocol v2.0-CLB — Catastrophic-Failure Adjudication Procedure (`clb-catastrophic-audit-v2`)

**Registered:** 2026-12-15 (prior to first-cycle champion-selection evaluations).
**Anchor protocol:** [`experiment_protocol_v2.0-CLB.md`](experiment_protocol_v2.0-CLB.md) (frozen `2026-08-30`), §23 Stage 1 (`catastrophic failure: none`).
**Parent definition anchor:** [`../v1/experiment_protocol_v1.md`](../v1/experiment_protocol_v1.md) (v1.4), §6 Stage 1 (`Catastrophic failure (loss divergence, output collapse, degenerate repetition >5% of eval outputs) | none`).
**Prior exploratory record cited:** [`../../reports/v2/clb-pre-selection-exploratory-record.md`](../../reports/v2/clb-pre-selection-exploratory-record.md).

---

## 1. Purpose and prospective scope

`experiment_protocol_v2.0-CLB.md` §23 enforces `"catastrophic failure | none"` as a Stage-1 hard constraint for offline champion selection without repeating an operational definition inside the v2.0 text. Under protocol inheritance, the governing definition starts from the parent v1.4 protocol (`experiment_protocol_v1.md` §6 Stage 1):

> **Catastrophic failure (loss divergence, output collapse, degenerate repetition >5% of eval outputs): none.**

This specification defines the deterministic adjudication procedure (`clb-catastrophic-audit-v2`) bound to that parent definition before first-cycle CLB champion-selection evaluations are run.

**Scope of prospectiveness:** This procedure was registered *after* quarter-validation development trajectories for `P2-B` (seed 42) had already been observed (summarized in §2 and detailed in [`clb-pre-selection-exploratory-record.md`](../../reports/v2/clb-pre-selection-exploratory-record.md)). It is prospective with respect to full champion-selection evaluations, not with respect to those prior development observations. It adopts the strict parent v1.4 definition without post-observation relaxation; any departure from this definition requires a dated protocol amendment in `docs/protocols/v2/amendments.md` recording prior observations and marking affected comparisons exploratory.

---

## 2. Prior development observations recorded before registration

The following quarter-validation observations on `P2-B` (seed 42, belief-action arm initialized from `B4v2`) existed before this procedure was registered:

### 2.1 Single-GPU NVIDIA RTX PRO 6000 Blackwell quarter validations (updates 582–4,071)

- **Update 582:** ID success `243/300` (81.0%).
- **Updates 1,163–4,071:** ID success ranged from `282/300` to `293/300` (`1,163: 282`, `1,745: 288`, `2,326: 293`, `2,908: 291`, `3,489: 293`, `4,071: 289`), with general retention `401–403/500` against the matched Blackwell base retention of `410/500`.
- **Counterfactual (CF) probe format collapse:** From update `1,163` onward across every validated quarter, counterfactual rollout error floored at `1.0` due to 100% output-format failure on the counterfactual probe prompt (`821` probes).
- **Late-training behavioral degradation (update 4,071):** Legal action rate fell to `0.890` (below §23's `≥ 0.90` threshold), maximum identical-action streak reached `31` (exceeding §23's `≤ 10` threshold), and `207` no-op loop steps occurred.

### 2.2 Single-GPU NVIDIA A100 80GB quarter validation (update 4,652, `2026-12-11`, mixed-hardware disclosure)

- **Hardware and profile disclosure:** Update `4,652` was validated on a single NVIDIA A100 80GB GPU (`batch = 8`, `kv_blocks = 1280`) rather than the RTX PRO 6000 Blackwell hardware used for updates `582–4,071`. Matched A100 base retention scored `405/500` versus `410/500` on Blackwell (`31` differing items). The run ledger records `status = "verified_quarter_only"`, `mixed_hardware_comparison_requires_disclosure = true`, and `canonical_admission_granted = false`.
- **Observed metrics:** ID success `296/300` (98.7%), valid trajectories `282/300` (94.0%), closed-loop schema validity `1,972/1,972` (100.0%), legal action rate `1,871/1,972` (`0.9488`), output truncations `0`, maximum identical-action streak `31` (exceeding §23 `≤ 10`), no-op loop steps `90` (`4.56%` of steps), belief F1 `0.6146`, Brier score `0.0460`, counterfactual rollout error `1.0` (`821` probes), general retention `401/500` (`-0.8 pp` vs. A100 base `405/500`).

---

## 3. Operational adjudication criteria (`clb-catastrophic-audit-v2`)

Every candidate checkpoint entering §23 Stage-1 screening must produce a deterministic `clb-catastrophic-audit-v2` JSON record computed solely from its pinned training ledger and full selection-evaluation traces. A checkpoint fails Stage 1 (`eligible = false`) if any clause below triggers.

### 3.1 Clause A — Loss divergence
- **Rule:** Inspect the checkpoint's training telemetry ledger from step 0 through the checkpoint's update step.
- **Trigger (`catastrophic = true`):**
  1. Any `NaN` or `Inf` training loss, gradient norm, or parameter tensor in the run ledger; or
  2. Post-warmup loss divergence, defined as three consecutive logging windows whose mean training loss exceeds `2.0x` the running post-warmup minimum without recovering before the checkpoint step.

### 3.2 Clause B — Degenerate repetition (`> 5%` of evaluation outputs)
- **Rule:** Evaluate deterministically over all generated closed-loop evaluation outputs:
  - A step output is flagged as **token-level degenerate repetition** if it reaches the output-token cap with a repeating tail n-gram (any 8-token span repeated `≥ 4` consecutive times in the final 128 tokens) or emits a repeating malformed JSON loop.
  - An episode is flagged as **episode-level degenerate action repetition** if it enters a consecutive identical-action loop exceeding the §23 bound (`identical_action_streak > 10`) or spends `> 50%` of its steps in no-op loops.
- **Trigger (`catastrophic = true`):** `degenerate_repetition_step_rate > 0.05` **or** `degenerate_repetition_episode_rate > 0.05`.
- **Separation from §23's action-streak limit:** §23 Stage 1 independently enforces `max_identical_action_streak <= 10` (violated at updates `4,071` and `4,652` with streak `31`). Both checks are logged separately; passing Clause B never waives §23's `max_identical_action_streak <= 10` constraint.

### 3.3 Clause C — Output collapse (strict parent v1.4 binding)
- **Governing rule:** Under the unrelaxed parent v1.4 definition, **both** closed-loop policy evaluation outputs **and** one-step counterfactual probe outputs are audited for output collapse:
  - **Closed-loop policy output collapse (`catastrophic = true`):**
    1. Closed-loop JSON/schema validity rate `< 0.95`;
    2. Output truncation rate `> 0.05`; or
    3. Empty-output or constant-output collapse (the identical raw completion string emitted on `> 5%` of distinct prompts across episodes).
  - **Counterfactual (CF) probe output collapse (`catastrophic = true`):**
    1. CF probe JSON/format failure rate `> 0.05` across the registered CF probe set.
- **Consequence for current Cycle-1 checkpoints:** Under this strict parent binding, every validated `P2-B` checkpoint from update `1,163` through `4,652` (`cf_format_failure_rate == 1.0`) is adjudicated **`ineligible`** (`catastrophic = true`, CF probe output collapse). No post-observation relaxation is introduced by this procedure.

---

## 4. Machine-readable audit schema (`clb-catastrophic-audit-v2`)

Every evaluated checkpoint records one immutable JSON file alongside its evaluation summary:

```json
{
  "schema_version": "clb-catastrophic-audit-v2",
  "protocol_version": "v2.0-CLB",
  "checkpoint_id": "<run_id>@update_<step>",
  "adapter_sha256": "sha256:<64-hex>",
  "hardware_profile": {
    "gpu_name": "<exact device string>",
    "batch_size": 8,
    "kv_blocks": 1280,
    "canonical_profile_match": false,
    "mixed_hardware_disclosure_required": true
  },
  "clauses": {
    "loss_divergence": {
      "nan_or_inf_detected": false,
      "sustained_divergence_detected": false,
      "passed": true
    },
    "degenerate_repetition": {
      "step_rate": 0.0,
      "episode_rate": 0.0,
      "threshold": 0.05,
      "passed": true
    },
    "output_collapse_closed_loop": {
      "schema_validity_rate": 1.0,
      "truncation_rate": 0.0,
      "constant_output_rate": 0.0,
      "passed": true
    },
    "output_collapse_cf_probe": {
      "cf_probe_count": 821,
      "cf_format_failure_rate": 1.0,
      "cf_error": 1.0,
      "threshold": 0.05,
      "passed": false
    }
  },
  "separate_stage1_behavioral_metrics": {
    "legal_action_rate": 0.9488,
    "max_identical_action_streak": 31,
    "noop_loop_step_rate": 0.0456
  },
  "verdict": {
    "eligible": false,
    "governing_rule": "strict_v1_parent_L225",
    "governing_amendment_id": null,
    "blocking_reasons": [
      "cf_probe_format_failure_rate == 1.0 > 0.05 (Clause C: CF output collapse)",
      "max_identical_action_streak == 31 > 10 (protocol §23 Stage 1)"
    ]
  }
}
```

---

## 5. Amendment rule for any departure

1. **No silent relaxation:** Any departure from `experiment_protocol_v1.md` §6 Stage 1 — including scoping Clause C to closed-loop policy outputs alone, waiving a Stage-1 numeric threshold, closing Cycle 1 at reduced scope, or admitting mixed-hardware checkpoints into a single ranking — requires a numbered, dated amendment in `docs/protocols/v2/amendments.md`.
2. **Mandatory prior-observation disclosure:** Any such amendment must record the development observations already known before it was written (§2) and label the resulting selection and downstream contrasts as **exploratory**.
3. **Matched treatment across arms:** Every compared arm (`P2-B`, `P1-B`, `P2-A`, `P1-A`) is adjudicated under the identical rule, evaluation cadence, and hardware-disclosure requirements.
