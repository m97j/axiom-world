# Protocol v3 Feasibility Diagnostic (Unit 1) — Amendments Log

**Parent Pre-Registration:** [`v3_feasibility_pilot_registration.md`](v3_feasibility_pilot_registration.md) (frozen at commit `900307037f14189bbbe09d9eed7c2022beb98dbd` prior to any GPU allocation or frozen-suite evaluation).

All deviations from the initial frozen commit are recorded below in chronological order with exact scope, frozen-suite exposure count prior to the change, and preserved raw artifacts.

---

## Amendment A-V3U1-1 — Pre-Confirmatory Duplicate-Probe Fix and §2.2 Pre-Pilot Gate Alignment

- **Date:** `2026-12-31`
- **Frozen diagnostic episodes accessed prior to amendment:** **`0 / 240`** (strictly pre-confirmatory; occurred during the disjoint `diag_dev_sanity` $n = 20$ pre-pilot gate before any frozen suite was touched).
- **Trigger & diagnosis:**
  1. During the mandatory fail-closed pre-pilot gate on disjoint `diag_dev_sanity` ($n = 20$), both §2.2 primary greedy actors (`llm_direct_no_exec_hyp` and `llm_exec_hyp`) passed `100%` (`parse_valid_rate = 1.00`, `truncation_rate = 0.00`, `security_violations = 0`, `all_replays_exact_match = true`). However, the remote orchestration wrapper also gated the optional stochastic condition `llm_exec_hyp_smc` (`temperature = 0.7`), where `1` of `80+` sampled code particles emitted a disallowed AST construct safely blocked by `SafeHypothesisSandbox` (`security_violations = 1`, `0` escapes), halting execution fail-closed.
  2. Inspecting the disjoint `diag_dev_sanity` traces revealed a 2-line harness bug in `ExecutableHypothesisLLMActor.select_next_intervention` (`src/axiom_world/v3_feasibility/actors.py`): when `< 2` consistent hypotheses survived on steps `1–2`, `elif fallback_id in valid_ids:` omitted `and fallback_id not in seen_ids`, causing repeated execution of step `0`'s already-observed deterministic intervention and artificially inflating dev `mean_eig_cost_regret` to `0.586`.
- **Exact change applied:**
  1. In `src/axiom_world/v3_feasibility/actors.py`: added `if best_score <= 1e-12: return None, 0.0` in `_select_intervention_by_sandbox_eig` and restricted `ExecutableHypothesisLLMActor.select_next_intervention` to unqueried candidate interventions (`chosen_spec.intervention_id not in seen_ids` and `fallback_id not in seen_ids`), matching `ActiveSysIdEigActor` and `_fallback_candidate_id`. Added a unit regression assertion in `tests/test_v3_feasibility.py`.
  2. Aligned the pre-pilot gate check strictly with §2.2 of `v3_feasibility_pilot_registration.md` (`llm_direct_no_exec_hyp` and `llm_exec_hyp` as mandatory gate conditions; `llm_exec_hyp_smc` dev diagnostics logged alongside as `optional_smc_dev_telemetry`).
- **What did NOT change:** Zero prompt wording, zero model hyperparameters, zero sandbox AST restrictions, zero gate thresholds, and zero frozen suite episodes (`data/v3/feasibility_unit1/freeze_manifest.json` unchanged at `sha256:bbf3bbca7442174661c7cfe8c2b7c9aca417ea1d0fc9c57ca5096d2976273a1d`).
- **Immutable provenance:** The original attempt-1 gate receipt and attempt-1 `llm_exec_hyp` dev trace are preserved immutably alongside the passing attempt-2 gate (`parse_valid = 1.00`, `truncation = 0.00`, `security_violations = 0`, `dup_episodes = 0 / 20`, dev `mean_eig_cost_regret = 0.189`).

---

## Amendment A-V3U1-2 — Lossless First-JSON Stopping Criterion for Exploratory Base-Model Transfer Probe

- **Date:** `2026-12-31`
- **Primary confirmatory conditions affected:** **`0 / 7`** (all `7` primary core conditions × `240` frozen episodes = `1,680` episodes were already completed, verified, and archived prior to this operational adjustment).
- **Trigger & diagnosis:** During the optional exploratory cross-task transfer probe (`AP1-s42-relaxed`, unmerged `PEFT BF16` mounted on `Qwen/Qwen3-8B-Base`), the base checkpoint emitted a valid JSON object early in generation (`parse_valid = 100%` on initial probe episodes) but failed to emit an EOS token because the base tokenizer lacks instruct chat-stop tuning, generating redundant trailing tokens up to `max_new_tokens = 1024` (`100%` truncation flags and `~12×` wall-clock slowdown).
- **Exact change applied:** Added an explicit `stop_on_first_json: bool = False` option to `HuggingFaceChatGenerator` (`src/axiom_world/v3_feasibility/actors.py`) that attaches a `StoppingCriteria` halting generation once `extract_json_object` parses a complete JSON object containing the expected response schema keys (`intervention_id`, `predictions`, or `hypotheses`), enabled **solely** for the exploratory `AP1-s42-relaxed` transfer probe (`scripts/v3_feasibility/run_v3_feasibility_pilot.py`).
- **Scientific equivalence:** Because `extract_json_object` deterministically extracts the first balanced JSON object from any completion, stopping immediately after the first balanced JSON object is lossless with respect to parsed predictions while reducing exploratory transfer-probe truncation from `100%` to `1.7%–2.5%` and runtime by `~12×`. All primary confirmatory contrasts (`V3D-Q1`–`V3D-Q4`) on `Qwen/Qwen3-8B` are strictly unaffected.
