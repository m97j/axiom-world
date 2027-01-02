# Protocol V3-R (Unit 1) — Amendments Log

**Parent Pre-Registration:** [`v3_r_unit1_registration.md`](v3_r_unit1_registration.md) (frozen at commit `688c9dd93f488f55c699e7e019beef6ff237d610` prior to any GPU allocation, training, or frozen-suite evaluation).

All deviations from the initial frozen commit are recorded below in chronological order with exact scope, frozen-suite exposure count prior to the change, and unchanged invariants.

---

## Amendment A-V3R1-1 — Pre-Execution `ExecutableHypothesisLLMActor` Constructor Fix

- **Date:** `2027-01-01`
- **Frozen evaluation episodes accessed prior to amendment:** **`0 / 120` `eval_v3r_id`, `0 / 180` `eval_v3_unseen_family`, `0 / 60` `eval_v3_mechanism_shift`, `0 / 500` `P1`** (strictly pre-execution; occurred before inference episode 1 during `V3R-Base` `val_v3r_dev` startup).
- **Trigger & diagnosis:** On initial startup of `run_gpu_eval_arm` (`scripts/v3_r/run_v3r_unit1_pipeline.py:1153`), passing explicit `temperature=0.0, top_p=1.0` to `ExecutableHypothesisLLMActor(...)` raised `TypeError: ExecutableHypothesisLLMActor.__init__() got an unexpected keyword argument 'temperature'`, because `ExecutableHypothesisLLMActor` hardcodes deterministic greedy decoding internally and accepts `(generator, sandbox=..., max_new_tokens=..., base_seed=...)`.
- **Exact change applied:** Replaced `temperature=0.0, top_p=1.0` with `base_seed=int(cfg["statistics"]["seed"])` at `scripts/v3_r/run_v3r_unit1_pipeline.py:1153`.
- **What did NOT change:** Zero model weights, zero prompts, zero `H_train` generators or frozen datasets (`data/v3_r/unit1/freeze_manifest.json` unchanged at `sha256:69b80212f82ec9606e40149d3c476e19d6d2412a34a6c6abed202e4b77b1c7dc`; untouched `data/v3/feasibility_unit1/freeze_manifest.json` unchanged at `sha256:bbf3bbca7442174661c7cfe8c2b7c9aca417ea1d0fc9c57ca5096d2976273a1d`), zero SFT/RL hyperparameters, zero reward formulas, zero guardrail thresholds, and zero confirmatory hypotheses (`V3R-Q1`–`V3R-Q5`).
