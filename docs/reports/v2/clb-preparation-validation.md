# CLB Dataset and Execution Preparation Validation

**Date:** 2026-09-27.
**Scope:** Development preparation evidence — no main-stage scientific result or canonical acceptance. The original `v2.0-CLB` scientific freeze ([`experiment_protocol_v2.0-CLB.md`](../../protocols/v2/experiment_protocol_v2.0-CLB.md)) is unchanged.

> **Code and artifact availability:** The CLB serving amendment (`docs/protocols/v2/serving_amendment_v2.1-CLB.md`), execution specification (`docs/specs/step-contract-v2-clb.md`), dataset/BC preparation code, and development runners referenced below currently reside on an unpublished CLB development branch and are not yet merged onto `main`.

## Persisted BC candidate

A bounded seed-42 build reached 8,000 training and 300 validation episodes, yielding 77,256 arm-step records (38,628 per arm). It rejected 30 validation draws for cross-partition near duplication. The metadata-independent normalization and lexical JSON 5-shingle Jaccard threshold (0.85) follow `docs/specs/step-contract-v2-clb.md` (CLB development branch). There are 76,920 unique per-arm inputs, 78 conflicting-action input groups, and 166 affected rows. Conflicting labels remain in the candidate; they are not removed. These are lexical/registered-family checks, not graph-isomorphism certification.

Manifest SHA-256: `2e3871863a8e761ae248ac957201149b1346db1a119bd383de797fc8f336055d`. The 1,257,545,112-byte generated dataset was archived in private remote artifact storage. An exact revision download and streamed rehash verified all 8,307 archive members. This validates stored bytes, not a full disk-extraction/training restoration exercise. Generation sources were preserved separately; the storage archive contains generated JSON data and manifests, not source-code text.

## Full token audit

All 77,256 records passed exact-prefix/round-trip, schema, and token-budget checks without truncation. The tokenizer files are byte-identical across the pinned `B4v2`/`A2v2` references; one verified file set was used. The isolated CPU audit used Transformers 5.16.1, `tokenizers` 0.23.2, Jinja 3.1.6, and MarkupSafe 3.0.3.

| Arm | Records | Maximum input | Maximum completion including terminal | Budget failures |
|---|---:|---:|---:|---:|
| `action_only` | 38,628 | 2,178 | 17 | 0 |
| `belief_action` | 38,628 | 7,292 | 522 | 0 |

This audits persisted expert records, not arbitrary model-generated H8 histories or GPU execution at the 32,768-token context ceiling. An earlier attempt in the isolated tokenizer-only environment lacked Jinja and failed before producing rows; the failed record was retained and a separate pinned-environment attempt passed.

## Held-out suite and counterfactual candidates

All registered quotas were met: ID 300, spatial 300, horizon 300, occlusion 300, and adversarial 150. Every stored expert proof was independently replayed through the simulator with the expected radii, family, and quota checks. Horizon candidates required at least 24 expert actions. There were 112 cross-partition near-duplicate rejections, 379 below-horizon rejections, and 1 solver state-budget exhaustion. The last is a bounded solver failure, not evidence of an unsolvable world.

Suite manifest SHA-256: `1c118c584dd50f02a86bede24d9abd77cea7ce461ab8ae5d0ee760e9173e1ae5`. Replay does not recompute BFS optimality or independently repeat all pairwise contamination calculations.

The 1,350 reference trajectories produced 3,780 separate one-step counterfactual (CF) probes at indices `0`, `floor(L/2)`, and `L - 1` after deduplication. Each probe contains a common public request with neutral action/observation history and a separate privileged target. No model-selected trajectory or another arm's beliefs choose these checkpoints. These are target artifacts, not evaluated mechanistic scores. The separate public renderer and strict privileged scorer passed all 3,780 records: maximum input 2,047 and target-output 245 tokens including termination. Scenario-first aggregation and paired 10,000-resample inference are implemented; a partial F1–F6 family cannot be reported as a completed Holm correction. No final scientific contrasts exist at this preparation stage.

## Bounded real-parent training checks

On an isolated single-GPU stack (NVIDIA RTX PRO 6000 Blackwell Server Edition), original `B4v2`/`A2v2` adapters passed finite loss/backward checks for the two BC arms; no optimizer update occurred in that backward probe. A separate two-update Trainer fixture restored checkpoint 1 into a fresh Trainer in the same process and reached step 2. Maximum trainable-weight differences from uninterrupted execution were `8.4595e-6` (`B4v2`) and `8.4226e-6` (`A2v2`), within the declared `1e-5` tolerance, though not bitwise equal. This does not certify fresh-process resume, canonical accumulation 16, or full-epoch sampler restoration. The fixture used explicit development settings, including accumulation 1 and zero warmup.

The first resume fixture used the removed `save_safetensors` `TrainingArguments` parameter and failed; the separate corrected fixture omitted that obsolete argument. Native parent identities and unchanged host packages were checked. Fixture checkpoint inventories and comparisons were retained; these checkpoints are not promoted to canonical training parents. Compute billing was not measured for these checks and must not be reported as zero.

## Remaining acceptance gates at this checkpoint

Remaining acceptance items recorded at this date included completing canonical runner/config and evaluator/selection integration, settling fixed-control measurement versus compliance-gate applicability, and finalizing the resource/cost ledger and immutable execution manifest prior to canonical execution. Full-epoch/partial-accumulation resume remained unverified, and arbitrary generated histories could still exceed the explicit input limit. Existing source hashes and passing development tests alone do not seal the campaign.

### History serialization stress

Synthetic malformed completions demonstrate that the per-output 2,048-token bound alone does not guarantee H8 fits the 32,768-token context: quote repetition reached 34,700 input tokens and NUL repetition 83,860 after JSON escaping. These are not observed parent behaviors. The existing input gate still refuses over-budget requests; a typed `InputBudgetExceeded` event now retains exact public input, rendered tokens, and limits before any backend call. No H reduction, truncation, scored model error, or automatic retry is introduced. Runner integration must preserve failed attempts; this stress check cannot be reported as an all-histories-fit pass.

### Matched serving resource check

Both original parents completed a 30,720-token synthetic input followed by 2,048 new tokens on both backends, with original adapter fingerprints and native buffers preserved. The isolated host environment remained unchanged. No optimizer updates ran.

| Parent | SDPA seconds | Paged seconds | SDPA peak allocated GiB | Paged peak allocated GiB |
|---|---:|---:|---:|---:|
| `B4v2` | 83.645 | 60.858 | 27.630 | 27.233 |
| `A2v2` | 69.337 | 50.206 | 25.310 | 24.920 |

Four matched parent/arm fixture pairs also executed three closed-loop interactions using the versioned CLB public prompt, on each engine. Paged episode times were 48.28 / 49.94 s for `B4v2` action/belief and 126.34 / 127.18 s for `A2v2`, compared with 57.37 / 65.95 s and 160.08 / 160.58 s under SDPA. All task goals remained false; schema failures were retained. These are bounded fixtures, not full-horizon P0 scores, bitwise engine equivalence, or campaign throughput estimates. Fixed SDPA-then-paged order and small sample size limit performance generalization.

Paged HF was selected as the next integration target on this stack, based on integrity, capacity, and runtime, not task scores. Canonical sealing still requires full runner/config/readiness gates. Static SDPA remains an explicit reference profile; automatic fallback and per-parent engine selection are forbidden. The development runner uses fixed episode cohorts and deterministic KV-capacity splitting, with per-request receipt checks and independently retained episode histories. A four-episode/two-round single-GPU fixture took 60.81 s for `B4v2` and 104.83 s for `A2v2`, with peak allocated memory 27.21 / 24.89 GiB. Both preserved adapter and native-buffer identity. These small cohorts do not establish whole-campaign throughput.

## Fresh-process and durable checkpoint restoration

A 32-record development subset exercised microbatch 1, accumulation 16, AdamW, BF16/SDPA, and a 3% warmup converted to explicit steps. Transformers 5.16 removed `warmup_ratio` from `TrainingArguments`; the resolved configuration retains the scientific fraction and records `ceil(total_updates * 0.03)` as executed `warmup_steps`.

The initial nondeterministic `B4v2` resume exceeded the predeclared `1e-5` tolerance (maximum difference `1.536036e-5`) despite matching sample order, RNG states, scheduler, and optimizer step counters. That failure remains a failed attempt. Enabling deterministic operations before CUDA/model initialization, consistently for uninterrupted and resumed execution, produced exact final-weight equality for both original parents in separate processes. No tolerance was widened. This is two-update evidence, not full-epoch or mid-microstep certification.

The `A2v2` checkpoint's 11 files (535,713,494 bytes) were then persisted through the remote artifact storage boundary, downloaded at the exact returned revision with per-file SHA checks into a new directory, and resumed in another process. Final weights again matched exactly. The development checkpoint is not a CLB parent. No large weights were copied to a local workstation for this check.

The actual longest combined BC record (7,262 prompt + 521 completion tokens) also passed finite backward checks for both parents under BF16 autocast and SDPA, with zero optimizer updates. Peak allocated memory was 35.48 GiB (`B4v2`) and 33.10 GiB (`A2v2`); these values exclude optimizer-state allocation and are not full training peak estimates.

Separate two-query training-family CF fixtures passed the renderer/backend/token-receipt/scorer path for both parents. An offline kernel-cache attempt failed and was retained; the successful attempt used the same pinned public kernel revision with network resolution enabled. No alternate kernel or engine was substituted. The zero-shot outputs are engineering evidence, not full-suite CF scores.
