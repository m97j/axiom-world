# CLB Serving Integration Check

**Date:** 2026-09-27.
**Scope:** Development integration evidence — not a canonical baseline or main-stage scientific result. Continues the [engine measurements](serving-engine-development.md).

> **Code and artifact availability:** The CLB actor, unified receipt validator, batched/paged HF backends, and hashed development lock referenced below currently reside on an unpublished CLB development branch and are not yet merged onto `main`.

## What passed

The 214-wheel hash lock reproduced cleanly in a fresh isolated single-GPU environment (NVIDIA RTX PRO 6000 Blackwell Server Edition), including exact installed-set validation and `pip check`. Base host environment packages stayed unchanged. Both frozen v1 parents (`B4v2` and `A2v2`) were restored by the shared artifact fetch path and loaded by the shared model factory.

The CLB actor previously accepted only sequential HF token receipts. It now uses one validator for sequential, static-batched, and paged HF receipts, binding the schema to the backend, request/input identity, single-request batch identity, executed padding, decoding/stopping settings, and pinned paged parameters. A known token-evidence backend cannot silently omit its receipt. Verification of a receipt is not an independent proof of base weights or canonical eligibility.

CPU regression: 90 related tests passed, including actual tiny HF models exercised through the CLB actor. `ruff` passed. The GPU run source snapshot was retained separately; the final CPU change additionally rejects boolean token masks and numeric-type drift in the paged configuration. Those stricter negative-input guards were CPU-tested.

## Bounded GPU integration episodes

One two-interaction development fixture was run separately for each parent and engine. Observation radius 1, history window 8, action-only output, context cap 32,768, input cap 30,720, max new tokens 2,048, greedy decoding, and explicit EOS were held fixed. The fixture was deliberately bounded to two interactions; no canonical scenario was shortened. The development prompt used no system instructions or exemplars. It is not the complete registered CLB prompt contract, does not test belief-action, and must not serve as a zero-shot capability estimate.

| Parent | Engine | Output tokens per step | Episode wall time |
|---|---|---|---:|
| `B4v2` | Static SDPA | 13, 13 | 38.81 s |
| `B4v2` | Paged FlashAttention | 13, 13 | 34.59 s |
| `A2v2` | Static SDPA | 2048, 2048 | 104.49 s |
| `A2v2` | Paged FlashAttention | 2048, 2048 | 84.38 s |

Times include live/disk adapter re-attestation, rendering, and receipts, and exclude initial model loading. Only one run per case was performed; no robust speedup or kernel-only comparison follows. The harness retained the previous parent through its last actor reference while loading the next one, so cross-parent peak memory is not an isolated footprint estimate; future profiling must release that reference.

All eight responses passed the actor token-evidence gate. The four episodes passed event-chain auditing and exact local simulator replay. Both steps had identical input IDs and output IDs between engines for each parent (four matched comparisons). This is fixture-specific equality, not general numerical or statistical equivalence.

All eight responses failed the action-only JSON schema and no goal was reached. These are recorded model/format outcomes, not infrastructure failures. `B4v2` stopped cleanly; `A2v2` reached the explicit 2,048-token ceiling. The known v1 `A2v2` termination behavior was not reopened as a repair target. A successful integration receipt does not imply task success, and the absence of the complete registered prompt is a material limitation.

`B4v2`'s 506 and `A2v2`'s 504 saved adapter tensors matched live values before and after, with unchanged native buffers. No merge, saved-module removal, or dtype treatment change occurred. Base revision was pinned, though exhaustive base-tensor attestation was not performed.

## Remaining work at this checkpoint

The `A2v2` runs exercised 2,048 generated tokens, but inputs were only 124 and 2,281 tokens; `B4v2` inputs were 124 and 241 tokens. This check did not validate simultaneous 30,720-token input plus 2,048-token output capacity or the full family/arm matrix. Subsequent engineering gates recorded at this checkpoint included completing the registered public prompt/universe and action-only/belief-action contracts, followed by matched representative preflight, frozen dataset/BC trainer/checkpoint/persistence gates, and serving-amendment review (see [`clb-preparation-validation.md`](clb-preparation-validation.md)). Fixture equality does not constitute canonical engine acceptance.

About 693 seconds elapsed during the bounded worker run (excluding session allocation and shutdown); compute billing was not instrumented and is not reported as zero. Frozen `v2.0-CLB` and parent lineage remain unchanged.
