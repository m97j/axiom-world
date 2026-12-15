# HF/PEFT Serving Development Measurements

**Date:** 2026-09-26.
**Scope:** Engineering measurements only — no CLB scientific result, universal engine ranking, or canonical backend amendment.

> **Code and artifact availability:** The HF batched/paged serving backends, serving-engine review (`docs/specs/serving-engine-selection.md`), hashed environment lock (`requirements/v2/hf-paged-development.hashed.txt`), and kernel manifest (`requirements/v2/hf-paged-kernel.json`) referenced below currently reside on an unpublished CLB development branch and are not yet merged onto `main`.

## Decision

Keep the original HF/PEFT representation. SDPA serves as the development reference; static batching is the default candidate where independent requests are available. A pinned HF continuous-batching/FlashAttention engine provides an executable throughput candidate. Backend and profile choices are fixed before comparisons rather than switched by arm, failure, or observed model performance.

SGLang embedding LoRA support does not establish `B4v2` full-saved-module support. Direct vLLM still rejects `B4v2`'s configuration (`modules_to_save: [lm_head, embed_tokens]`). Transformers already supplies paged scheduling, so custom development can extend that implementation instead of starting from scratch. See `docs/specs/serving-engine-selection.md` (CLB development branch) and the [official Transformers continuous batching API](https://huggingface.co/docs/transformers/en/continuous_batching).

## Identity and environment

- Base model: `Qwen/Qwen3-8B-Base`, revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`.
- `B4v2` adapter: `sha256:d4fcacddf21f758cdab904845ebdfee1eefde309c0edb6205bac64d5f07c76c8`.
- All 506 adapter tensors matched saved values before and after the final integrated run, allowing lossless dtype promotion. Native buffers were unchanged. No merge, head/embedding removal, whole-model dtype cast, weight-tying change, or constrained decoding was applied. Separate exhaustive base-tensor attestation was not performed.

Hardware and software stack: single NVIDIA RTX PRO 6000 Blackwell Server Edition GPU; isolated Python 3.13.15, PyTorch 2.13.0+cu130, Transformers 5.16.1, PEFT 0.20.0, `kernels` 0.16.2. Base host environment packages stayed unchanged; `pip check` passed. The 214-wheel lock (`requirements/v2/hf-paged-development.hashed.txt`, CLB development branch) captures the entire tested environment, including unused vLLM dependencies, not a minimal HF-only or canonical training lock; a clean replay of this combined lock remained pending at this date (verified subsequently in [`clb-serving-integration.md`](clb-serving-integration.md)). The kernel manifest (`requirements/v2/hf-paged-kernel.json`, CLB development branch) pins the stable-ABI kernel revision and six source/binary files.

Failed infrastructure attempts were retained: `kernels` 0.17.1 fell outside the Transformers 5.16.1 compatibility range; model-repository revisions differ from kernel-repository revisions; kernel `main` lacked PyTorch 2.13 builds. Stable-ABI kernel v3 revision `81fb77c12b2ad5d69380669b46739d5868614502` worked with `kernels` 0.16.2.

## Measurements

Eight synthetic prompts: 52–542 input tokens, greedy decoding, 64-token output ceiling, EOS token IDs `151643`/`151645`. These are not frozen CLB evaluation episodes. Different execution paths produced different tokens, so these are workload timings, not equal-output speedup guarantees.

| Path | Output tokens | Time | Tokens/s |
|---|---:|---:|---:|
| Sequential SDPA, eight prompts | 404 | 9.745 s | 41.5 |
| Static SDPA batch | 389 | 2.402 s | 161.9 |
| Native paged SDPA with graphs, warm | 388 | 4.993 s | 77.7 |
| Native paged FlashAttention with graphs, warm | 399 | 1.758 s | 226.9 |
| Project static boundary with token receipts | 389 | 3.137 s | 124.0 |
| Project paged boundary with token receipts, warm | 396 | 2.300 s | 172.2 |

Project paged cold batch: 3.471 s. Warm single request: 0.903 s versus about 0.243 s for native sequential SDPA on that short prompt. Native and project timings carry different evidence-writing overhead and are not comparable as kernel-only speedups. Full adapter hashing was performed outside timed calls.

Inputs of 8,192 and 30,720 tokens also ran, with only an 8-token output budget. Paged allocated-memory peak was 29.24 GB; short static batching used about 20.58 GB. This does not accept the full 32,768-context / 2,048-output profile. Exact tensor preservation does not imply identical greedy outputs or statistical equivalence. Changing closed-loop histories, `A2v2`, calibration, and multi-GPU RL remained untested here. The paged implementation rebuilds on changed input lengths or output budgets; frequent rebuilds may erase gains. The single-episode actor at this date did not automatically schedule concurrent episodes.

## Implemented boundary

`generation.hf_batched_backend.HFBatchedGenerationBackend` preserves padding, input, and batch identity, with explicit batch limits and fail-closed output checks. `generation.hf_paged_backend.HFPagedGenerationBackend` retains PEFT modules, pins the kernel, disables prefix sharing and automatic compilation, records configuration, and owns manager cleanup. Partial, reordered, failed, or unexplained early outputs are rejected; failed instances cannot silently retry or switch engines. Both support the shared inference factory via `from_config`; the paged engine exposes `close()` for deterministic manager cleanup. Both remain development-only, and no canonical default was changed. An existing SDPA registration cannot silently become a paged registration.

## Custom implementation ROI and next gates

Break-even analysis follows `implementation + validation + setup/restarts + N / throughput`, measured against batched SDPA as the marginal baseline rather than sequential HF. As a sensitivity example, doubling 161.9 tokens/s saves 0.00309 s/token: 4 engineering/validation hours break even around 4.66 million output tokens, and 16 hours around 18.65 million. These figures are sensitivity assumptions, not campaign forecasts; real workloads must include actual input lengths, episodic synchronization, graph rebuilds, failures, and startup. Custom Triton/CUDA work is not excluded when campaign volume and achievable gains justify it.

Remaining acceptance gates recorded at this date: matched real CLB development episodes, both parent branches, full output budget, numerical/task-metric comparison, repeated end-to-end timing, and clean lock replay. A serving amendment requires passing these gates first. Protocol v1's settled termination study is not reopened. As of this 2026-09-26 engineering note, canonical CLB training had not yet started.
