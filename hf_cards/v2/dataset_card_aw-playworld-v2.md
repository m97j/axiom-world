---
license: mit
task_categories:
  - text-generation
  - reinforcement-learning
language:
  - en
tags:
  - planning
  - synthetic
  - verifiable-environment
  - inference-time-scaling
  - online-rl
  - grpo
  - smc
  - reproducibility
  - pre-registered
pretty_name: "Axiom-World Protocol v2 — RL Prompt Pool, Verified Results & Systems Telemetry"
---

# aw-playworld-v2 — Axiom-World Protocol v2 Data, Verified Results & Profiling Bundle

Curated reproducibility bundle accompanying **Axiom-World Technical Report v2.0**
(*Decision-Time Computation, Regularized Verifier-Grounded Online RL, and Unified
Compute-Performance Frontiers on PlayWorld v1*):

- **Technical Report v2.0:** [Zenodo v2.0 DOI `10.5281/zenodo.25741072`](https://doi.org/10.5281/zenodo.25741072) · [v2 Concept DOI `10.5281/zenodo.25741071`](https://doi.org/10.5281/zenodo.25741071) *(separate Concept Record continuing Protocol v1 Concept DOI [`10.5281/zenodo.22052148`](https://doi.org/10.5281/zenodo.22052148))*
- **Code & Pre-Registrations:** [github.com/m97j/axiom-world](https://github.com/m97j/axiom-world)
- **PEFT Research Adapters:** [`m97j/aw-v2-ap-adapters`](https://huggingface.co/m97j/aw-v2-ap-adapters)
- **Shared Frozen Evaluation Suites & Phase-1 Data:** [`m97j/aw-playworld`](https://huggingface.co/datasets/m97j/aw-playworld) (`freeze_manifest.json` `sha256:3cdcbc30...`) · [`m97j/axiom-general-posttrain`](https://huggingface.co/datasets/m97j/axiom-general-posttrain)

> **Scope & Track Separation Notice:** All artifacts in this repository govern fully observable `PlayWorld v1` (`v2-IT Unit 1` and `v2-AP Units 1–1b`) with Phase 1 (`B1v2 / P1`) held fixed, under strict isolation from `v2.0-CLB` (`outside_v2_clb_scope = true`, `uses_clb_checkpoints = false`, `is_clb_distributed_rl = false`, `systems_characterization_scope = secondary_single_gpu_only`).

## Repository Contents

| Path | Description | Scope / Integrity |
| :--- | :--- | :--- |
| `prompt_pool/v2_ap_train_prompts.jsonl` | BFS-verified synthetic RL training prompts (`seed = 20261228`) | `2,400` records; zero overlap with frozen eval families or `capacity + deposit` |
| `prompt_pool/v2_ap_val_prompts.jsonl` | Disjoint zero-leakage validation prompts (`train-ap-val`) | `300` records; used exclusively for checkpoint selection |
| `prompt_pool/v2_ap_sft_replay.jsonl` | Disjoint PlayWorld SFT replay trajectories | `2,400` records; `70%` PlayWorld / `30%` P1 SFT replay mix |
| `prompt_pool/pool_manifest.json` | Cryptographic SHA-256 hashes & leakage-gate verification receipt | Exact pin for `v2-AP Units 1 & 1b` |
| `results/v2_it_unit1/` | Aggregated 275-cell results (`82,500` episodes), 300-episode `merge_and_unload()` `-9.7 pp` serving equivalence gate, temperature tuning receipt, and completion receipt | Commit `eb8badd`; `100%` independent CPU replay match |
| `results/v2_ap_unit1/` | `AP1-s42` 30-cell results (`9,000` episodes), Phase-1 holdout, Stage A baseline, archived pre-amendment `A-AP1` step-40 pilot receipt, and completion receipt | Commit `a4f1284`; `100%` independent CPU replay match |
| `results/v2_ap_unit1b/` | `AP1-s43`, `AP1-s44`, paired parents, and `AP1-s42-relaxed` 130-cell results (`39,000` episodes), dual-stratum Holm tests, 3-seed summary, unified Pareto frontiers, archived `A-AP1b-1` step-40 receipt, and completion receipt | Commit `5e445e0`; `100%` independent CPU replay match |
| `telemetry/` | Per-step single-GPU RL training & systems profiling logs across `920` optimizer steps (`AP1-s42`, `AP1-s43`, `AP1-s44`, `AP1-s42-relaxed`; `47,176` episodes, `3.98M` rollout tokens) | `systems_characterization_scope = secondary_single_gpu_only` |
| `provenance/sha256_manifest.json` | Complete file-level SHA-256 ledger for every file in this repository | Independently verifiable |

## Key Headline Findings Supported by This Bundle

1. **Serving parity gate (`results/v2_it_unit1/phase1_equivalence_gate.json`):** PEFT `merge_and_unload()` introduced a `-9.67 pp` silent accuracy drift on `B4v2` and `B5` (`modules_to_save: [lm_head, embed_tokens]`), locking all `435` Protocol v2 cells to exact unmerged `PEFT BF16`.
2. **Decision-time search crossover (`results/v2_it_unit1/unit1_final_report.json`):** On well-calibrated `B4v2`, `best_of_n(16)` (`79.9%`) and `legality_pruned_beam(16)` (`81.9%`) beat step-synchronous `smc(16)` (`72.0%`, $p_{\text{Holm}} = 0.0005$; `best_of_n(64)` reached `89.9%`, `85.0%` on `eval_comp_ood`), whereas `smc(16)` beat `best_of_n(16)` by `+9.5 pp` on poorly terminated `A2v2`. Comparing `B6-R` against `B4v2` isolated a clean double dissociation (`58.6%` vs. `79.9%` stochastic `BoN(16)`; exact `81.9%` parity under deterministic `beam(16)`).
3. **Three-seed regularized online RL & relaxed-KL scaling (`results/v2_ap_unit1b/unit1b_final_report.json`):** On unseen paired seeds `{43, 44}`, `AP1` (`β_KL = 0.04`, `200` updates) confirmed `BoN(4)` sharpening (`+9.80 pp`, `eval_comp_ood +13.83 pp`, $p_{\text{Holm}} = 0.0005$), preserved Phase-1 math accuracy (`-0.70 pp`, n.s.), and falsified universal `BoN(16)` diversity reversal (`+0.97 pp`, $p_{\text{Holm}} = 0.1976$). Zero-amendment `AP1-s42-relaxed` (`β_KL = 0.01`, `400` updates) achieved `57.80%` `greedy(1)` (`+13.93 pp`), `79.00%` `constrained_greedy(1)` (`+3.00 pp`), `72.07%` `BoN(4)` (`eval_comp_ood 66.00%`, `+25.33 pp`), and `81.87%` `BoN(16)` with zero Phase-1 forgetting (`82.6%` vs. `81.6%`).
4. **Unified Pareto frontier & single-GPU profiling (`telemetry/`):** Both `AP1-s44` and `AP1-s42-relaxed` enter the global `v2-IT` + `v2-AP` Pareto frontier from $N \ge 10\text{k}$ queries onward (`AP1-s42-relaxed:greedy(1)` surpasses `B4v2:BoN(4)` at $N^* = 63{,}265$ queries without a step simulator). Across `920` profiled single-GPU steps, rollout generation accounts for `57.5%–63.2%` of step wall time versus `0.04%` deterministic CPU verification.

## Usage

```python
from huggingface_hub import hf_hub_download
import json

report_path = hf_hub_download(
    repo_id="m97j/aw-playworld-v2",
    repo_type="dataset",
    filename="results/v2_ap_unit1b/unit1b_final_report.json",
)
with open(report_path, encoding="utf-8") as f:
    report = json.load(f)
print(report["fresh_seed_confirmatory_family"])
```

To use the RL prompt pool with the Axiom-World codebase, never mix any frozen evaluation family from `m97j/aw-playworld` (`freeze_manifest.json`) into training; the repository's loader enforces this leakage gate automatically.

## License & Citation

All synthetic PlayWorld prompts, verification summaries, and telemetry logs in this dataset are released under the **MIT License**.

```bibtex
@techreport{kim2026axiomworldv2,
  author      = {Kim, Minjae},
  title       = {Axiom-World v2: Decision-Time Computation, Regularized Verifier-Grounded Online RL, and Unified Compute-Performance Frontiers on PlayWorld v1},
  institution = {Zenodo},
  year        = {2026},
  month       = {12},
  doi         = {10.5281/zenodo.25741071},
  url         = {https://doi.org/10.5281/zenodo.25741071},
  note        = {Technical Report v2.0 (Version DOI: 10.5281/zenodo.25741072; Concept DOI resolving to latest v2 version)}
}
```
