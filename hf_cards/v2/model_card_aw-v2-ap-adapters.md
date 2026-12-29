---
license: apache-2.0
base_model: Qwen/Qwen3-8B-Base
library_name: peft
pipeline_tag: text-generation
tags:
  - peft
  - lora
  - planning
  - reasoning
  - verifiable-environment
  - online-rl
  - grpo
  - research-artifact
datasets:
  - m97j/aw-playworld-v2
  - m97j/aw-playworld
  - m97j/axiom-general-posttrain
language:
  - en
---

# aw-v2-ap-adapters — Axiom-World Protocol v2-AP Research PEFT Adapters

Exact, unmerged **PEFT BF16** LoRA research adapters (including `modules_to_save: [lm_head, embed_tokens]`, `506` tensors each) produced by **Protocol `v2-AP Units 1 & 1b`** for **Axiom-World Technical Report v2.0**:

- **Technical Report v2.0:** [Zenodo v2.0 DOI `10.5281/zenodo.25741072`](https://doi.org/10.5281/zenodo.25741072) · [v2 Concept DOI `10.5281/zenodo.25741071`](https://doi.org/10.5281/zenodo.25741071) *(separate Concept Record continuing Protocol v1 Concept DOI [`10.5281/zenodo.22052148`](https://doi.org/10.5281/zenodo.22052148))*
- **Code & Pre-Registrations:** [github.com/m97j/axiom-world](https://github.com/m97j/axiom-world)
- **Prompt Pool, Verified Results & Profiling Bundle:** [`m97j/aw-playworld-v2`](https://huggingface.co/datasets/m97j/aw-playworld-v2)
- **Frozen PlayWorld v1 Parents (`B4v2` seeds 42/43/44):** [`m97j/aw-runs-b4`](https://huggingface.co/m97j/aw-runs-b4) · [`m97j/aw-runs-seeds`](https://huggingface.co/m97j/aw-runs-seeds)

> **Critical Serving Contract (`merge_adapter = False`):** Do **not** call `merge_and_unload()` in BF16 on these checkpoints. As documented in Technical Report v2.0 §3.1 (`v2-IT Unit 1` 300-episode serving equivalence gate), BF16 `merge_and_unload()` on `Qwen3-8B-Base` LoRA adapters carrying `modules_to_save: [lm_head, embed_tokens]` causes up to **`-9.7 pp` silent accuracy drift**. All 435 Protocol v2 evaluation cells and 3,500 Phase-1 holdout evaluations were executed strictly via **unmerged `PEFT BF16`** (`sdpa`). Accordingly, this repository intentionally archives unmerged PEFT adapters in per-arm subfolders rather than an unverified merged standalone checkpoint.

## Included Sealed Checkpoints

Every adapter was trained on single `NVIDIA RTX PRO 6000 Blackwell` (`96 GB` VRAM) hardware starting from its SHA-verified paired v1 `B4v2` parent (`Qwen/Qwen3-8B-Base`, revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`), with Phase 1 (`B1v2 / P1`) held fixed and strict isolation from `v2.0-CLB` (`is_clb_distributed_rl = false`):

| Subfolder | Arm & Role | $\beta_{\text{KL}}$ | Updates | Sealed Step | `adapter_model.safetensors` SHA-256 (prefix) | All-5 `greedy(1)` | All-5 `BoN(4)` (`comp_ood`) | All-5 `BoN(16)` | All-5 `cg(1)` | P1 Holdout (`n=500`) | Amendment |
| :--- | :--- |---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `ap1-s42/` | Unit 1 baseline (seed `42`) | `0.04` | `200` | `step 160` | `6d1aa129e1c8...` | `45.1%` | `60.9%` (`50.7%`) | `76.7%` | `75.2%` | `82.2%` | `A-AP1` (pre-conf.) |
| `ap1-s43/` | Unit 1b fresh paired seed `43` | `0.04` | `200` | `step 160` | `952205625a15...` | `47.9%` | `63.3%` (`50.3%`) | `81.1%` | `75.5%` | `82.0%` | `A-AP1b-1` (pre-conf.) |
| `ap1-s44/` | Unit 1b fresh paired seed `44` | `0.04` | `200` | `step 200` | `489011bb7077...` | `51.7%` | `66.5%` (`53.3%`) | `81.8%` | `76.6%` | `81.6%` | **Zero amendment** |
| `ap1-s42-relaxed/` | Unit 1b relaxed-KL / 400-step (`seed 42`) | **`0.01`** | **`400`** | `step 400` | `2c5291419536...` | **`57.8%`** | **`72.1%` (`66.0%`)** | **`81.9%`** | **`79.0%`** | **`82.6%`** | **Zero amendment** |

Full 64-character SHA-256 hashes, base/parent pins, and evaluation receipts are stored in `provenance/manifest.json` and [`m97j/aw-playworld-v2`](https://huggingface.co/datasets/m97j/aw-playworld-v2).

## How to Load (Exact Verified Representation)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3-8B-Base"
base_rev = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
adapter_repo = "m97j/aw-v2-ap-adapters"
subfolder = "ap1-s42-relaxed"  # or "ap1-s42", "ap1-s43", "ap1-s44"

tokenizer = AutoTokenizer.from_pretrained(adapter_repo, subfolder=subfolder)
base = AutoModelForCausalLM.from_pretrained(
    base_id,
    revision=base_rev,
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    device_map="auto",
)
# Keep unmerged PEFT BF16 (do NOT call merge_and_unload in BF16).
model = PeftModel.from_pretrained(base, adapter_repo, subfolder=subfolder)
model.eval()
```

## Intended Use, Limitations, and License

- **Research artifact only:** These adapters are trained specifically for structured JSON planning in synthetic `PlayWorld v1` while retaining Phase-1 math reasoning (`GSM8K`/`MATH`, `81.6%–82.6%`); they are not general-purpose chat assistants.
- **Single-seed relaxed-KL scope:** `ap1-s42-relaxed` is a pre-registered single-seed sensitivity arm (`seed = 42`) that had not plateaued on `train-ap-val` by update `400`; multi-seed replication of relaxed-KL scaling remains future work.
- **License:** Adapter weights inherit the **Apache-2.0** license of `Qwen/Qwen3-8B-Base`. Axiom-World training and evaluation code is released under the **MIT License**.

## Citation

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
