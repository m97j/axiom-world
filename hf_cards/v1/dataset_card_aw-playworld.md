---
license: mit
task_categories:
  - text-generation
language:
  - en
tags:
  - planning
  - synthetic
  - verifiable-environment
  - preference-pairs
  - frozen-benchmark
pretty_name: "Axiom-World PlayWorld (frozen v1 artifacts)"
---

# aw-playworld — PlayWorld frozen training & evaluation artifacts (protocol v1)

Fully **synthetic** planning data for the PlayWorld environment of the
Axiom-World project: rule-parameterized worlds, goals, and structured-JSON
plans, all generated and verified by a deterministic transition engine
(no LLM-generated labels, no human data).

- **Code & environment generator:** https://github.com/m97j/axiom-world (tag `v1.0.0`; current `main` carries Technical Report v1.3)
- **Tech report (v1.3 / all versions):** Version DOI [10.5281/zenodo.25619727](https://doi.org/10.5281/zenodo.25619727) · Concept DOI [10.5281/zenodo.22052148](https://doi.org/10.5281/zenodo.22052148)

## Contents

| path | what | records | integrity |
|---|---|---|---|
| `train/v1/playworld_sft.jsonl` | oracle-derived SFT episodes | 2,000 | canonical fingerprint `sha256:54fcb1d3…` |
| `preference_train/…/playworld_preference*.jsonl` | verifier-mined preference pairs (chosen must PASS) | — | `sha256:5856b5c5…` (a1v2 mining) |
| `eval/…` | **frozen** evaluation suites: `eval_id`, `eval_template_ood`, `eval_comp_ood`, `eval_rule_ood`, `eval_adversarial` — 300 episodes each | 1,500 | freeze fingerprint `sha256:3cdcbc30…` |

Suites are split at the **scenario-family** level; the evaluation harness
hard-fails on any fingerprint mismatch.

**Documentary correction (Technical Report v1.3, Amendment A-5):** The v1.0
protocol and card originally described `eval_template_ood` as unseen world
templates, `eval_rule_ood` as an unseen rule primitive, and `eval_adversarial`
as hand-written traps. Code audit of `scripts/data/v1/build_eval_suites.py`,
`scripts/data/v1/build_training_data.py`, and `scenario.py` established the
actual implemented axes of the frozen suites (no frozen episode or fingerprint
changed):

- `eval_id` and `eval_template_ood` share the same `_grid_world` generator,
  size (6), prompt template, and primitives (`movement`, `collection`,
  `deposit`), differing only in per-suite RNG seed and family ID (`eval_template_ood`
  is therefore an additional in-distribution draw).
- `eval_comp_ood` (`movement`, `collection`, `capacity`, `deposit`) is a
  **genuine compositional-OOD** suite: no training family combines `capacity`
  and `deposit`.
- `eval_rule_ood` adds `energy_budget`, which also appears in `train-fam3` and
  is inert in the generator and engine; its active mechanics match
  `eval_comp_ood` (a second compositional-OOD draw rather than rule
  extrapolation).
- `eval_adversarial` (`movement`, `capacity`, `deposit`) omits `collection`, so
  no resources are generated and all goals fall through to `reach_location`; it
  contains no hand-written traps or rejection bait and tests resource-free
  navigation.

## Provenance & determinism

Episodes are produced by a BFS oracle over the deterministic transition
engine. The v1 SFT builder had non-deterministic tie-breaking; this artifact
is the **frozen** re-build all v2 experiments consumed (protocol amendment
logged). Consume via the repo's `scripts/fetch_dataset.py`, which verifies
fingerprints before use.

## Uses & limitations

Built for controlled recipe comparison, not as a general planning benchmark.
If you use the frozen suites, do not train on any family present in them —
the repo's data loader enforces this leakage gate for you.

## Citation

Cite the Axiom-World tech report (see `CITATION.cff` in the code repo).
