# Changelog

Repository-level changes. Scientific claims are not recorded here — those live in
protocol records under `docs/protocols/` and `docs/reports/`.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning is [SemVer](https://semver.org/) applied to the repository as an
artifact, and is independent of protocol version numbers.

## [Unreleased]

### Added
- Protocol v1 Amendment **A-5** (`docs/protocols/v1/amendments.md`) recording the post-closure documentary correction of three v1 evaluation suite descriptions (`eval_template_ood`, `eval_rule_ood`, `eval_adversarial`), the Track-A `modules_to_save: null` adapter-contract disclosure, and confirmation of `B5`'s verified `B4v2` parent lineage.
- Pre-selection catastrophic-failure adjudication procedure (`docs/protocols/v2/catastrophe_adjudication_v2.md`, `clb-catastrophic-audit-v2`) bound to the strict parent v1.4 definition.
- Pre-selection exploratory development record (`docs/reports/v2/clb-pre-selection-exploratory-record.md`) and curated CLB development engineering notes (`docs/reports/v2/serving-engine-development.md`, `clb-serving-integration.md`, `clb-preparation-validation.md`).
- Dated CLB Cycle 1 early-closure amendment **`v2.4-CLB`** (`docs/protocols/v2/amendments.md`, `2026-12-16`), closing Cycle 1 at reduced exploratory scope with zero Stage-1-eligible checkpoints and recording protected §14 canonical distributed RL and unrun arms explicitly as `not run`.
- **Protocol v2-IT Unit 1** pre-registration (`docs/protocols/v2/v2_it_unit1_registration.md`, frozen prior to execution at commit `eb8badd`), companion Feynman–Kac formal note (`docs/reports/v2/v2-it-feynman-kac-formal-note.md`), configuration (`configs/protocols/v2_it/unit1_playworld_v1.yaml`), batched inference-time engine and paired statistical evaluation modules (`src/axiom_world/inference_time/`, `scripts/v2_it/`, `tests/test_v2_it_unit1.py`), and completed 275-cell technical report (`docs/reports/v2/v2-it-unit1-smc-report.md`).
- **Protocol v2-AP Units 1 & 1b** pre-registrations (`docs/protocols/v2/v2_ap_unit1_registration.md`, `v2_ap_unit1b_registration.md`), pre-confirmatory amendment logs (`v2_ap_unit1_amendments.md`, `v2_ap_unit1b_amendments.md`), configurations (`configs/protocols/v2_ap/`), regularized single-GPU online RL machinery (`src/axiom_world/v2_ap/`, `scripts/v2_ap/`, `tests/test_v2_ap_unit1.py`, `tests/test_v2_ap_unit1b.py`), and completed technical reports (`docs/reports/v2/v2-ap-unit1-rl-report.md`, `v2-ap-unit1b-rl-report.md`).
- **Technical Report v2.0** (`docs/reports/v2/axiom-world-tech-report-v2.md`, Zenodo Concept DOI `10.5281/zenodo.25741071`, Version DOI `10.5281/zenodo.25741072`, separate archival record continuing Protocol v1 Concept DOI `10.5281/zenodo.22052148`), consolidating `v2-IT Unit 1`, Feynman–Kac formal audit, `v2-AP Units 1–1b`, unified compute-performance Pareto analysis, secondary single-GPU systems profiling, and `v2.4-CLB` Cycle 1 early-closure accounting.
- Public Protocol v2 Hugging Face cards (`hf_cards/v2/dataset_card_aw-playworld-v2.md`, `hf_cards/v2/model_card_aw-v2-ap-adapters.md`) accompanying [`m97j/aw-playworld-v2`](https://huggingface.co/datasets/m97j/aw-playworld-v2) and [`m97j/aw-v2-ap-adapters`](https://huggingface.co/m97j/aw-v2-ap-adapters) in the unified `m97j/axiom-world` collection.

### Changed
- **Technical Report v1.3** (`docs/reports/v1/axiom-world-tech-report-v1.md`): documentary correction only — no v1 frozen episode, run, hash, score, paired delta, or Gate G6 verdict changed. Narrowed descriptions of `eval_template_ood`, `eval_rule_ood`, and `eval_adversarial` (`eval_comp_ood` unchanged), disclosed Track-A `modules_to_save: null` asymmetry, noted the stale static comment in `b5_playworld_dpo.yaml`, and synchronized `v2.0-CLB` (`frozen 2026-08-30`) and forward roadmap status.
- Amended Protocol Index Rule 3 (`docs/protocols/README.md`) to permit dated, versioned documentary corrections to closed records while keeping closed records immutable in place, and synchronized lineage entries for `v2.4-CLB` and `v2-IT` Unit 1.
- Updated `docs/roadmap.md`, `README.md`, `docs/README.md`, `CITATION.cff`, and `hf_cards/v1/` cards to align with Technical Report v1.3, `v2.4-CLB` early closure, `v2-IT` Unit 1 completion, and current repository paths.


## [2.0.0] — 2026-08-30
### Changed

- Reclassified the closed-loop protocol from `v3.0-CLB` to `v2.0-CLB` before canonical experimental execution; protocol records moved from `docs/protocols/v3/` to `docs/protocols/v2/`.
- Preserved the earlier `v3.0-CLB` freeze/seal commits and tag as immutable historical provenance.
- Reorganized the forward research roadmap under Protocol v2:
  `v2-CLB` for closed-loop belief/interaction,
  `v2-AP` for agent-capability and Phase-1 scaling,
  and `v2-WE` for controlled world-complexity extension.
- Updated repository documentation, protocol indexes, roadmap references, and v1 failure-analysis/report documentation to match the revised lineage.

## [1.0.1] — 2026-08-28

Repository restructure. **No experimental result, artifact, hash, or number is
affected by this release.**

### Added
- Protocol-version layering for records: `docs/protocols/vN/`,
  `docs/reports/vN/`, `docs/experiments/vN/`, `configs/protocols/vN/`,
  `scripts/data/vN/`, `scripts/diagnostics/vN/`, `data/vN/`, `hf_cards/vN/`,
  `notebooks/protocol_vN/`.
- `src/axiom_world/worlds/` with a name-based `registry`, so a second world
  implementation can be added without touching the training or evaluation
  entry points.
- `docs/specs/` holding the contracts the machinery must satisfy
  (verifier, adapter, metric definitions).
- `docs/README.md`, `docs/protocols/README.md`, `docs/roadmap.md`,
  `docs/protocols/v1/amendments.md`, and this changelog.
- `scripts/audits/` for integrity checks that apply to every protocol.

### Changed
- `src/axiom_world/playworld/` → `src/axiom_world/worlds/playworld/`; imports
  updated. No behavioural change.
- `configs/experiments/` → `configs/protocols/v1/`.
- Protocol v1.4 document → `docs/protocols/v1/experiment_protocol_v1.md`.
- Arm closure notes → `docs/experiments/v1/`.
- Documentation references now cite the Zenodo **concept** DOI
  ([10.5281/zenodo.22052148](https://doi.org/10.5281/zenodo.22052148)), which
  always resolves to the latest version. The report itself continues to carry
  its version DOI, where citing a fixed version is correct.

### Preserved
- `docs/experimental-protocol.md` remains as a stub. The published v1.0 report
  cites that path; it must not 404.
- Tag `v1.0.0` is unmoved and continues to name the tree the v1.0 report
  describes.

### Verified
- All 54 CPU contract tests pass before and after the restructure.

## [1.0.0] — 2026-08-23

First public release. Protocol v1.4 complete: environment, frozen evaluation
suites, full experiment matrix, 3-seed confirmation, technical report,
curated champion adapter, and datasets.

[Unreleased]: https://github.com/m97j/axiom-world/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/m97j/axiom-world/compare/v1.0.1...v2.0.0
[1.0.1]: https://github.com/m97j/axiom-world/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/m97j/axiom-world/releases/tag/v1.0.0
