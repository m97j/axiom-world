# Documentation Map

Axiom-World separates two kinds of documents, and they age differently.

- **Records** describe *what was done under a specific protocol*. They are
  frozen once their protocol closes and are never edited in place; corrections
  are amendment entries. Records are stored under a protocol-version directory.
- **Specifications and guides** describe *how the machinery works right now*.
  They are living documents and are stored unversioned.

| Path | Kind | Contents |
|---|---|---|
| `docs/protocols/` | record | Pre-registration documents and amendment logs, by version. Start at [`protocols/README.md`](protocols/README.md). |
| `docs/reports/` | record | Curated technical reports and formal notes, by protocol version (`v1/`, `v2/`, `v3/`). |
| `docs/experiments/` | record | Closure notes and post-mortems for individual experiment arms, by protocol version. |
| `docs/specs/` | living | Contracts the machinery must satisfy: [`verifier-contract.md`](specs/verifier-contract.md), [`adapter-contract.md`](specs/adapter-contract.md), [`metrics-definitions.md`](specs/metrics-definitions.md). |
| `docs/roadmap.md` | living | Track sequencing and what each protocol version is for. |
| `CHANGELOG.md` | living | Repository-level changes, by tag. |

## Reading order for a newcomer

1. [`docs/roadmap.md`](roadmap.md) — what this project is trying to establish.
2. [`docs/protocols/README.md`](protocols/README.md) — which protocol produced which claims.
3. [`docs/reports/v1/axiom-world-tech-report-v1.md`](reports/v1/axiom-world-tech-report-v1.md) — Protocol v1.4 recipe-comparison results (Tech Report v1.3).
4. [`docs/reports/v2/axiom-world-tech-report-v2.md`](reports/v2/axiom-world-tech-report-v2.md) — consolidated Protocol v2 Technical Report v2.0 (Zenodo v2.0 [`10.5281/zenodo.25741072`](https://doi.org/10.5281/zenodo.25741072) · Concept DOI [`10.5281/zenodo.25741071`](https://doi.org/10.5281/zenodo.25741071), unifying `v2-IT Unit 1`, Feynman–Kac formal audit, `v2-AP Units 1–1b`, and `v2.4-CLB` early closure).
5. Component v2 studies: [`v2-it-unit1-smc-report.md`](reports/v2/v2-it-unit1-smc-report.md), [`v2-it-feynman-kac-formal-note.md`](reports/v2/v2-it-feynman-kac-formal-note.md), [`v2-ap-unit1-rl-report.md`](reports/v2/v2-ap-unit1-rl-report.md), and [`v2-ap-unit1b-rl-report.md`](reports/v2/v2-ap-unit1b-rl-report.md).
6. Protocol v3 feasibility diagnostic & dedicated post-training (`docs/roadmap.md` §9, §13; bounded units, not a claim of v3 completion): [`v3-feasibility-unit1-report.md`](reports/v3/v3-feasibility-unit1-report.md) ([registration](protocols/v3/v3_feasibility_pilot_registration.md)) and [`v3-r-unit1-report.md`](reports/v3/v3-r-unit1-report.md) ([design note](protocols/v3/v3_r_unit1_design_note.md), [registration](protocols/v3/v3_r_unit1_registration.md), [`A-V3R1-1`](protocols/v3/v3_r_unit1_amendments.md)).
7. [`docs/specs/verifier-contract.md`](specs/verifier-contract.md) — why the numbers are checkable.

## Stable paths

`docs/experimental-protocol.md` is a permanent stub preserving a path cited by
the published v1.0 report. Do not delete it. Any future restructure must leave
externally cited paths resolvable in the same way.
