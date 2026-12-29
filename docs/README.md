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
| `docs/reports/` | record | Curated technical reports and formal notes, by protocol version (`v1/`, `v2/`). |
| `docs/experiments/` | record | Closure notes and post-mortems for individual experiment arms, by protocol version. |
| `docs/specs/` | living | Contracts the machinery must satisfy: [`verifier-contract.md`](specs/verifier-contract.md), [`adapter-contract.md`](specs/adapter-contract.md), [`metrics-definitions.md`](specs/metrics-definitions.md). |
| `docs/roadmap.md` | living | Track sequencing and what each protocol version is for. |
| `CHANGELOG.md` | living | Repository-level changes, by tag. |

## Reading order for a newcomer

1. [`docs/roadmap.md`](roadmap.md) — what this project is trying to establish.
2. [`docs/protocols/README.md`](protocols/README.md) — which protocol produced which claims.
3. [`docs/reports/v1/axiom-world-tech-report-v1.md`](reports/v1/axiom-world-tech-report-v1.md) — Protocol v1.4 recipe-comparison results (Tech Report v1.3).
4. [`docs/reports/v2/v2-it-unit1-smc-report.md`](reports/v2/v2-it-unit1-smc-report.md) and [`v2-it-feynman-kac-formal-note.md`](reports/v2/v2-it-feynman-kac-formal-note.md) — Protocol v2-IT Unit 1 decision-time computation results and formal audit.
5. [`docs/reports/v2/v2-ap-unit1-rl-report.md`](reports/v2/v2-ap-unit1-rl-report.md) and [`v2-ap-unit1b-rl-report.md`](reports/v2/v2-ap-unit1b-rl-report.md) — Protocol v2-AP Unit 1 & Unit 1b (3-seed paired-parent replication and relaxed-KL scaling) regularized online RL and unified Pareto analysis.
6. [`docs/specs/verifier-contract.md`](specs/verifier-contract.md) — why the numbers are checkable.

## Stable paths

`docs/experimental-protocol.md` is a permanent stub preserving a path cited by
the published v1.0 report. Do not delete it. Any future restructure must leave
externally cited paths resolvable in the same way.
