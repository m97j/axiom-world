# Protocol v1 — Amendment Log

Protocol v1.0 was frozen before run 1. Every subsequent deviation is recorded
here as a numbered entry. The protocol text itself is never edited in place;
`docs/protocols/v1/experiment_protocol_v1.md` carries the v1.4 text, and this log
is the record of how it got there.

Each entry states: what changed, when, why, and — critically — **what it does and
does not affect**. An amendment that changes what a headline number means is a
different kind of event from one that adds a diagnostic, and the log must make
that distinction legible.

> **Status of this file.** Reconstructed at repository tag `v1.0.1` from the protocol's own version history and the arm closure notes.
> If the dates or numbers differ, they must be corrected. Correcting this reconstruction is not itself an amendment.

---

## A-1 — Adapter contract widened `2026-08-02`

- **Protocol version:** v1.0 → v1.1
- **Change:** Trainable set extended to include `lm_head` and `embed_tokens`
  (`modules_to_save`), where previously LoRA adapters covered attention and MLP
  projections only.
- **Reason:** Adapter-only training on a base checkpoint leaves control-token
  embeddings and their logit rows frozen, so the model cannot emit chat-template
  terminal tokens. Observed as 100% output truncation under a normal-looking loss
  curve. Mechanism confirmed by token-level NLL replay: content-token NLL fell
  1.26 → 0.38 while terminal-token NLL stayed at 7.9.
- **Affects:** All arms. Every pre-fix run is void and is excluded from every
  reported number. Post-fix verification: truncation 100% → 0%, P1 holdout
  .844 / .834.
- **Does not affect:** Evaluation suites, scoring, statistics plan, champion
  selection rule.
- **Record:** `docs/experiments/v1/adapter_contract_termination.md`

## A-2 — GRPO arm closed `2026-08-06`

- **Protocol version:** v1.2 → v1.3
- **Change:** The verifier-rewarded RL arm (B6) is closed rather than iterated.
  A second reward design (pass-gated, B6-R) was run as a control and also failed.
- **Reason:** GRPO regressed the champion (ID −16 pp). The first hypothesis —
  reward shaping — was falsified by the B6-R control. Episode-level flip analysis
  showed recovery was adversarial-local (net +15/300 there, ±6 elsewhere) and
  that 100% of pass→fail regressions carried `required_component_failed`. The
  binding constraint was the training scenario pool: 50–70% zero-variance reward
  groups (advantage starvation) with policy entropy collapsing 0.15 → 0.008.
- **Affects:** Champion remains the two-stage SFT checkpoint; no RL-derived
  checkpoint enters the reported set.
- **Does not affect:** All non-RL arms and their statistics.
- **Record:** `docs/experiments/v1/b6_grpo_closure.md`

## A-3 — Estimator ablations descoped `2026-08-13`

- **Protocol version:** v1.3 → v1.4
- **Change:** Pre-registered ablations over the advantage estimator (E-RLOO,
  E-RANDPAIR and the remainder of that family) are withdrawn and will not be run.
- **Reason:** A-2 localised the failure to data diversity and regularisation, not
  to the estimator. RLOO shares the same group-relative structure, so the prior
  probability that swapping estimators changes the conclusion is low, and the
  compute is better spent on the 3-seed confirmation.
- **Affects:** The pre-registered experiment matrix is reduced. Withdrawal is
  recorded with its reasoning so that the descope is auditable rather than
  silent — an unrun pre-registered arm must never be simply absent.
- **Does not affect:** Any reported number.

## A-4 — Final confirmation narrowed to a 3-seed replication `2026-08-17`

- **Protocol version:** v1.4
- **Change:** Gate G6 is a 3-seed replication of the champion contrast only
  (B4v2 and A2v2 reseeded at s43 / s44), judged by sign consistency across all
  suite × seed cells, rather than a broader re-run.
- **Reason:** Compute released by A-3, directed at the claim that carries the
  report's headline.
- **Outcome:** PASS — 5/5 suites sign-consistent, Δ +.10 to +.22 throughout,
  B4v2 seed sd ≤ .022.
- **Note:** One intermediate FAIL was traced to a plumbing error — a summary read
  before the `b4v2-s42` baseline evaluation had been fetched — not to a
  scientific result. Documented rather than quietly re-run.

## A-5 — Documentary correction of v1 evaluation suite descriptions and Track-A adapter contract disclosure `2026-12-15`

- **Protocol version:** v1.4 (post-closure documentary correction; published in
  Technical Report v1.3 under Protocol Index Rule 3)
- **Change:** Records a dated documentary correction to (a) three evaluation
  suite descriptions in `docs/protocols/v1/experiment_protocol_v1.md` §4.3
  (`eval-template-OOD`, `eval-rule-OOD`, `eval-adversarial`) and the reading of
  §6 champion-selection criteria that reference those suites (Stage-1
  reward-hacking constraint on `eval-adversarial` and Stage-3 Tie-breaker 1 on
  `eval-rule-OOD`), and (b) the v1 technical report's statement that the v2
  adapter contract (`modules_to_save: [lm_head, embed_tokens]`) was applied
  uniformly across both tracks. The closed protocol text
  (`experiment_protocol_v1.md`) is not edited in place.
- **Reason:** Post-closure code and notebook audit
  (`scripts/data/v1/build_eval_suites.py`,
  `scripts/data/v1/build_training_data.py`,
  `src/axiom_world/worlds/playworld/scenario.py`,
  `data/v1/eval_suites/freeze_manifest.json`, and
  `notebooks/protocol_v1/aw_07_b4.ipynb`, `aw_08_b5.ipynb`) established:
  1. `eval_template_ood` uses the same `_grid_world` generator, graph size (6),
     prompt template, and rule-primitive list (`movement`, `collection`,
     `deposit`) as `eval_id` and `train-fam0`/`train-fam1`, differing only in
     per-suite RNG seed and family identifier. It tests additional
     in-distribution draws rather than unseen world templates.
  2. `eval_comp_ood` (`movement`, `collection`, `capacity`, `deposit`) remains
     a genuine compositional-OOD suite: no training family combines `capacity`
     and `deposit`.
  3. `eval_rule_ood` (`movement`, `energy_budget`, `collection`, `capacity`,
     `deposit`) introduces no unseen active rule primitive: `energy_budget`
     already appears in `train-fam3`, and the flag is inert in
     `ScenarioGenerator` and `TransitionEngine` (energy cost and `REST` are
     active in all worlds). Its active mechanics match `eval_comp_ood`, making
     it a second compositional-OOD draw rather than rule extrapolation.
  4. `eval_adversarial` (`movement`, `capacity`, `deposit`) omits `collection`,
     so `_grid_world` creates no resources and `_make_goal` falls through to
     `Goal(kind="reach_location")`. It contains no hand-written traps,
     illegal-but-plausible action bait, or rejection-style scoring; it tests
     resource-free point-to-point navigation.
  5. Track B (`B1v2 → B4v2 → B5/B6`) carried `modules_to_save: [lm_head,
     embed_tokens]` (506 saved adapter tensors), whereas Track A
     (`A1v2 → A2v2`) launched from `configs/protocols/v1/a1_playworld_sft.yaml`
     without `modules_to_save` (`modules_to_save: null`, 504 LoRA tensors).
     `A2v2`'s ~1,490/1,500 output-truncation tail is therefore confounded with
     the absent `modules_to_save` contract on Track A and cannot be attributed
     solely to Phase-1 data volume.
  6. `aw_08_b5.ipynb` confirms that `B5` (`4c45da`) trained from the verified
     `B4v2` adapter (`c56ed2`, `sha256:d4fcacdd…`); only the static header
     comment in `configs/protocols/v1/b5_playworld_dpo.yaml` (citing pre-freeze
     `B4` `72f4f6`) is stale.
- **Affects:** Prose interpretations of `eval_template_ood` (surface
  robustness), `eval_rule_ood` (rule extrapolation), and `eval_adversarial`
  (trap avoidance / reward-hacking constraint); reading of §6 Stage-1
  reward-hacking constraint and Stage-3 Tie-breaker 1; and interpretation of
  the `B4v2` vs. `A2v2` contrast (which compares two-stage SFT with
  `modules_to_save` against direct task tuning without `modules_to_save`).
- **Does not affect:** Any frozen evaluation episode, dataset fingerprint
  (`sha256:3cdcbc30…`), training run, adapter hash, recorded pass rate, mean
  score, paired delta, bootstrap CI, permutation p-value, Gate G6
  sign-consistency verdict (15/15 positive), `eval_comp_ood`'s status as
  genuine compositional OOD, the `B5` vs. `B4v2` null DPO finding, or the
  `B6`/`B6-R` GRPO post-mortem.
- **Record:** `docs/reports/v1/axiom-world-tech-report-v1.md` (Technical Report v1.3).

---

## Amendment discipline

1. Amendments are appended. Existing entries are not rewritten.
2. An amendment that voids prior runs must say so explicitly and name them.
3. A withdrawn pre-registered arm requires an amendment; silence is not
   permitted.
4. Amendments record decisions about the *protocol*. Findings belong in the
   report; mechanism write-ups belong in `docs/experiments/v1/`.
