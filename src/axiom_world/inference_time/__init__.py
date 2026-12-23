"""Inference-time search and sequential Monte Carlo over PlayWorld plans.

This package implements the decision-time computation primitives for Protocol
v2-IT on the fully observable PlayWorld v1 environment:

- Incremental JSON plan prefix parsing (`parser`)
- Deterministic potentials computed from prompt-supplied world rules, plus an
  explicitly labelled privileged BFS upper reference (`potentials`)
- Engine-agnostic sampling, constrained decoding, best-of-N, legality-pruned
  beam search, and step-synchronous SMC (`methods`)
- Unified inference and one-time training compute accounting, together with
  exact binary-verifier GRPO/SMC degeneracy analytics (`ledger`)
"""
from __future__ import annotations

from axiom_world.inference_time.hf_backend import (
    DEFAULT_BASE_OPENER_SEED,
    HFPlayWorldBackend,
    ModelLoadConfig,
    RawGenerationResult,
    enumerate_world_actions,
    format_action_sft_json,
    format_actions_prefix_sft,
    format_scenario_prompt,
    load_playworld_model,
    truncate_after_action_delimiter,
    verify_adapter_file_sha256,
)
from axiom_world.inference_time.ledger import (
    BinaryVerifierDegeneracyMetrics,
    EpisodeComputeRecord,
    InferenceComputeLedger,
    StratumSummary,
    TrainingComputeRecord,
    compute_binary_verifier_degeneracy,
)
from axiom_world.inference_time.methods import (
    ActionProposalBackend,
    MockActionProposalModel,
    ProposalStep,
    SearchOutcome,
    effective_sample_size,
    normalize_log_weights,
    run_best_of_n,
    run_constrained_greedy,
    run_greedy,
    run_legality_pruned_beam,
    run_smc,
    systematic_resample,
)
from axiom_world.inference_time.parser import (
    PrefixParseResult,
    format_plan_json,
    parse_plan_prefix,
    validate_action_grammar,
)
from axiom_world.inference_time.potentials import (
    ActionLegalityPotential,
    PotentialScore,
    PrivilegedBfsDistancePotential,
    SyntaxPrefixPotential,
    TerminalVerifierPotential,
)
from axiom_world.inference_time.stats import (
    PairedContrastResult,
    apply_holm_bonferroni,
    evaluate_paired_contrast,
    paired_bootstrap_ci,
    paired_sign_flip_pvalue,
)

__all__ = [
    "DEFAULT_BASE_OPENER_SEED",
    "ActionLegalityPotential",
    "ActionProposalBackend",
    "BinaryVerifierDegeneracyMetrics",
    "EpisodeComputeRecord",
    "HFPlayWorldBackend",
    "InferenceComputeLedger",
    "MockActionProposalModel",
    "ModelLoadConfig",
    "PairedContrastResult",
    "PotentialScore",
    "PrefixParseResult",
    "PrivilegedBfsDistancePotential",
    "ProposalStep",
    "RawGenerationResult",
    "SearchOutcome",
    "StratumSummary",
    "SyntaxPrefixPotential",
    "TerminalVerifierPotential",
    "TrainingComputeRecord",
    "apply_holm_bonferroni",
    "compute_binary_verifier_degeneracy",
    "effective_sample_size",
    "enumerate_world_actions",
    "evaluate_paired_contrast",
    "format_action_sft_json",
    "format_actions_prefix_sft",
    "format_plan_json",
    "format_scenario_prompt",
    "load_playworld_model",
    "normalize_log_weights",
    "paired_bootstrap_ci",
    "paired_sign_flip_pvalue",
    "parse_plan_prefix",
    "run_best_of_n",
    "run_constrained_greedy",
    "run_greedy",
    "run_legality_pruned_beam",
    "run_smc",
    "systematic_resample",
    "truncate_after_action_delimiter",
    "validate_action_grammar",
    "verify_adapter_file_sha256",
]
