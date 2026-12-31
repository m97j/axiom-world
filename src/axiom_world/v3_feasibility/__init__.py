"""Isolated Protocol v3 feasibility diagnostic: executable hypotheses & EIG experiments.

Strictly separated from ``PlayWorld v1`` and frozen ``v2.0-CLB`` modules
(``docs/roadmap.md`` §13; ``is_v3_completion_claim = false``).
"""

from axiom_world.v3_feasibility.actors import (
    DirectLLMActor,
    ExecutableHypothesisLLMActor,
    GenerationOutput,
    HuggingFaceChatGenerator,
    SMCHypothesisLLMActor,
    TextGenerator,
    execute_hypotheses_for_held_out,
    extract_json_object,
)
from axiom_world.v3_feasibility.baselines import (
    ActiveSysIdEigActor,
    DiagnosticActor,
    FixedSequenceActor,
    HeldOutPredictionResult,
    HypothesisRecord,
    PrivilegedOracleActor,
    RandomExperimentActor,
    StepAction,
)
from axiom_world.v3_feasibility.bayesian_eig import (
    ExactBayesianReference,
    compute_cost_normalized_eig,
    compute_eig_bits,
    compute_exact_posterior,
    compute_posterior_predictive,
    compute_step_regret,
)
from axiom_world.v3_feasibility.leakage_guard import LeakageGuard, LeakageViolationError
from axiom_world.v3_feasibility.mechanisms import (
    FAMILY_NAMES,
    ActorObservationView,
    DiagnosticEpisode,
    InterventionSpec,
    MechanismFamily,
    Observation,
    build_diagnostic_suites,
    evaluate_mechanism,
    fingerprint_episodes,
    get_family,
)
from axiom_world.v3_feasibility.metrics import (
    EpisodeResult,
    StepTrace,
    compute_ece,
    evaluate_confirmatory_contrasts,
    holm_bonferroni_adjust,
    paired_bootstrap_ci,
    paired_sign_flip_permutation_p,
    replay_verify_episode_trace,
    score_held_out_predictions,
    summarize_condition_suite,
)
from axiom_world.v3_feasibility.runner import (
    aggregate_pilot_report,
    evaluate_pre_pilot_gate,
    load_frozen_suites,
    run_episode,
)
from axiom_world.v3_feasibility.sandbox import SafeHypothesisSandbox, SandboxExecResult

__all__ = [
    "ActiveSysIdEigActor",
    "ActorObservationView",
    "DiagnosticActor",
    "DiagnosticEpisode",
    "DirectLLMActor",
    "EpisodeResult",
    "ExactBayesianReference",
    "ExecutableHypothesisLLMActor",
    "FAMILY_NAMES",
    "FixedSequenceActor",
    "GenerationOutput",
    "HeldOutPredictionResult",
    "HuggingFaceChatGenerator",
    "HypothesisRecord",
    "InterventionSpec",
    "LeakageGuard",
    "LeakageViolationError",
    "MechanismFamily",
    "Observation",
    "PrivilegedOracleActor",
    "RandomExperimentActor",
    "SMCHypothesisLLMActor",
    "SafeHypothesisSandbox",
    "SandboxExecResult",
    "StepAction",
    "StepTrace",
    "TextGenerator",
    "aggregate_pilot_report",
    "build_diagnostic_suites",
    "compute_cost_normalized_eig",
    "compute_ece",
    "compute_eig_bits",
    "compute_exact_posterior",
    "compute_posterior_predictive",
    "compute_step_regret",
    "evaluate_confirmatory_contrasts",
    "evaluate_mechanism",
    "evaluate_pre_pilot_gate",
    "execute_hypotheses_for_held_out",
    "extract_json_object",
    "fingerprint_episodes",
    "get_family",
    "holm_bonferroni_adjust",
    "load_frozen_suites",
    "paired_bootstrap_ci",
    "paired_sign_flip_permutation_p",
    "replay_verify_episode_trace",
    "run_episode",
    "score_held_out_predictions",
    "summarize_condition_suite",
]
