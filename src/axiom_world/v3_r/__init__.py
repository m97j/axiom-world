"""Protocol V3-R Unit 1: Dedicated post-training for unseen-family executable hypothesis synthesis.

Strictly isolated from ``PlayWorld v1``, frozen ``v2.0-CLB``, and untouched frozen
``v3-feasibility-unit1`` evaluation suites (``H_train ∩ H_unseen == ∅``;
``is_v3_completion_claim = false``).
"""

from axiom_world.v3_r.evaluator import (
    ActiveSysIdAnyV3Actor,
    RandomAnyV3Actor,
    evaluate_serving_parity_gate,
    evaluate_v3r_confirmatory_family,
    replay_verify_v3r_episode,
    run_v3r_episode,
    summarize_v3r_arm,
)
from axiom_world.v3_r.leakage import (
    V3RLeakageError,
    assert_records_free_of_unseen_families,
    assert_split_disjointness,
    assert_zero_family_overlap,
)
from axiom_world.v3_r.rewards import (
    RLRewardBreakdown,
    is_lookup_or_constant_hack,
    score_v3r_rl_completion,
    score_v3r_rl_group,
)
from axiom_world.v3_r.sft_data import (
    build_actor_view_any_v3,
    build_rl_prompt_records,
    build_sft_turns_from_episodes,
)
from axiom_world.v3_r.train_families import (
    TRAIN_FAMILY_NAMES,
    UNSEEN_FAMILY_NAMES,
    build_h_train_episodes,
    compute_any_cost_normalized_eig,
    compute_any_exact_posterior,
    compute_any_posterior_predictive,
    compute_any_step_regret,
    enumerate_disjoint_state_pools,
    evaluate_any_v3_mechanism,
    evaluate_train_mechanism,
    get_any_v3_family,
    get_train_family,
    get_train_reference_code,
    verify_train_episode_invariants,
)

__all__ = [
    "ActiveSysIdAnyV3Actor",
    "RLRewardBreakdown",
    "RandomAnyV3Actor",
    "TRAIN_FAMILY_NAMES",
    "UNSEEN_FAMILY_NAMES",
    "V3RLeakageError",
    "assert_records_free_of_unseen_families",
    "assert_split_disjointness",
    "assert_zero_family_overlap",
    "build_actor_view_any_v3",
    "build_h_train_episodes",
    "build_rl_prompt_records",
    "build_sft_turns_from_episodes",
    "compute_any_cost_normalized_eig",
    "compute_any_exact_posterior",
    "compute_any_posterior_predictive",
    "compute_any_step_regret",
    "enumerate_disjoint_state_pools",
    "evaluate_any_v3_mechanism",
    "evaluate_serving_parity_gate",
    "evaluate_train_mechanism",
    "evaluate_v3r_confirmatory_family",
    "get_any_v3_family",
    "get_train_family",
    "get_train_reference_code",
    "is_lookup_or_constant_hack",
    "replay_verify_v3r_episode",
    "run_v3r_episode",
    "score_v3r_rl_completion",
    "score_v3r_rl_group",
    "summarize_v3r_arm",
    "verify_train_episode_invariants",
]
