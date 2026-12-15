"""Deterministic potentials for PlayWorld v1 inference-time search and SMC.

Potentials are partitioned strictly by information access:

- Non-privileged potentials (`privileged = False`), computed exclusively from
  the prompt-supplied PlayWorld specification, initial state, goal, and closed
  action grammar:
  - ``SyntaxPrefixPotential``: incremental JSON plan grammar validity.
  - ``ActionLegalityPotential``: prefix replay legality via ``TransitionEngine``.
  - ``TerminalVerifierPotential``: exact episode verification via
    ``default_playworld_verifier()``.
- Privileged upper reference (`privileged = True`):
  - ``PrivilegedBfsDistancePotential``: shortest remaining BFS distance to the
    goal via ``oracle.solve``. Reported strictly as a labelled upper reference,
    never as a competing non-privileged method.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from axiom_world.core.enums import VerificationStatus
from axiom_world.inference_time.parser import parse_plan_prefix
from axiom_world.verifiers.base import Verifier
from axiom_world.verifiers.hybrid import default_playworld_verifier
from axiom_world.worlds.playworld.engine import TransitionEngine
from axiom_world.worlds.playworld.oracle import solve
from axiom_world.worlds.playworld.spec import Action, Scenario, WorldState


def _safe_log_weight(weight: float) -> float:
    return math.log(weight) if weight > 0.0 else -math.inf


@dataclass(frozen=True)
class PotentialScore:
    """Output of evaluating a single deterministic potential."""

    weight: float
    log_weight: float
    valid: bool
    reason_code: str
    privileged: bool
    verifier_calls: int
    metadata: dict[str, Any] = field(default_factory=dict)


class SyntaxPrefixPotential:
    """Indicator potential for incremental PlayWorld JSON prefix validity."""

    name: str = "syntax_prefix"
    privileged: bool = False

    def score_text(self, text: str) -> PotentialScore:
        parsed = parse_plan_prefix(text)
        weight = 1.0 if parsed.syntax_valid else 0.0
        return PotentialScore(
            weight=weight,
            log_weight=_safe_log_weight(weight),
            valid=parsed.syntax_valid,
            reason_code=parsed.reason_code,
            privileged=False,
            verifier_calls=0,
            metadata={
                "is_complete": parsed.is_complete,
                "completed_action_count": len(parsed.actions),
            },
        )


class ActionLegalityPotential:
    """Indicator potential checking prefix legality in the prompt-supplied world."""

    name: str = "action_legality"
    privileged: bool = False

    def score_actions(self, scenario: Scenario, actions: Sequence[Action]) -> PotentialScore:
        """Replay an action prefix from ``scenario.initial_state``."""
        if len(actions) > scenario.step_limit:
            return PotentialScore(
                weight=0.0,
                log_weight=-math.inf,
                valid=False,
                reason_code="step_limit_exceeded",
                privileged=False,
                verifier_calls=1,
                metadata={"steps_replayed": scenario.step_limit, "goal_reached": False},
            )

        engine = TransitionEngine(scenario.spec)
        state = scenario.initial_state
        for index, action in enumerate(actions):
            result = engine.step(state, action)
            if not result.legal or result.next_state is None:
                return PotentialScore(
                    weight=0.0,
                    log_weight=-math.inf,
                    valid=False,
                    reason_code=result.reason_code,
                    privileged=False,
                    verifier_calls=1,
                    metadata={
                        "illegal_at": index,
                        "steps_replayed": index,
                        "current_state": state.model_dump(),
                        "goal_reached": False,
                    },
                )
            state = result.next_state

        reached = scenario.goal.satisfied(state)
        return PotentialScore(
            weight=1.0,
            log_weight=0.0,
            valid=True,
            reason_code="goal_reached" if reached else "legal_prefix",
            privileged=False,
            verifier_calls=1,
            metadata={
                "steps_replayed": len(actions),
                "current_state": state.model_dump(),
                "goal_reached": reached,
            },
        )

    def score_next_action(
        self,
        engine: TransitionEngine,
        state: WorldState,
        action: Action,
        *,
        step_index: int,
        step_limit: int,
        scenario: Scenario,
    ) -> tuple[PotentialScore, WorldState | None]:
        """Incrementally validate one transition from the current legal state."""
        if step_index >= step_limit:
            score = PotentialScore(
                weight=0.0,
                log_weight=-math.inf,
                valid=False,
                reason_code="step_limit_exceeded",
                privileged=False,
                verifier_calls=1,
                metadata={"goal_reached": False},
            )
            return score, None

        result = engine.step(state, action)
        if not result.legal or result.next_state is None:
            score = PotentialScore(
                weight=0.0,
                log_weight=-math.inf,
                valid=False,
                reason_code=result.reason_code,
                privileged=False,
                verifier_calls=1,
                metadata={"goal_reached": False},
            )
            return score, None

        next_state = result.next_state
        reached = scenario.goal.satisfied(next_state)
        score = PotentialScore(
            weight=1.0,
            log_weight=0.0,
            valid=True,
            reason_code="goal_reached" if reached else "legal_step",
            privileged=False,
            verifier_calls=1,
            metadata={
                "current_state": next_state.model_dump(),
                "goal_reached": reached,
            },
        )
        return score, next_state

    def score_text(self, scenario: Scenario, text: str) -> PotentialScore:
        """Parse completed actions from partial or complete JSON and check legality."""
        parsed = parse_plan_prefix(text)
        if not parsed.syntax_valid:
            return PotentialScore(
                weight=0.0,
                log_weight=-math.inf,
                valid=False,
                reason_code=parsed.reason_code,
                privileged=False,
                verifier_calls=0,
                metadata={"is_complete": parsed.is_complete},
            )
        return self.score_actions(scenario, parsed.actions)


class TerminalVerifierPotential:
    """Terminal episode potential backed by the authoritative PlayWorld verifier."""

    name: str = "terminal_verifier"
    privileged: bool = False

    def __init__(self, verifier: Verifier | None = None, *, binary: bool = True) -> None:
        self._verifier = verifier if verifier is not None else default_playworld_verifier()
        self.binary = binary

    def score_text(self, scenario: Scenario, text: str) -> PotentialScore:
        verdict = self._verifier.verify(text, {"scenario": scenario})
        passed = verdict.status is VerificationStatus.PASSED
        raw_score = float(verdict.score) if verdict.score is not None else (1.0 if passed else 0.0)
        if self.binary:
            weight = 1.0 if passed else 0.0
        else:
            weight = raw_score if verdict.reward_eligible else 0.0

        return PotentialScore(
            weight=weight,
            log_weight=_safe_log_weight(weight),
            valid=passed if self.binary else weight > 0.0,
            reason_code=verdict.reason_code,
            privileged=False,
            verifier_calls=1,
            metadata={
                "status": verdict.status.value,
                "passed": passed,
                "verifier_score": raw_score,
            },
        )


class PrivilegedBfsDistancePotential:
    """Privileged upper-reference potential using exact BFS distance-to-goal.

    This potential invokes the classical BFS planner (`oracle.solve`) from the
    current state to score remaining distance to the goal. It is strictly
    marked ``privileged = True`` and must be reported only as a labelled upper
    reference, never as a competing non-privileged method.
    """

    name: str = "privileged_bfs_distance"
    privileged: bool = True

    def __init__(self, beta: float = 0.5, max_states: int = 200_000) -> None:
        if beta <= 0.0:
            raise ValueError("beta must be strictly positive.")
        self.beta = beta
        self.max_states = max_states

    def remaining_distance(
        self,
        scenario: Scenario,
        state: WorldState,
        steps_taken: int,
    ) -> tuple[int | None, int]:
        """Compute exact shortest remaining step count to goal within step_limit."""
        if scenario.goal.satisfied(state):
            return 0, 0
        remaining_budget = scenario.step_limit - steps_taken
        if remaining_budget <= 0:
            return None, 0

        sub_state = state.model_copy(update={"turn": 0})
        sub_scenario = Scenario(
            scenario_id=f"{scenario.scenario_id}-sub-{steps_taken}",
            spec=scenario.spec,
            initial_state=sub_state,
            goal=scenario.goal,
            step_limit=remaining_budget,
        )
        solution = solve(sub_scenario, max_states=self.max_states)
        if not solution.solvable:
            return None, solution.states_expanded
        return len(solution.actions), solution.states_expanded

    def score_state(
        self,
        scenario: Scenario,
        state: WorldState,
        steps_taken: int,
        *,
        previous_distance: int | None = None,
    ) -> PotentialScore:
        """Evaluate either absolute or telescoping BFS distance potential.

        When ``previous_distance`` is supplied, the potential emits the
        telescoping ratio ``exp(-beta * (d_t - d_{t-1}))``, whose product over
        a goal-reaching trajectory depends only on ``d_0`` (preserving exact
        reweighting over valid goal-reaching plans).
        """
        dist, expanded = self.remaining_distance(scenario, state, steps_taken)
        if dist is None:
            return PotentialScore(
                weight=0.0,
                log_weight=-math.inf,
                valid=False,
                reason_code="unsolvable_within_step_limit",
                privileged=True,
                verifier_calls=1,
                metadata={
                    "remaining_bfs_distance": None,
                    "states_expanded": expanded,
                },
            )

        delta = dist if previous_distance is None else (dist - previous_distance)
        log_weight = -self.beta * float(delta)
        weight = math.exp(log_weight)
        return PotentialScore(
            weight=weight,
            log_weight=log_weight,
            valid=True,
            reason_code="goal_reached" if dist == 0 else "solvable_prefix",
            privileged=True,
            verifier_calls=1,
            metadata={
                "remaining_bfs_distance": dist,
                "states_expanded": expanded,
                "telescoping_delta": delta,
            },
        )
