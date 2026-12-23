"""Engine-agnostic inference-time search and SMC methods for PlayWorld v1.

Implements the five matched-compute non-privileged methods registered for
Protocol v2-IT Unit 1, plus an explicitly flagged privileged BFS upper
reference mode inside SMC:

1. ``run_greedy``: single-pass greedy decoding.
2. ``run_constrained_greedy``: greedy decoding restricted to prompt-legal actions.
3. ``run_best_of_n``: ``N`` independent full-plan rollouts with terminal verifier
   selection.
4. ``run_legality_pruned_beam``: width-``N`` beam search pruning illegal action
   prefixes at every step.
5. ``run_smc``: ``N``-particle step-synchronous sequential Monte Carlo with
   incremental legality potentials, effective sample size (ESS) monitoring, and
   low-variance systematic resampling (plus optional ``use_privileged_bfs=True``
   upper reference).
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from axiom_world.inference_time.parser import format_plan_json
from axiom_world.inference_time.potentials import (
    ActionLegalityPotential,
    PrivilegedBfsDistancePotential,
    TerminalVerifierPotential,
)
from axiom_world.worlds.playworld.engine import TransitionEngine
from axiom_world.worlds.playworld.oracle import solve
from axiom_world.worlds.playworld.spec import Action, Scenario, WorldState


@dataclass(frozen=True)
class ProposalStep:
    """One proposed action step emitted by a model backend."""

    action: Action
    logprob: float
    prefill_tokens: int
    generated_tokens: int
    stop_after: bool = False
    elapsed_seconds: float = 0.0


class ActionProposalBackend(Protocol):
    """Engine-agnostic interface for step-level PlayWorld action proposals."""

    def propose_greedy(
        self,
        scenario: Scenario,
        prefix_actions: Sequence[Action],
        *,
        allowed_actions: Sequence[Action] | None = None,
    ) -> ProposalStep | None:
        ...

    def propose_samples(
        self,
        scenario: Scenario,
        prefix_actions: Sequence[Action],
        count: int,
        rng: random.Random,
        *,
        allowed_actions: Sequence[Action] | None = None,
    ) -> list[ProposalStep]:
        ...

    def propose_topk(
        self,
        scenario: Scenario,
        prefix_actions: Sequence[Action],
        k: int,
        *,
        allowed_actions: Sequence[Action] | None = None,
    ) -> list[ProposalStep]:
        ...


@dataclass(frozen=True)
class SearchOutcome:
    """Complete outcome and compute accounting for one inference-time episode."""

    method: str
    particle_budget: int
    privileged: bool
    prediction_text: str
    actions: tuple[Action, ...]
    passed: bool
    verifier_score: float
    reason_code: str
    prefill_tokens: int
    generated_tokens: int
    accelerator_seconds: float
    verifier_calls: int
    ess_trace: tuple[float, ...] = ()
    resample_steps: tuple[int, ...] = ()
    active_particles_final: int = 1


def normalize_log_weights(log_weights: Sequence[float]) -> list[float]:
    """Convert log-weights to normalized probabilities summing to 1.0.

    Returns all zeros if every particle has ``-inf`` log-weight (full collapse).
    """
    if not log_weights:
        return []
    max_lw = max(log_weights)
    if not math.isfinite(max_lw):
        return [0.0 for _ in log_weights]
    shifted = [math.exp(lw - max_lw) if math.isfinite(lw) else 0.0 for lw in log_weights]
    total = sum(shifted)
    if total <= 0.0:
        return [0.0 for _ in log_weights]
    return [value / total for value in shifted]


def effective_sample_size(weights: Sequence[float]) -> float:
    """Compute Kish effective sample size ``(sum w)^2 / sum(w^2)``."""
    total = sum(weights)
    if total <= 0.0:
        return 0.0
    sq_sum = sum(w * w for w in weights)
    if sq_sum <= 0.0:
        return 0.0
    return (total * total) / sq_sum


def systematic_resample(weights: Sequence[float], rng: random.Random) -> list[int]:
    """Low-variance systematic resampling over positive particle weights."""
    n = len(weights)
    if n == 0:
        raise ValueError("weights must be non-empty.")
    total = sum(weights)
    if total <= 0.0:
        raise ValueError("Cannot resample when total weight is non-positive.")

    normalized = [w / total for w in weights]
    cumulative: list[float] = []
    running = 0.0
    for w in normalized:
        running += w
        cumulative.append(running)
    cumulative[-1] = 1.0

    u0 = rng.random() / n
    indices: list[int] = []
    cdf_idx = 0
    for slot in range(n):
        threshold = u0 + slot / n
        while cdf_idx < n - 1 and cumulative[cdf_idx] < threshold:
            cdf_idx += 1
        indices.append(cdf_idx)
    return indices


def _replay_state(scenario: Scenario, actions: Sequence[Action]) -> WorldState | None:
    """Return the final state if ``actions`` is a legal prefix, else ``None``."""
    engine = TransitionEngine(scenario.spec)
    state = scenario.initial_state
    for action in actions:
        res = engine.step(state, action)
        if not res.legal or res.next_state is None:
            return None
        state = res.next_state
    return state


def _verify_candidate(
    scenario: Scenario,
    actions: Sequence[Action],
    terminal_potential: TerminalVerifierPotential,
) -> tuple[str, bool, float, str, int]:
    final_state = _replay_state(scenario, actions)
    text = format_plan_json(actions, final_state=final_state)
    score = terminal_potential.score_text(scenario, text)
    return (
        text,
        bool(score.metadata.get("passed", False)),
        float(score.metadata.get("verifier_score", 0.0)),
        score.reason_code,
        score.verifier_calls,
    )


def run_greedy(
    scenario: Scenario,
    backend: ActionProposalBackend,
    *,
    max_steps: int | None = None,
    terminal_potential: TerminalVerifierPotential | None = None,
) -> SearchOutcome:
    """Single-trajectory greedy action decoding."""
    limit = scenario.step_limit if max_steps is None else min(max_steps, scenario.step_limit)
    verifier = terminal_potential if terminal_potential is not None else TerminalVerifierPotential()

    actions: list[Action] = []
    prefill = 0
    generated = 0
    elapsed = 0.0

    for _ in range(limit):
        step = backend.propose_greedy(scenario, actions)
        if step is None:
            break
        actions.append(step.action)
        prefill += step.prefill_tokens
        generated += step.generated_tokens
        elapsed += step.elapsed_seconds
        if step.stop_after:
            break

    text, passed, v_score, reason, v_calls = _verify_candidate(scenario, actions, verifier)
    return SearchOutcome(
        method="greedy",
        particle_budget=1,
        privileged=False,
        prediction_text=text,
        actions=tuple(actions),
        passed=passed,
        verifier_score=v_score,
        reason_code=reason,
        prefill_tokens=prefill,
        generated_tokens=generated,
        accelerator_seconds=elapsed,
        verifier_calls=v_calls,
    )


def run_constrained_greedy(
    scenario: Scenario,
    backend: ActionProposalBackend,
    *,
    max_steps: int | None = None,
    terminal_potential: TerminalVerifierPotential | None = None,
) -> SearchOutcome:
    """Greedy decoding constrained at every step to prompt-legal actions."""
    limit = scenario.step_limit if max_steps is None else min(max_steps, scenario.step_limit)
    verifier = terminal_potential if terminal_potential is not None else TerminalVerifierPotential()
    engine = TransitionEngine(scenario.spec)

    state = scenario.initial_state
    actions: list[Action] = []
    prefill = 0
    generated = 0
    elapsed = 0.0
    v_calls = 0

    for _ in range(limit):
        if scenario.goal.satisfied(state):
            break
        legal = engine.legal_actions(state)
        v_calls += 1
        if not legal:
            break
        step = backend.propose_greedy(scenario, actions, allowed_actions=legal)
        if step is None:
            break
        transition = engine.step(state, step.action)
        v_calls += 1
        if not transition.legal or transition.next_state is None:
            break
        actions.append(step.action)
        state = transition.next_state
        prefill += step.prefill_tokens
        generated += step.generated_tokens
        elapsed += step.elapsed_seconds
        if step.stop_after or scenario.goal.satisfied(state):
            break

    text, passed, v_score, reason, term_calls = _verify_candidate(scenario, actions, verifier)
    return SearchOutcome(
        method="constrained_greedy",
        particle_budget=1,
        privileged=False,
        prediction_text=text,
        actions=tuple(actions),
        passed=passed,
        verifier_score=v_score,
        reason_code=reason,
        prefill_tokens=prefill,
        generated_tokens=generated,
        accelerator_seconds=elapsed,
        verifier_calls=v_calls + term_calls,
    )


def run_best_of_n(
    scenario: Scenario,
    backend: ActionProposalBackend,
    *,
    n: int,
    rng: random.Random,
    max_steps: int | None = None,
    terminal_potential: TerminalVerifierPotential | None = None,
) -> SearchOutcome:
    """Independent ``N``-trajectory sampling with terminal verifier selection."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")
    limit = scenario.step_limit if max_steps is None else min(max_steps, scenario.step_limit)
    verifier = terminal_potential if terminal_potential is not None else TerminalVerifierPotential()

    prefill = 0
    generated = 0
    elapsed = 0.0
    v_calls = 0

    best_key: tuple[int, float, float, int] | None = None
    best_result: tuple[str, tuple[Action, ...], bool, float, str] | None = None

    for sample_idx in range(n):
        actions: list[Action] = []
        cum_logprob = 0.0
        for _ in range(limit):
            proposals = backend.propose_samples(scenario, actions, 1, rng)
            if not proposals:
                break
            step = proposals[0]
            actions.append(step.action)
            cum_logprob += step.logprob
            prefill += step.prefill_tokens
            generated += step.generated_tokens
            elapsed += step.elapsed_seconds
            if step.stop_after:
                break

        text, passed, v_score, reason, term_calls = _verify_candidate(scenario, actions, verifier)
        v_calls += term_calls
        rank_key = (1 if passed else 0, v_score, cum_logprob, -sample_idx)
        if best_key is None or rank_key > best_key:
            best_key = rank_key
            best_result = (text, tuple(actions), passed, v_score, reason)

    assert best_result is not None
    text, best_actions, passed, v_score, reason = best_result
    return SearchOutcome(
        method="best_of_n",
        particle_budget=n,
        privileged=False,
        prediction_text=text,
        actions=best_actions,
        passed=passed,
        verifier_score=v_score,
        reason_code=reason,
        prefill_tokens=prefill,
        generated_tokens=generated,
        accelerator_seconds=elapsed,
        verifier_calls=v_calls,
        active_particles_final=n,
    )


@dataclass
class _BeamState:
    actions: list[Action]
    world_state: WorldState
    cum_logprob: float
    finished: bool


def run_legality_pruned_beam(
    scenario: Scenario,
    backend: ActionProposalBackend,
    *,
    beam_width: int,
    max_steps: int | None = None,
    terminal_potential: TerminalVerifierPotential | None = None,
) -> SearchOutcome:
    """Step-synchronous beam search pruning illegal action prefixes."""
    if beam_width < 1:
        raise ValueError(f"beam_width must be >= 1, got {beam_width}.")
    limit = scenario.step_limit if max_steps is None else min(max_steps, scenario.step_limit)
    verifier = terminal_potential if terminal_potential is not None else TerminalVerifierPotential()
    legality = ActionLegalityPotential()
    engine = TransitionEngine(scenario.spec)

    beams: list[_BeamState] = [
        _BeamState(
            actions=[],
            world_state=scenario.initial_state,
            cum_logprob=0.0,
            finished=scenario.goal.satisfied(scenario.initial_state),
        )
    ]

    prefill = 0
    generated = 0
    elapsed = 0.0
    v_calls = 0

    for step_idx in range(limit):
        if all(beam.finished for beam in beams):
            break
        candidates: list[_BeamState] = []
        for beam in beams:
            if beam.finished:
                candidates.append(beam)
                continue
            proposals = backend.propose_topk(scenario, beam.actions, beam_width)
            if not proposals:
                beam.finished = True
                candidates.append(beam)
                continue
            for step in proposals:
                prefill += step.prefill_tokens
                generated += step.generated_tokens
                elapsed += step.elapsed_seconds
                pot, next_state = legality.score_next_action(
                    engine,
                    beam.world_state,
                    step.action,
                    step_index=step_idx,
                    step_limit=limit,
                    scenario=scenario,
                )
                v_calls += pot.verifier_calls
                if not pot.valid or next_state is None:
                    continue
                done = step.stop_after or bool(pot.metadata.get("goal_reached", False))
                candidates.append(
                    _BeamState(
                        actions=[*beam.actions, step.action],
                        world_state=next_state,
                        cum_logprob=beam.cum_logprob + step.logprob,
                        finished=done,
                    )
                )
        if not candidates:
            break
        candidates.sort(key=lambda b: b.cum_logprob, reverse=True)
        beams = candidates[:beam_width]

    best_key: tuple[int, float, float, int] | None = None
    best_result: tuple[str, tuple[Action, ...], bool, float, str] | None = None
    for idx, beam in enumerate(beams):
        text, passed, v_score, reason, term_calls = _verify_candidate(
            scenario, beam.actions, verifier
        )
        v_calls += term_calls
        rank_key = (1 if passed else 0, v_score, beam.cum_logprob, -idx)
        if best_key is None or rank_key > best_key:
            best_key = rank_key
            best_result = (text, tuple(beam.actions), passed, v_score, reason)

    assert best_result is not None
    text, best_actions, passed, v_score, reason = best_result
    return SearchOutcome(
        method="legality_pruned_beam",
        particle_budget=beam_width,
        privileged=False,
        prediction_text=text,
        actions=best_actions,
        passed=passed,
        verifier_score=v_score,
        reason_code=reason,
        prefill_tokens=prefill,
        generated_tokens=generated,
        accelerator_seconds=elapsed,
        verifier_calls=v_calls,
        active_particles_final=len(beams),
    )


@dataclass
class _Particle:
    actions: list[Action]
    world_state: WorldState
    log_weight: float
    cum_logprob: float
    finished: bool
    last_bfs_distance: int | None = None


def run_smc(
    scenario: Scenario,
    backend: ActionProposalBackend,
    *,
    num_particles: int,
    rng: random.Random,
    ess_threshold: float = 0.5,
    max_steps: int | None = None,
    use_privileged_bfs: bool = False,
    bfs_beta: float = 0.5,
    terminal_potential: TerminalVerifierPotential | None = None,
) -> SearchOutcome:
    """Step-synchronous Sequential Monte Carlo over partial PlayWorld plans.

    When ``use_privileged_bfs`` is ``False`` (the default non-privileged method),
    incremental potentials use strictly the prompt-supplied transition legality
    engine. Setting ``use_privileged_bfs=True`` activates the labelled privileged
    BFS distance upper reference and sets ``outcome.privileged = True``.
    """
    if num_particles < 1:
        raise ValueError(f"num_particles must be >= 1, got {num_particles}.")
    if not 0.0 < ess_threshold <= 1.0:
        raise ValueError(f"ess_threshold must be in (0, 1], got {ess_threshold}.")

    limit = scenario.step_limit if max_steps is None else min(max_steps, scenario.step_limit)
    verifier = terminal_potential if terminal_potential is not None else TerminalVerifierPotential()
    legality = ActionLegalityPotential()
    engine = TransitionEngine(scenario.spec)
    bfs_potential = PrivilegedBfsDistancePotential(beta=bfs_beta) if use_privileged_bfs else None

    initial_dist: int | None = None
    v_calls = 0
    if bfs_potential is not None:
        initial_dist, _ = bfs_potential.remaining_distance(scenario, scenario.initial_state, 0)
        v_calls += 1

    particles: list[_Particle] = [
        _Particle(
            actions=[],
            world_state=scenario.initial_state,
            log_weight=0.0,
            cum_logprob=0.0,
            finished=scenario.goal.satisfied(scenario.initial_state),
            last_bfs_distance=initial_dist,
        )
        for _ in range(num_particles)
    ]

    prefill = 0
    generated = 0
    elapsed = 0.0
    ess_trace: list[float] = []
    resample_steps: list[int] = []
    method_name = "smc_privileged_bfs" if use_privileged_bfs else "smc"

    for step_idx in range(limit):
        if all(p.finished or not math.isfinite(p.log_weight) for p in particles):
            break

        for particle in particles:
            if particle.finished or not math.isfinite(particle.log_weight):
                continue
            proposals = backend.propose_samples(scenario, particle.actions, 1, rng)
            if not proposals:
                particle.finished = True
                continue
            step = proposals[0]
            prefill += step.prefill_tokens
            generated += step.generated_tokens
            elapsed += step.elapsed_seconds

            pot, next_state = legality.score_next_action(
                engine,
                particle.world_state,
                step.action,
                step_index=step_idx,
                step_limit=limit,
                scenario=scenario,
            )
            v_calls += pot.verifier_calls
            if not pot.valid or next_state is None:
                particle.log_weight = -math.inf
                particle.finished = True
                continue

            particle.actions.append(step.action)
            particle.world_state = next_state
            particle.cum_logprob += step.logprob
            particle.log_weight += pot.log_weight

            if bfs_potential is not None:
                bfs_score = bfs_potential.score_state(
                    scenario,
                    next_state,
                    len(particle.actions),
                    previous_distance=particle.last_bfs_distance,
                )
                v_calls += bfs_score.verifier_calls
                particle.log_weight += bfs_score.log_weight
                particle.last_bfs_distance = bfs_score.metadata.get("remaining_bfs_distance")
                if not bfs_score.valid:
                    particle.finished = True
                    continue

            if step.stop_after or bool(pot.metadata.get("goal_reached", False)):
                particle.finished = True

        weights = normalize_log_weights([p.log_weight for p in particles])
        ess = effective_sample_size(weights)
        ess_trace.append(ess)

        if ess <= 0.0:
            break

        has_unfinished = any(not p.finished and math.isfinite(p.log_weight) for p in particles)
        if has_unfinished and ess < ess_threshold * num_particles:
            resampled_indices = systematic_resample(weights, rng)
            resample_steps.append(step_idx)
            particles = [
                _Particle(
                    actions=list(particles[idx].actions),
                    world_state=particles[idx].world_state,
                    log_weight=0.0,
                    cum_logprob=particles[idx].cum_logprob,
                    finished=particles[idx].finished,
                    last_bfs_distance=particles[idx].last_bfs_distance,
                )
                for idx in resampled_indices
            ]

    surviving = [p for p in particles if math.isfinite(p.log_weight)]
    if not surviving:
        return SearchOutcome(
            method=method_name,
            particle_budget=num_particles,
            privileged=use_privileged_bfs,
            prediction_text=format_plan_json([]),
            actions=(),
            passed=False,
            verifier_score=0.0,
            reason_code="smc_all_particles_collapsed",
            prefill_tokens=prefill,
            generated_tokens=generated,
            accelerator_seconds=elapsed,
            verifier_calls=v_calls,
            ess_trace=tuple(ess_trace),
            resample_steps=tuple(resample_steps),
            active_particles_final=0,
        )

    best_key: tuple[int, float, float, float, int] | None = None
    best_result: tuple[str, tuple[Action, ...], bool, float, str] | None = None
    for idx, particle in enumerate(surviving):
        text, passed, v_score, reason, term_calls = _verify_candidate(
            scenario, particle.actions, verifier
        )
        v_calls += term_calls
        rank_key = (
            1 if passed else 0,
            v_score,
            particle.log_weight,
            particle.cum_logprob,
            -idx,
        )
        if best_key is None or rank_key > best_key:
            best_key = rank_key
            best_result = (text, tuple(particle.actions), passed, v_score, reason)

    assert best_result is not None
    text, best_actions, passed, v_score, reason = best_result
    return SearchOutcome(
        method=method_name,
        particle_budget=num_particles,
        privileged=use_privileged_bfs,
        prediction_text=text,
        actions=best_actions,
        passed=passed,
        verifier_score=v_score,
        reason_code=reason,
        prefill_tokens=prefill,
        generated_tokens=generated,
        accelerator_seconds=elapsed,
        verifier_calls=v_calls,
        ess_trace=tuple(ess_trace),
        resample_steps=tuple(resample_steps),
        active_particles_final=len(surviving),
    )


class MockActionProposalModel:
    """Deterministic synthetic proposal model for CPU tests and dry-run checks.

    This class is strictly a testing stub with synthetic token counts and
    latency; it is never used for experimental evaluation claims.
    """

    def __init__(
        self,
        *,
        illegal_prob: float = 0.25,
        optimal_prob: float = 0.5,
        prefill_tokens_per_step: int = 128,
        generated_tokens_per_step: int = 12,
        seconds_per_step: float = 0.005,
    ) -> None:
        self.illegal_prob = illegal_prob
        self.optimal_prob = optimal_prob
        self.prefill_tokens_per_step = prefill_tokens_per_step
        self.generated_tokens_per_step = generated_tokens_per_step
        self.seconds_per_step = seconds_per_step

    def _candidate_distribution(
        self,
        scenario: Scenario,
        prefix_actions: Sequence[Action],
        allowed_actions: Sequence[Action] | None = None,
    ) -> list[tuple[Action, float, bool]]:
        engine = TransitionEngine(scenario.spec)
        state = _replay_state(scenario, prefix_actions)
        if state is None:
            fallback = Action(type="WAIT")
            return [(fallback, 1.0, True)]

        if scenario.goal.satisfied(state):
            return []

        legal = list(allowed_actions) if allowed_actions is not None else engine.legal_actions(state)
        if not legal:
            return []

        remaining = max(1, scenario.step_limit - len(prefix_actions))
        sub = Scenario(
            scenario_id=f"{scenario.scenario_id}-mock",
            spec=scenario.spec,
            initial_state=state.model_copy(update={"turn": 0}),
            goal=scenario.goal,
            step_limit=remaining,
        )
        sol = solve(sub, max_states=10_000)
        optimal_action = sol.actions[0] if (sol.solvable and sol.actions) else None
        is_last_optimal = sol.solvable and len(sol.actions) == 1

        weighted: list[tuple[Action, float, bool]] = []
        legal_budget = 1.0 if allowed_actions is not None else max(0.05, 1.0 - self.illegal_prob)

        if optimal_action is not None and optimal_action in legal:
            opt_mass = legal_budget * self.optimal_prob
            weighted.append((optimal_action, opt_mass, is_last_optimal))
            others = [a for a in legal if a != optimal_action]
            rem_mass = legal_budget - opt_mass
            if others:
                per_other = rem_mass / len(others)
                for action in others:
                    weighted.append((action, per_other, False))
            else:
                weighted[0] = (optimal_action, legal_budget, is_last_optimal)
        else:
            per_legal = legal_budget / len(legal)
            for action in legal:
                weighted.append((action, per_legal, False))

        if allowed_actions is None and self.illegal_prob > 0.0:
            illegal_action = Action(type="MOVE", target="loc_unreachable")
            weighted.append((illegal_action, self.illegal_prob, False))

        total_mass = sum(prob for _, prob, _ in weighted)
        return [(a, prob / total_mass, stop) for a, prob, stop in weighted]

    def _to_step(self, action: Action, prob: float, stop_after: bool) -> ProposalStep:
        return ProposalStep(
            action=action,
            logprob=math.log(max(prob, 1e-12)),
            prefill_tokens=self.prefill_tokens_per_step,
            generated_tokens=self.generated_tokens_per_step,
            stop_after=stop_after,
            elapsed_seconds=self.seconds_per_step,
        )

    def propose_greedy(
        self,
        scenario: Scenario,
        prefix_actions: Sequence[Action],
        *,
        allowed_actions: Sequence[Action] | None = None,
    ) -> ProposalStep | None:
        dist = self._candidate_distribution(scenario, prefix_actions, allowed_actions)
        if not dist:
            return None
        action, prob, stop = max(dist, key=lambda item: item[1])
        return self._to_step(action, prob, stop)

    def propose_samples(
        self,
        scenario: Scenario,
        prefix_actions: Sequence[Action],
        count: int,
        rng: random.Random,
        *,
        allowed_actions: Sequence[Action] | None = None,
    ) -> list[ProposalStep]:
        dist = self._candidate_distribution(scenario, prefix_actions, allowed_actions)
        if not dist:
            return []
        probs = [item[1] for item in dist]
        results: list[ProposalStep] = []
        for _ in range(count):
            chosen = rng.choices(dist, weights=probs, k=1)[0]
            results.append(self._to_step(chosen[0], chosen[1], chosen[2]))
        return results

    def propose_topk(
        self,
        scenario: Scenario,
        prefix_actions: Sequence[Action],
        k: int,
        *,
        allowed_actions: Sequence[Action] | None = None,
    ) -> list[ProposalStep]:
        dist = self._candidate_distribution(scenario, prefix_actions, allowed_actions)
        if not dist:
            return []
        ranked = sorted(dist, key=lambda item: item[1], reverse=True)[:k]
        return [self._to_step(a, prob, stop) for a, prob, stop in ranked]
