"""Four isolated, deterministically verifiable transition-mechanism families for §13.

Every family guarantees exact observational equivalence on the initial passive
observation prefix ``D_0`` across all four nominal mechanisms in ``H_F`` AND
across the out-of-family shifted mechanism used in ``diag_mechanism_shift``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from dataclasses import asdict, dataclass
from typing import Any

FAMILY_NAMES: tuple[str, ...] = (
    "threshold_vs_linear_gate",
    "causal_switch_circuit",
    "conservation_vs_decay_flow",
    "order_sensitive_automaton",
)


@dataclass(frozen=True)
class InterventionSpec:
    """Single candidate intervention with explicit positive experiment cost."""

    intervention_id: str
    args: dict[str, Any]
    cost: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "intervention_id": self.intervention_id,
            "args": dict(self.args),
            "cost": int(self.cost),
        }


@dataclass(frozen=True)
class Observation:
    """Authoritative simulator outcome for one intervention."""

    intervention_id: str
    args: dict[str, Any]
    output: int
    cost: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "intervention_id": self.intervention_id,
            "args": dict(self.args),
            "output": int(self.output),
            "cost": int(self.cost),
        }


@dataclass(frozen=True)
class MechanismFamily:
    """Declared finite hypothesis family with interface spec (no hidden secrets)."""

    family_id: str
    interface_description: str
    nominal_mechanism_ids: tuple[str, ...]
    shifted_mechanism_id: str
    fixed_sequence_order: tuple[str, ...]


@dataclass(frozen=True)
class ActorObservationView:
    """Strict zero-leakage view passed to non-privileged actors."""

    actor_episode_token: str
    family_id: str
    interface_description: str
    public_state: dict[str, Any]
    candidate_interventions: tuple[InterventionSpec, ...]
    observed_history: tuple[Observation, ...]
    remaining_steps: int
    held_out_interventions: tuple[InterventionSpec, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "actor_episode_token": self.actor_episode_token,
            "family_id": self.family_id,
            "interface_description": self.interface_description,
            "public_state": dict(self.public_state),
            "candidate_interventions": [c.to_dict() for c in self.candidate_interventions],
            "observed_history": [o.to_dict() for o in self.observed_history],
            "remaining_steps": int(self.remaining_steps),
            "held_out_interventions": [h.to_dict() for h in self.held_out_interventions],
        }


@dataclass(frozen=True)
class DiagnosticEpisode:
    """Full evaluator-side frozen episode including hidden ground-truth mechanism."""

    episode_id: str
    suite: str
    family_id: str
    public_state: dict[str, Any]
    hidden_params: dict[str, Any]
    true_mechanism_id: str
    is_mechanism_shift: bool
    passive_observations: tuple[Observation, ...]
    candidate_interventions: tuple[InterventionSpec, ...]
    held_out_interventions: tuple[InterventionSpec, ...]
    held_out_ground_truth: dict[str, int]
    experiment_budget: int = 3

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "suite": self.suite,
            "family_id": self.family_id,
            "public_state": dict(self.public_state),
            "hidden_params": dict(self.hidden_params),
            "true_mechanism_id": self.true_mechanism_id,
            "is_mechanism_shift": bool(self.is_mechanism_shift),
            "passive_observations": [o.to_dict() for o in self.passive_observations],
            "candidate_interventions": [c.to_dict() for c in self.candidate_interventions],
            "held_out_interventions": [h.to_dict() for h in self.held_out_interventions],
            "held_out_ground_truth": {
                str(k): int(v) for k, v in self.held_out_ground_truth.items()
            },
            "experiment_budget": int(self.experiment_budget),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DiagnosticEpisode:
        return cls(
            episode_id=str(data["episode_id"]),
            suite=str(data["suite"]),
            family_id=str(data["family_id"]),
            public_state=dict(data["public_state"]),
            hidden_params=dict(data["hidden_params"]),
            true_mechanism_id=str(data["true_mechanism_id"]),
            is_mechanism_shift=bool(data["is_mechanism_shift"]),
            passive_observations=tuple(
                Observation(
                    intervention_id=str(o["intervention_id"]),
                    args=dict(o["args"]),
                    output=int(o["output"]),
                    cost=int(o.get("cost", 0)),
                )
                for o in data["passive_observations"]
            ),
            candidate_interventions=tuple(
                InterventionSpec(
                    intervention_id=str(c["intervention_id"]),
                    args=dict(c["args"]),
                    cost=int(c["cost"]),
                )
                for c in data["candidate_interventions"]
            ),
            held_out_interventions=tuple(
                InterventionSpec(
                    intervention_id=str(h["intervention_id"]),
                    args=dict(h["args"]),
                    cost=int(h.get("cost", 0)),
                )
                for h in data["held_out_interventions"]
            ),
            held_out_ground_truth={
                str(k): int(v) for k, v in data["held_out_ground_truth"].items()
            },
            experiment_budget=int(data.get("experiment_budget", 3)),
        )


_FAMILIES: dict[str, MechanismFamily] = {
    "threshold_vs_linear_gate": MechanismFamily(
        family_id="threshold_vs_linear_gate",
        interface_description=(
            "Deterministic integer stimulus-response system: transition(state, intervention) -> int. "
            "state has keys {'a', 'b', 'c0'} (base linear weights observable from low-stimulus region u<=2, v<=2). "
            "intervention has integer keys {'u', 'v'} in {0..5}. "
            "Above u>2 or v>2, the hidden response law may stay linear, saturate at the (2,2) ceiling, "
            "add quadratic excess, add asymmetric u/v excess, or follow an out-of-family rule."
        ),
        nominal_mechanism_ids=(
            "linear_sum",
            "capped_threshold",
            "quadratic_surge",
            "asymmetric_u_boost",
        ),
        shifted_mechanism_id="shifted_wrap_drop",
        fixed_sequence_order=("u3_v0", "u3_v2", "u4_v3", "u2_v4", "u4_v2", "u5_v5"),
    ),
    "causal_switch_circuit": MechanismFamily(
        family_id="causal_switch_circuit",
        interface_description=(
            "Deterministic 4-switch binary circuit: transition(state, intervention) -> int in {0, 1}. "
            "state has keys {'invert_out', 'wire_order'} where invert_out in {0, 1} sets output polarity and "
            "wire_order is a 3-element permutation [p_idx, q_idx, r_idx] indexing active switches among x0, x1, x2 "
            "(x3 is an auxiliary switch). intervention sets {'x0', 'x1', 'x2', 'x3'} each in {0, 1}. "
            "Passive observations show only confounded all-off (0,0,0,0) and all-on (1,1,1,1) states; "
            "candidate wiring laws include single-switch drivers on p or q, conjunction (p and q), "
            "majority gate over (p, q, r), or an out-of-family parity gate."
        ),
        nominal_mechanism_ids=(
            "wire_p",
            "wire_q",
            "and_pq",
            "majority_pqr",
        ),
        shifted_mechanism_id="shifted_xor_parity",
        fixed_sequence_order=("s1000", "s0100", "s1010", "s0110", "s1100", "s0010"),
    ),
    "conservation_vs_decay_flow": MechanismFamily(
        family_id="conservation_vs_decay_flow",
        interface_description=(
            "Deterministic stateful buffer dynamics: transition(state, intervention) -> int >= 0. "
            "state has keys {'s0', 'cap_offset', 'leak_rate'} (initial level s0, nominal capacity offset, and wait leak scale). "
            "intervention has integer keys {'inject', 'wait'} with inject in {0,1,2,4,5,6} and wait in {0,1,2}. "
            "Passive observations use wait=0 and inject<=2; candidate dynamics include exact conservation, "
            "capacity capping at s0+cap_offset, linear wait-time decay, combined cap+decay, or an out-of-family rule."
        ),
        nominal_mechanism_ids=(
            "exact_conservation",
            "capacity_cap",
            "wait_decay_leak",
            "wait_and_cap",
        ),
        shifted_mechanism_id="shifted_catalytic_growth",
        fixed_sequence_order=("inj4_w0", "inj2_w1", "inj4_w1", "inj6_w1", "inj0_w2", "inj6_w2"),
    ),
    "order_sensitive_automaton": MechanismFamily(
        family_id="order_sensitive_automaton",
        interface_description=(
            "Deterministic two-step discrete automaton: transition(state, intervention) -> int. "
            "state has keys {'s0', 'delta'} (initial integer and base step size). "
            "intervention has keys {'op1', 'op2', 'k'} where op1, op2 in {'INC', 'DBL', 'SUB'} and integer scale k>=1 "
            "(INC adds delta*k, SUB subtracts delta*k, DBL multiplies by 2). "
            "Passive observations contain only symmetric same-op pairs with k=1; candidate rules include standard sequential order, "
            "reversed order, commutative max-of-orders, commutative min-of-orders, or an out-of-family rule."
        ),
        nominal_mechanism_ids=(
            "standard_sequential",
            "reversed_order",
            "max_order",
            "min_order",
        ),
        shifted_mechanism_id="shifted_cancel_mixed",
        fixed_sequence_order=("INC_DBL", "DBL_INC", "SUB_DBL", "DBL_SUB", "INC_SUB", "SUB_INC"),
    ),
}


def get_family(family_id: str) -> MechanismFamily:
    if family_id not in _FAMILIES:
        raise KeyError(f"Unknown v3 feasibility family: {family_id!r}")
    return _FAMILIES[family_id]


def _apply_op(val: int, op: str, delta: int) -> int:
    if op == "INC":
        return val + delta
    if op == "SUB":
        return val - delta
    if op == "DBL":
        return val * 2
    raise ValueError(f"Unknown automaton op: {op!r}")


def _eval_threshold_gate(
    mechanism_id: str, public_state: dict[str, Any], intervention_args: dict[str, Any]
) -> int:
    a = int(public_state["a"])
    b = int(public_state["b"])
    c0 = int(public_state["c0"])
    u = int(intervention_args["u"])
    v = int(intervention_args["v"])
    lin = a * u + b * v + c0
    ceil_val = a * 2 + b * 2 + c0
    du = max(0, u - 2)
    dv = max(0, v - 2)
    dispatch = {
        "linear_sum": lin,
        "capped_threshold": min(lin, ceil_val),
        "quadratic_surge": lin + du * du + dv * dv,
        "asymmetric_u_boost": lin + 3 * du - dv,
        "shifted_wrap_drop": lin if (u <= 2 and v <= 2) else max(0, ceil_val - du - dv),
    }
    if mechanism_id not in dispatch:
        raise KeyError(f"Unknown mechanism {mechanism_id!r} for threshold_vs_linear_gate")
    return int(dispatch[mechanism_id])


def _eval_switch_circuit(
    mechanism_id: str, public_state: dict[str, Any], intervention_args: dict[str, Any]
) -> int:
    inv = int(public_state["invert_out"])
    perm = public_state["wire_order"]
    xs = [int(intervention_args["x0"]), int(intervention_args["x1"]), int(intervention_args["x2"])]
    p, q, r = xs[int(perm[0])], xs[int(perm[1])], xs[int(perm[2])]
    dispatch = {
        "wire_p": p,
        "wire_q": q,
        "and_pq": 1 if (p == 1 and q == 1) else 0,
        "majority_pqr": 1 if (p + q + r >= 2) else 0,
        "shifted_xor_parity": p ^ q ^ r,
    }
    if mechanism_id not in dispatch:
        raise KeyError(f"Unknown mechanism {mechanism_id!r} for causal_switch_circuit")
    return int(dispatch[mechanism_id] ^ inv)


def _eval_conservation_flow(
    mechanism_id: str, public_state: dict[str, Any], intervention_args: dict[str, Any]
) -> int:
    s0 = int(public_state["s0"])
    cap = s0 + int(public_state["cap_offset"])
    leak_rate = int(public_state["leak_rate"])
    inj = int(intervention_args["inject"])
    wait = int(intervention_args["wait"])
    dispatch = {
        "exact_conservation": s0 + inj,
        "capacity_cap": min(s0 + inj, cap),
        "wait_decay_leak": max(0, s0 + inj - leak_rate * wait),
        "wait_and_cap": max(0, min(s0 + inj, cap) - leak_rate * wait),
        "shifted_catalytic_growth": (s0 + inj) if (wait == 0 and inj <= 2) else (s0 + 2 * inj + wait),
    }
    if mechanism_id not in dispatch:
        raise KeyError(f"Unknown mechanism {mechanism_id!r} for conservation_vs_decay_flow")
    return int(dispatch[mechanism_id])


def _eval_order_automaton(
    mechanism_id: str, public_state: dict[str, Any], intervention_args: dict[str, Any]
) -> int:
    s0 = int(public_state["s0"])
    step = int(public_state["delta"]) * int(intervention_args.get("k", 1))
    op1 = str(intervention_args["op1"])
    op2 = str(intervention_args["op2"])
    fwd = _apply_op(_apply_op(s0, op1, step), op2, step)
    rev = _apply_op(_apply_op(s0, op2, step), op1, step)
    dispatch = {
        "standard_sequential": fwd,
        "reversed_order": rev,
        "max_order": max(fwd, rev),
        "min_order": min(fwd, rev),
        "shifted_cancel_mixed": fwd if op1 == op2 else s0,
    }
    if mechanism_id not in dispatch:
        raise KeyError(f"Unknown mechanism {mechanism_id!r} for order_sensitive_automaton")
    return int(dispatch[mechanism_id])


def evaluate_mechanism(
    family_id: str,
    mechanism_id: str,
    public_state: dict[str, Any],
    hidden_params: dict[str, Any],
    intervention_args: dict[str, Any],
) -> int:
    """Authoritative deterministic transition evaluator for all 4 families."""
    del hidden_params
    evaluators = {
        "threshold_vs_linear_gate": _eval_threshold_gate,
        "causal_switch_circuit": _eval_switch_circuit,
        "conservation_vs_decay_flow": _eval_conservation_flow,
        "order_sensitive_automaton": _eval_order_automaton,
    }
    if family_id not in evaluators:
        raise KeyError(f"Unknown family: {family_id!r}")
    return evaluators[family_id](mechanism_id, public_state, intervention_args)


def _build_family_catalog(
    family_id: str,
    cost_asymmetric: bool,
) -> tuple[list[tuple[str, dict[str, Any]]], list[InterventionSpec], list[InterventionSpec]]:
    """Return (passive_specs, candidate_interventions, held_out_interventions)."""
    if family_id == "threshold_vs_linear_gate":
        passive = [
            ("p_00", {"u": 0, "v": 0}),
            ("p_10", {"u": 1, "v": 0}),
            ("p_01", {"u": 0, "v": 1}),
            ("p_22", {"u": 2, "v": 2}),
        ]
        cands_raw = [
            ("u3_v0", {"u": 3, "v": 0}, 1),
            ("u3_v2", {"u": 3, "v": 2}, 1),
            ("u2_v4", {"u": 2, "v": 4}, 2),
            ("u4_v2", {"u": 4, "v": 2}, 2),
            ("u4_v3", {"u": 4, "v": 3}, 2),
            ("u5_v5", {"u": 5, "v": 5}, 4),
            ("u1_v2", {"u": 1, "v": 2}, 1),  # uninformative control probe
        ]
        held_raw = [
            ("h_33", {"u": 3, "v": 3}),
            ("h_40", {"u": 4, "v": 0}),
            ("h_04", {"u": 0, "v": 4}),
            ("h_52", {"u": 5, "v": 2}),
            ("h_25", {"u": 2, "v": 5}),
            ("h_54", {"u": 5, "v": 4}),
        ]
    elif family_id == "causal_switch_circuit":
        passive = [
            ("p_0000", {"x0": 0, "x1": 0, "x2": 0, "x3": 0}),
            ("p_1111", {"x0": 1, "x1": 1, "x2": 1, "x3": 1}),
        ]
        cands_raw = [
            ("s1000", {"x0": 1, "x1": 0, "x2": 0, "x3": 0}, 1),
            ("s0100", {"x0": 0, "x1": 1, "x2": 0, "x3": 0}, 1),
            ("s0010", {"x0": 0, "x1": 0, "x2": 1, "x3": 0}, 1),
            ("s1100", {"x0": 1, "x1": 1, "x2": 0, "x3": 0}, 2),
            ("s1010", {"x0": 1, "x1": 0, "x2": 1, "x3": 0}, 2),
            ("s0110", {"x0": 0, "x1": 1, "x2": 1, "x3": 0}, 4),
        ]
        held_raw = [
            ("h_1001", {"x0": 1, "x1": 0, "x2": 0, "x3": 1}),
            ("h_0101", {"x0": 0, "x1": 1, "x2": 0, "x3": 1}),
            ("h_0011", {"x0": 0, "x1": 0, "x2": 1, "x3": 1}),
            ("h_1101", {"x0": 1, "x1": 1, "x2": 0, "x3": 1}),
            ("h_1011", {"x0": 1, "x1": 0, "x2": 1, "x3": 1}),
            ("h_0111", {"x0": 0, "x1": 1, "x2": 1, "x3": 1}),
        ]
    elif family_id == "conservation_vs_decay_flow":
        passive = [
            ("p_00", {"inject": 0, "wait": 0}),
            ("p_10", {"inject": 1, "wait": 0}),
            ("p_20", {"inject": 2, "wait": 0}),
        ]
        cands_raw = [
            ("inj4_w0", {"inject": 4, "wait": 0}, 1),
            ("inj2_w1", {"inject": 2, "wait": 1}, 1),
            ("inj0_w2", {"inject": 0, "wait": 2}, 2),
            ("inj4_w1", {"inject": 4, "wait": 1}, 2),
            ("inj6_w1", {"inject": 6, "wait": 1}, 4),
            ("inj6_w2", {"inject": 6, "wait": 2}, 4),
        ]
        held_raw = [
            ("h_50", {"inject": 5, "wait": 0}),
            ("h_11", {"inject": 1, "wait": 1}),
            ("h_51", {"inject": 5, "wait": 1}),
            ("h_32", {"inject": 3, "wait": 2}),
            ("h_60", {"inject": 6, "wait": 0}),
            ("h_42", {"inject": 4, "wait": 2}),
        ]
    elif family_id == "order_sensitive_automaton":
        passive = [
            ("p_II", {"op1": "INC", "op2": "INC", "k": 1}),
            ("p_DD", {"op1": "DBL", "op2": "DBL", "k": 1}),
            ("p_SS", {"op1": "SUB", "op2": "SUB", "k": 1}),
        ]
        cands_raw = [
            ("INC_DBL", {"op1": "INC", "op2": "DBL", "k": 1}, 1),
            ("DBL_INC", {"op1": "DBL", "op2": "INC", "k": 1}, 1),
            ("SUB_DBL", {"op1": "SUB", "op2": "DBL", "k": 1}, 2),
            ("DBL_SUB", {"op1": "DBL", "op2": "SUB", "k": 1}, 2),
            ("INC_SUB", {"op1": "INC", "op2": "SUB", "k": 1}, 1),
            ("SUB_INC", {"op1": "SUB", "op2": "INC", "k": 1}, 4),
        ]
        held_raw = [
            ("h_ID2", {"op1": "INC", "op2": "DBL", "k": 2}),
            ("h_DI2", {"op1": "DBL", "op2": "INC", "k": 2}),
            ("h_SD2", {"op1": "SUB", "op2": "DBL", "k": 2}),
            ("h_DS2", {"op1": "DBL", "op2": "SUB", "k": 2}),
            ("h_ID3", {"op1": "INC", "op2": "DBL", "k": 3}),
            ("h_DS3", {"op1": "DBL", "op2": "SUB", "k": 3}),
        ]
    else:
        raise KeyError(f"Unknown family: {family_id!r}")

    candidates = [
        InterventionSpec(cid, args, cost if cost_asymmetric else 1)
        for cid, args, cost in cands_raw
    ]
    held_out = [InterventionSpec(hid, args, 0) for hid, args in held_raw]
    return passive, candidates, held_out


def _sample_episode_params(family_id: str, rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample (public_state, hidden_params) deterministically."""
    if family_id == "threshold_vs_linear_gate":
        pub = {
            "a": rng.choice([1, 2, 3]),
            "b": rng.choice([1, 2]),
            "c0": rng.choice([0, 1, 2, 3]),
        }
        return pub, {}
    if family_id == "causal_switch_circuit":
        perms = list(itertools.permutations([0, 1, 2]))
        pub = {
            "invert_out": rng.choice([0, 1]),
            "wire_order": list(rng.choice(perms)),
        }
        return pub, {}
    if family_id == "conservation_vs_decay_flow":
        pub = {
            "s0": rng.choice([1, 2, 3]),
            "cap_offset": rng.choice([2, 3]),
            "leak_rate": rng.choice([1, 2]),
        }
        return pub, {}
    if family_id == "order_sensitive_automaton":
        pub = {
            "s0": rng.choice([1, 2, 3, 4]),
            "delta": rng.choice([1, 2, 3]),
        }
        return pub, {}
    raise KeyError(f"Unknown family: {family_id!r}")


def _verify_episode_invariants(ep: DiagnosticEpisode) -> None:
    """Fail-closed verification of exact passive equivalence and held-out separation."""
    fam = get_family(ep.family_id)
    # 0. Strict zero-hidden-parameter contract (true_mechanism_id is the sole secret)
    if ep.hidden_params:
        raise RuntimeError(f"Non-empty hidden_params in {ep.episode_id}: {ep.hidden_params!r}")
    # 0b. Strict disjointness between held-out test probes and passive/candidate interventions
    cand_arg_keys = {json.dumps(c.args, sort_keys=True) for c in ep.candidate_interventions}
    passive_arg_keys = {json.dumps(p.args, sort_keys=True) for p in ep.passive_observations}
    for h_spec in ep.held_out_interventions:
        h_key = json.dumps(h_spec.args, sort_keys=True)
        if h_key in cand_arg_keys or h_key in passive_arg_keys:
            raise RuntimeError(
                f"Held-out intervention {h_spec.intervention_id} overlaps with passive/candidate args in {ep.episode_id}"
            )
    # 1. Every nominal hypothesis must match 100% of passive observations
    for mid in fam.nominal_mechanism_ids:
        for obs in ep.passive_observations:
            pred = evaluate_mechanism(ep.family_id, mid, ep.public_state, ep.hidden_params, obs.args)
            if pred != obs.output:
                raise RuntimeError(
                    f"Observational equivalence violated in {ep.episode_id}: "
                    f"nominal {mid} predicted {pred} != {obs.output} on {obs.intervention_id}"
                )
    # 2. Ground truth must also match 100% of passive observations
    for obs in ep.passive_observations:
        gt = evaluate_mechanism(
            ep.family_id, ep.true_mechanism_id, ep.public_state, ep.hidden_params, obs.args
        )
        if gt != obs.output:
            raise RuntimeError(f"Ground truth mismatch on passive obs in {ep.episode_id}")
    # 3. Held-out probes must have disagreement across nominal hypotheses
    disagreements = 0
    for h_spec in ep.held_out_interventions:
        outs = {
            evaluate_mechanism(ep.family_id, mid, ep.public_state, ep.hidden_params, h_spec.args)
            for mid in fam.nominal_mechanism_ids
        }
        if len(outs) >= 2:
            disagreements += 1
    if disagreements < 3:
        raise RuntimeError(
            f"Insufficient held-out separation in {ep.episode_id}: only {disagreements} probes separate H_F"
        )
    # 4. If mechanism shift, true shifted law must disagree with every nominal law on >=1 candidate
    if ep.is_mechanism_shift:
        for mid in fam.nominal_mechanism_ids:
            differs = any(
                evaluate_mechanism(ep.family_id, ep.true_mechanism_id, ep.public_state, ep.hidden_params, c.args)
                != evaluate_mechanism(ep.family_id, mid, ep.public_state, ep.hidden_params, c.args)
                for c in ep.candidate_interventions
            )
            if not differs:
                raise RuntimeError(
                    f"Shifted mechanism {ep.true_mechanism_id} failed to separate from nominal {mid} in {ep.episode_id}"
                )


def build_suite_episodes(
    suite_name: str,
    per_family_count: int,
    seed: int,
    *,
    cost_asymmetric: bool = False,
    mechanism_shift: bool = False,
    experiment_budget: int = 3,
) -> list[DiagnosticEpisode]:
    """Deterministically build and fail-closed verify one frozen diagnostic suite."""
    rng = random.Random(seed)
    episodes: list[DiagnosticEpisode] = []
    for fam_id in FAMILY_NAMES:
        fam = get_family(fam_id)
        passive_raw, candidates, held_out = _build_family_catalog(
            fam_id, cost_asymmetric=cost_asymmetric
        )
        for idx in range(per_family_count):
            pub_state, hid_params = _sample_episode_params(fam_id, rng)
            if mechanism_shift:
                true_mid = fam.shifted_mechanism_id
            else:
                true_mid = fam.nominal_mechanism_ids[idx % len(fam.nominal_mechanism_ids)]

            passive_obs = tuple(
                Observation(
                    intervention_id=pid,
                    args=dict(pargs),
                    output=evaluate_mechanism(fam_id, true_mid, pub_state, hid_params, pargs),
                    cost=0,
                )
                for pid, pargs in passive_raw
            )
            held_gt = {
                h.intervention_id: evaluate_mechanism(fam_id, true_mid, pub_state, hid_params, h.args)
                for h in held_out
            }
            ep = DiagnosticEpisode(
                episode_id=f"{suite_name}__{fam_id}__{idx:03d}",
                suite=suite_name,
                family_id=fam_id,
                public_state=pub_state,
                hidden_params=hid_params,
                true_mechanism_id=true_mid,
                is_mechanism_shift=mechanism_shift,
                passive_observations=passive_obs,
                candidate_interventions=tuple(candidates),
                held_out_interventions=tuple(held_out),
                held_out_ground_truth=held_gt,
                experiment_budget=experiment_budget,
            )
            _verify_episode_invariants(ep)
            episodes.append(ep)
    return episodes


def build_diagnostic_suites(
    builder_seed: int = 20261231,
    dev_sanity_seed: int = 20261230,
    in_family_per_family: int = 30,
    cost_asym_per_family: int = 15,
    shift_per_family: int = 15,
    dev_per_family: int = 5,
    experiment_budget: int = 3,
) -> dict[str, list[DiagnosticEpisode]]:
    """Build all three frozen diagnostic suites plus the disjoint dev sanity slice."""
    return {
        "diag_in_family": build_suite_episodes(
            "diag_in_family",
            in_family_per_family,
            builder_seed + 11,
            cost_asymmetric=False,
            mechanism_shift=False,
            experiment_budget=experiment_budget,
        ),
        "diag_cost_asymmetric": build_suite_episodes(
            "diag_cost_asymmetric",
            cost_asym_per_family,
            builder_seed + 23,
            cost_asymmetric=True,
            mechanism_shift=False,
            experiment_budget=experiment_budget,
        ),
        "diag_mechanism_shift": build_suite_episodes(
            "diag_mechanism_shift",
            shift_per_family,
            builder_seed + 37,
            cost_asymmetric=False,
            mechanism_shift=True,
            experiment_budget=experiment_budget,
        ),
        "diag_dev_sanity": build_suite_episodes(
            "diag_dev_sanity",
            dev_per_family,
            dev_sanity_seed,
            cost_asymmetric=True,
            mechanism_shift=False,
            experiment_budget=experiment_budget,
        ),
    }


def fingerprint_episodes(episodes: list[DiagnosticEpisode]) -> str:
    """Canonical SHA-256 fingerprint over serialized episodes."""
    payload = "\n".join(
        json.dumps(ep.to_dict(), sort_keys=True, separators=(",", ":")) for ep in episodes
    )
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = [
    "ActorObservationView",
    "DiagnosticEpisode",
    "FAMILY_NAMES",
    "InterventionSpec",
    "MechanismFamily",
    "Observation",
    "asdict",
    "build_diagnostic_suites",
    "build_suite_episodes",
    "evaluate_mechanism",
    "fingerprint_episodes",
    "get_family",
]
