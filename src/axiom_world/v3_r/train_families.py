"""Six training-only discrete transition families (H_train) strictly disjoint from H_unseen.

Implements Protocol V3-R Unit 1 (``docs/protocols/v3/v3_r_unit1_design_note.md``).
None of the four frozen ``v3-feasibility-unit1`` families
(``threshold_vs_linear_gate``, ``causal_switch_circuit``,
``conservation_vs_decay_flow``, ``order_sensitive_automaton``) or their
mechanism IDs ever appear here.
"""

from __future__ import annotations

import itertools
import json
import random
from typing import Any

from axiom_world.v3_feasibility.bayesian_eig import StepRegretRecord, shannon_entropy_bits
from axiom_world.v3_feasibility.mechanisms import (
    FAMILY_NAMES as UNSEEN_FAMILY_NAMES,
)
from axiom_world.v3_feasibility.mechanisms import (
    DiagnosticEpisode,
    InterventionSpec,
    MechanismFamily,
    Observation,
)
from axiom_world.v3_feasibility.mechanisms import (
    evaluate_mechanism as evaluate_unseen_mechanism,
)
from axiom_world.v3_feasibility.mechanisms import (
    get_family as get_unseen_family,
)

TRAIN_FAMILY_NAMES: tuple[str, ...] = (
    "modular_clock_router",
    "piecewise_tax_bracket",
    "signed_signal_mixer",
    "windowed_hysteresis_counter",
    "weighted_vote_committee",
    "ratio_integer_allocator",
)

_TRAIN_FAMILIES: dict[str, MechanismFamily] = {
    "modular_clock_router": MechanismFamily(
        family_id="modular_clock_router",
        interface_description=(
            "Deterministic integer clock/wrap router: transition(state, intervention) -> int >= 0. "
            "state has keys {'base', 'modulus', 'offset'} with base in {1..3}, modulus in {6..11}, offset in {0..3}. "
            "intervention has integer keys {'step', 'shift'} >= 0. Let raw = base + step + shift. "
            "Passive observations satisfy raw < modulus (where output equals raw + offset). "
            "For raw >= modulus, candidate laws include unbounded linear growth, cyclic modulo wrap, "
            "boundary reflection at modulus-1, double overflow penalty, or an out-of-family rule."
        ),
        nominal_mechanism_ids=(
            "unbounded_linear",
            "cyclic_modulo",
            "boundary_reflect",
            "overflow_penalty",
        ),
        shifted_mechanism_id="shifted_wrap_double",
        fixed_sequence_order=("st4_sh2", "st5_sh3", "st6_sh2", "st3_sh4", "st7_sh4", "st8_sh5"),
    ),
    "piecewise_tax_bracket": MechanismFamily(
        family_id="piecewise_tax_bracket",
        interface_description=(
            "Deterministic piecewise bracket calculator: transition(state, intervention) -> int >= 0. "
            "state has keys {'rate1', 'cutoff', 'flat'} with rate1 in {1..4}, cutoff in {3..5}, flat in {0..5}. "
            "intervention has integer keys {'income', 'deduct'} >= 0; define net = max(0, income - deduct). "
            "Passive observations satisfy net <= cutoff (output equals rate1 * net + flat). "
            "Above cutoff, candidate laws include flat marginal rate, progressive surtax (+2*(net-cutoff)), "
            "cliff surcharge (+cutoff), capped deduction relief, or an out-of-family rule."
        ),
        nominal_mechanism_ids=(
            "flat_marginal",
            "progressive_surtax",
            "cliff_surcharge",
            "capped_deduction_relief",
        ),
        shifted_mechanism_id="shifted_bracket_invert",
        fixed_sequence_order=("inc7_d0", "inc8_d1", "inc9_d2", "inc10_d0", "inc6_d0", "inc11_d2"),
    ),
    "signed_signal_mixer": MechanismFamily(
        family_id="signed_signal_mixer",
        interface_description=(
            "Deterministic two-channel signed integer mixer: transition(state, intervention) -> int. "
            "state has keys {'gain', 'bias'} with gain in {1..6}, bias in {0..11}. "
            "intervention has signed integer keys {'p', 'q'} in {-4..5}. "
            "Passive observations have p == q >= 0 (output equals gain * (p + q) + bias). "
            "On mixed or negative channels, candidate laws include signed sum, sum of absolute magnitudes, "
            "positive rectification (max(0,p)+max(0,q)), dominant channel (2*max(p,q)), or an out-of-family rule."
        ),
        nominal_mechanism_ids=(
            "signed_sum",
            "abs_magnitude",
            "rectified_pos",
            "dominant_channel",
        ),
        shifted_mechanism_id="shifted_diff_square",
        fixed_sequence_order=("p3_qm1", "pm2_q2", "p3_q0", "pm3_qm1", "p4_qm2", "pm4_q1"),
    ),
    "windowed_hysteresis_counter": MechanismFamily(
        family_id="windowed_hysteresis_counter",
        interface_description=(
            "Deterministic 3-step stateful accumulator: transition(state, intervention) -> int >= 0. "
            "state has keys {'init', 'hi', 'bonus'} with init in {1..3}, hi in {5..8}, bonus in {0..5}. "
            "intervention has integer impulse keys {'s1', 's2', 's3'} >= 0 applied sequentially from v = init, "
            "returning v + bonus. Passive observations never exceed hi. When v + s exceeds hi at a step, "
            "candidate laws include pure accumulation, sticky ceiling clamp at hi, trip-reset to 0, "
            "halving backoff ((v+s)//2), or an out-of-family rule."
        ),
        nominal_mechanism_ids=(
            "pure_accumulator",
            "sticky_ceiling",
            "trip_reset_zero",
            "halving_backoff",
        ),
        shifted_mechanism_id="shifted_peak_drop",
        fixed_sequence_order=("s331", "s420", "s242", "s513", "s343", "s622"),
    ),
    "weighted_vote_committee": MechanismFamily(
        family_id="weighted_vote_committee",
        interface_description=(
            "Deterministic 4-voter binary committee: transition(state, intervention) -> int in {0, 1}. "
            "state has keys {'flip', 'seat_order'} where flip in {0, 1} sets output polarity and "
            "seat_order is a 4-element permutation [a_idx, b_idx, c_idx, d_idx] ordering voters v0..v3. "
            "intervention sets binary votes {'v0', 'v1', 'v2', 'v3', 'aux'} in {0, 1} (aux is an auxiliary flag). "
            "Passive observations show unanimous all-0 and all-1 votes; candidate rules include 3-of-4 supermajority, "
            "chair-weighted tiebreak (2*a+b+c+d>=3), a&b veto with quorum (a==1 and b==1 and c+d>=1), "
            "2-of-4 quorum, or an out-of-family rule."
        ),
        nominal_mechanism_ids=(
            "supermajority_3of4",
            "chair_tiebreak",
            "veto_pair_ab",
            "any_quorum_2of4",
        ),
        shifted_mechanism_id="shifted_even_quorum",
        fixed_sequence_order=("v1010", "v0110", "v1100", "v1001", "v0111", "v1110"),
    ),
    "ratio_integer_allocator": MechanismFamily(
        family_id="ratio_integer_allocator",
        interface_description=(
            "Deterministic integer division allocator: transition(state, intervention) -> int >= 0. "
            "state has keys {'bonus', 'unit'} with bonus in {0..11}, unit in {2..7}. "
            "intervention has positive integer keys {'total', 'shares'}. "
            "Passive observations satisfy total % shares == 0 (output equals unit * (total // shares) + bonus). "
            "When total is not divisible by shares, candidate laws include floor quota, ceiling quota, "
            "floor quota plus remainder, nearest-integer rounded quota, or an out-of-family rule."
        ),
        nominal_mechanism_ids=(
            "floor_quota",
            "ceil_quota",
            "floor_plus_rem",
            "rounded_nearest",
        ),
        shifted_mechanism_id="shifted_mod_scale",
        fixed_sequence_order=("t7_s3", "t8_s3", "t7_s2", "t10_s3", "t11_s4", "t13_s4"),
    ),
}

# Verified AST-safe Python reference implementations for H_train SFT trace construction ONLY.
# Every template uses strictly bracket indexing and allowed sandbox built-ins.
_TRAIN_REFERENCE_CODE: dict[str, dict[str, str]] = {
    "modular_clock_router": {
        "unbounded_linear": (
            "def transition(state, intervention):\n"
            "    raw = state['base'] + intervention['step'] + intervention['shift']\n"
            "    return raw + state['offset']"
        ),
        "cyclic_modulo": (
            "def transition(state, intervention):\n"
            "    raw = state['base'] + intervention['step'] + intervention['shift']\n"
            "    return (raw % state['modulus']) + state['offset']"
        ),
        "boundary_reflect": (
            "def transition(state, intervention):\n"
            "    raw = state['base'] + intervention['step'] + intervention['shift']\n"
            "    m = state['modulus']\n"
            "    val = raw if raw < m else max(0, 2 * (m - 1) - raw)\n"
            "    return val + state['offset']"
        ),
        "overflow_penalty": (
            "def transition(state, intervention):\n"
            "    raw = state['base'] + intervention['step'] + intervention['shift']\n"
            "    m = state['modulus']\n"
            "    val = raw if raw < m else max(0, m - 1 - 2 * (raw - m + 1))\n"
            "    return val + state['offset']"
        ),
        "shifted_wrap_double": (
            "def transition(state, intervention):\n"
            "    raw = state['base'] + intervention['step'] + intervention['shift']\n"
            "    m = state['modulus']\n"
            "    if raw < m:\n"
            "        return raw + state['offset']\n"
            "    return 2 * (raw % m) + state['offset']"
        ),
    },
    "piecewise_tax_bracket": {
        "flat_marginal": (
            "def transition(state, intervention):\n"
            "    net = max(0, intervention['income'] - intervention['deduct'])\n"
            "    return state['rate1'] * net + state['flat']"
        ),
        "progressive_surtax": (
            "def transition(state, intervention):\n"
            "    net = max(0, intervention['income'] - intervention['deduct'])\n"
            "    base = state['rate1'] * net + state['flat']\n"
            "    return base + 2 * max(0, net - state['cutoff'])"
        ),
        "cliff_surcharge": (
            "def transition(state, intervention):\n"
            "    net = max(0, intervention['income'] - intervention['deduct'])\n"
            "    base = state['rate1'] * net + state['flat']\n"
            "    return base if net <= state['cutoff'] else base + state['cutoff']"
        ),
        "capped_deduction_relief": (
            "def transition(state, intervention):\n"
            "    net = max(0, intervention['income'] - intervention['deduct'])\n"
            "    c = state['cutoff']\n"
            "    if net <= c:\n"
            "        return state['rate1'] * net + state['flat']\n"
            "    return max(0, state['rate1'] * c + state['flat'] + (net - c) - intervention['deduct'])"
        ),
        "shifted_bracket_invert": (
            "def transition(state, intervention):\n"
            "    net = max(0, intervention['income'] - intervention['deduct'])\n"
            "    c = state['cutoff']\n"
            "    if net <= c:\n"
            "        return state['rate1'] * net + state['flat']\n"
            "    return max(0, state['rate1'] * c + state['flat'] - (net - c))"
        ),
    },
    "signed_signal_mixer": {
        "signed_sum": (
            "def transition(state, intervention):\n"
            "    return state['gain'] * (intervention['p'] + intervention['q']) + state['bias']"
        ),
        "abs_magnitude": (
            "def transition(state, intervention):\n"
            "    return state['gain'] * (abs(intervention['p']) + abs(intervention['q'])) + state['bias']"
        ),
        "rectified_pos": (
            "def transition(state, intervention):\n"
            "    return state['gain'] * (max(0, intervention['p']) + max(0, intervention['q'])) + state['bias']"
        ),
        "dominant_channel": (
            "def transition(state, intervention):\n"
            "    return state['gain'] * (2 * max(intervention['p'], intervention['q'])) + state['bias']"
        ),
        "shifted_diff_square": (
            "def transition(state, intervention):\n"
            "    p = intervention['p']\n"
            "    q = intervention['q']\n"
            "    if p == q and p >= 0:\n"
            "        return state['gain'] * (p + q) + state['bias']\n"
            "    d = p - q\n"
            "    return state['gain'] * (d * d) + state['bias']"
        ),
    },
    "windowed_hysteresis_counter": {
        "pure_accumulator": (
            "def transition(state, intervention):\n"
            "    v = state['init'] + intervention['s1'] + intervention['s2'] + intervention['s3']\n"
            "    return v + state['bonus']"
        ),
        "sticky_ceiling": (
            "def transition(state, intervention):\n"
            "    v = state['init']\n"
            "    hi = state['hi']\n"
            "    for s in [intervention['s1'], intervention['s2'], intervention['s3']]:\n"
            "        v = min(hi, v + s)\n"
            "    return v + state['bonus']"
        ),
        "trip_reset_zero": (
            "def transition(state, intervention):\n"
            "    v = state['init']\n"
            "    hi = state['hi']\n"
            "    for s in [intervention['s1'], intervention['s2'], intervention['s3']]:\n"
            "        v = 0 if (v + s > hi) else (v + s)\n"
            "    return v + state['bonus']"
        ),
        "halving_backoff": (
            "def transition(state, intervention):\n"
            "    v = state['init']\n"
            "    hi = state['hi']\n"
            "    for s in [intervention['s1'], intervention['s2'], intervention['s3']]:\n"
            "        v = ((v + s) // 2) if (v + s > hi) else (v + s)\n"
            "    return v + state['bonus']"
        ),
        "shifted_peak_drop": (
            "def transition(state, intervention):\n"
            "    tot = state['init'] + intervention['s1'] + intervention['s2'] + intervention['s3']\n"
            "    hi = state['hi']\n"
            "    if tot <= hi:\n"
            "        return tot + state['bonus']\n"
            "    return max(0, hi - (tot - hi)) + state['bonus']"
        ),
    },
    "weighted_vote_committee": {
        "supermajority_3of4": (
            "def transition(state, intervention):\n"
            "    vs = [intervention['v0'], intervention['v1'], intervention['v2'], intervention['v3']]\n"
            "    o = state['seat_order']\n"
            "    raw = 1 if (vs[o[0]] + vs[o[1]] + vs[o[2]] + vs[o[3]] >= 3) else 0\n"
            "    return raw ^ state['flip']"
        ),
        "chair_tiebreak": (
            "def transition(state, intervention):\n"
            "    vs = [intervention['v0'], intervention['v1'], intervention['v2'], intervention['v3']]\n"
            "    o = state['seat_order']\n"
            "    raw = 1 if (2 * vs[o[0]] + vs[o[1]] + vs[o[2]] + vs[o[3]] >= 3) else 0\n"
            "    return raw ^ state['flip']"
        ),
        "veto_pair_ab": (
            "def transition(state, intervention):\n"
            "    vs = [intervention['v0'], intervention['v1'], intervention['v2'], intervention['v3']]\n"
            "    o = state['seat_order']\n"
            "    a = vs[o[0]]\n"
            "    b = vs[o[1]]\n"
            "    raw = 1 if (a == 1 and b == 1 and (vs[o[2]] + vs[o[3]] >= 1)) else 0\n"
            "    return raw ^ state['flip']"
        ),
        "any_quorum_2of4": (
            "def transition(state, intervention):\n"
            "    vs = [intervention['v0'], intervention['v1'], intervention['v2'], intervention['v3']]\n"
            "    o = state['seat_order']\n"
            "    raw = 1 if (vs[o[0]] + vs[o[1]] + vs[o[2]] + vs[o[3]] >= 2) else 0\n"
            "    return raw ^ state['flip']"
        ),
        "shifted_even_quorum": (
            "def transition(state, intervention):\n"
            "    vs = [intervention['v0'], intervention['v1'], intervention['v2'], intervention['v3']]\n"
            "    o = state['seat_order']\n"
            "    s = vs[o[0]] + vs[o[1]] + vs[o[2]] + vs[o[3]]\n"
            "    if s == 0:\n"
            "        raw = 0\n"
            "    elif s == 4:\n"
            "        raw = 1\n"
            "    else:\n"
            "        raw = 1 if (s == 2) else 0\n"
            "    return raw ^ state['flip']"
        ),
    },
    "ratio_integer_allocator": {
        "floor_quota": (
            "def transition(state, intervention):\n"
            "    return state['unit'] * (intervention['total'] // intervention['shares']) + state['bonus']"
        ),
        "ceil_quota": (
            "def transition(state, intervention):\n"
            "    t = intervention['total']\n"
            "    s = intervention['shares']\n"
            "    return state['unit'] * ((t + s - 1) // s) + state['bonus']"
        ),
        "floor_plus_rem": (
            "def transition(state, intervention):\n"
            "    t = intervention['total']\n"
            "    s = intervention['shares']\n"
            "    return state['unit'] * (t // s) + (t % s) + state['bonus']"
        ),
        "rounded_nearest": (
            "def transition(state, intervention):\n"
            "    t = intervention['total']\n"
            "    s = intervention['shares']\n"
            "    return state['unit'] * ((2 * t + s) // (2 * s)) + state['bonus']"
        ),
        "shifted_mod_scale": (
            "def transition(state, intervention):\n"
            "    t = intervention['total']\n"
            "    s = intervention['shares']\n"
            "    if t % s == 0:\n"
            "        return state['unit'] * (t // s) + state['bonus']\n"
            "    return state['unit'] * (t % s) + state['bonus']"
        ),
    },
}


def get_train_family(family_id: str) -> MechanismFamily:
    if family_id not in _TRAIN_FAMILIES:
        raise KeyError(f"Unknown V3-R H_train family: {family_id!r}")
    return _TRAIN_FAMILIES[family_id]


def get_any_v3_family(family_id: str) -> MechanismFamily:
    if family_id in _TRAIN_FAMILIES:
        return _TRAIN_FAMILIES[family_id]
    return get_unseen_family(family_id)


def get_train_reference_code(family_id: str, mechanism_id: str) -> str:
    return _TRAIN_REFERENCE_CODE[family_id][mechanism_id]


def _eval_modular_clock(mid: str, st: dict[str, Any], args: dict[str, Any]) -> int:
    raw = int(st["base"]) + int(args["step"]) + int(args["shift"])
    m = int(st["modulus"])
    off = int(st["offset"])
    dispatch = {
        "unbounded_linear": raw + off,
        "cyclic_modulo": (raw % m) + off,
        "boundary_reflect": (raw if raw < m else max(0, 2 * (m - 1) - raw)) + off,
        "overflow_penalty": (raw if raw < m else max(0, m - 1 - 2 * (raw - m + 1))) + off,
        "shifted_wrap_double": (raw + off) if raw < m else (2 * (raw % m) + off),
    }
    if mid not in dispatch:
        raise KeyError(f"Unknown mechanism {mid!r} for modular_clock_router")
    return int(dispatch[mid])


def _eval_piecewise_tax(mid: str, st: dict[str, Any], args: dict[str, Any]) -> int:
    net = max(0, int(args["income"]) - int(args["deduct"]))
    r1 = int(st["rate1"])
    c = int(st["cutoff"])
    fl = int(st["flat"])
    base = r1 * net + fl
    dispatch = {
        "flat_marginal": base,
        "progressive_surtax": base + 2 * max(0, net - c),
        "cliff_surcharge": base if net <= c else base + c,
        "capped_deduction_relief": (
            base if net <= c else max(0, r1 * c + fl + (net - c) - int(args["deduct"]))
        ),
        "shifted_bracket_invert": base if net <= c else max(0, r1 * c + fl - (net - c)),
    }
    if mid not in dispatch:
        raise KeyError(f"Unknown mechanism {mid!r} for piecewise_tax_bracket")
    return int(dispatch[mid])


def _eval_signed_mixer(mid: str, st: dict[str, Any], args: dict[str, Any]) -> int:
    g = int(st["gain"])
    b = int(st["bias"])
    p = int(args["p"])
    q = int(args["q"])
    dispatch = {
        "signed_sum": g * (p + q) + b,
        "abs_magnitude": g * (abs(p) + abs(q)) + b,
        "rectified_pos": g * (max(0, p) + max(0, q)) + b,
        "dominant_channel": g * (2 * max(p, q)) + b,
        "shifted_diff_square": (g * (p + q) + b) if (p == q and p >= 0) else (g * (p - q) ** 2 + b),
    }
    if mid not in dispatch:
        raise KeyError(f"Unknown mechanism {mid!r} for signed_signal_mixer")
    return int(dispatch[mid])


def _eval_hysteresis(mid: str, st: dict[str, Any], args: dict[str, Any]) -> int:
    init = int(st["init"])
    hi = int(st["hi"])
    bonus = int(st["bonus"])
    steps = [int(args["s1"]), int(args["s2"]), int(args["s3"])]
    tot = init + sum(steps)
    if mid == "pure_accumulator":
        return tot + bonus
    if mid == "sticky_ceiling":
        v = init
        for s in steps:
            v = min(hi, v + s)
        return v + bonus
    if mid == "trip_reset_zero":
        v = init
        for s in steps:
            v = 0 if (v + s > hi) else (v + s)
        return v + bonus
    if mid == "halving_backoff":
        v = init
        for s in steps:
            v = ((v + s) // 2) if (v + s > hi) else (v + s)
        return v + bonus
    if mid == "shifted_peak_drop":
        return (tot + bonus) if tot <= hi else (max(0, hi - (tot - hi)) + bonus)
    raise KeyError(f"Unknown mechanism {mid!r} for windowed_hysteresis_counter")


def _eval_weighted_vote(mid: str, st: dict[str, Any], args: dict[str, Any]) -> int:
    vs = [int(args["v0"]), int(args["v1"]), int(args["v2"]), int(args["v3"])]
    o = st["seat_order"]
    a, b, c, d = vs[int(o[0])], vs[int(o[1])], vs[int(o[2])], vs[int(o[3])]
    s = a + b + c + d
    flip = int(st["flip"])
    dispatch = {
        "supermajority_3of4": 1 if s >= 3 else 0,
        "chair_tiebreak": 1 if (2 * a + b + c + d >= 3) else 0,
        "veto_pair_ab": 1 if (a == 1 and b == 1 and (c + d >= 1)) else 0,
        "any_quorum_2of4": 1 if s >= 2 else 0,
        "shifted_even_quorum": 0 if s == 0 else (1 if s == 4 else (1 if s == 2 else 0)),
    }
    if mid not in dispatch:
        raise KeyError(f"Unknown mechanism {mid!r} for weighted_vote_committee")
    return int(dispatch[mid] ^ flip)


def _eval_ratio_allocator(mid: str, st: dict[str, Any], args: dict[str, Any]) -> int:
    unit = int(st["unit"])
    bonus = int(st["bonus"])
    t = int(args["total"])
    s = int(args["shares"])
    dispatch = {
        "floor_quota": unit * (t // s) + bonus,
        "ceil_quota": unit * ((t + s - 1) // s) + bonus,
        "floor_plus_rem": unit * (t // s) + (t % s) + bonus,
        "rounded_nearest": unit * ((2 * t + s) // (2 * s)) + bonus,
        "shifted_mod_scale": (unit * (t // s) + bonus) if (t % s == 0) else (unit * (t % s) + bonus),
    }
    if mid not in dispatch:
        raise KeyError(f"Unknown mechanism {mid!r} for ratio_integer_allocator")
    return int(dispatch[mid])


def evaluate_train_mechanism(
    family_id: str,
    mechanism_id: str,
    public_state: dict[str, Any],
    hidden_params: dict[str, Any],
    intervention_args: dict[str, Any],
) -> int:
    """Authoritative deterministic transition evaluator for all 6 H_train families."""
    del hidden_params
    dispatch = {
        "modular_clock_router": _eval_modular_clock,
        "piecewise_tax_bracket": _eval_piecewise_tax,
        "signed_signal_mixer": _eval_signed_mixer,
        "windowed_hysteresis_counter": _eval_hysteresis,
        "weighted_vote_committee": _eval_weighted_vote,
        "ratio_integer_allocator": _eval_ratio_allocator,
    }
    if family_id not in dispatch:
        raise KeyError(f"Unknown V3-R H_train family: {family_id!r}")
    return dispatch[family_id](mechanism_id, public_state, intervention_args)


def evaluate_any_v3_mechanism(
    family_id: str,
    mechanism_id: str,
    public_state: dict[str, Any],
    hidden_params: dict[str, Any],
    intervention_args: dict[str, Any],
) -> int:
    """Unified evaluator dispatching cleanly between H_train and frozen H_unseen."""
    if family_id in _TRAIN_FAMILIES:
        return evaluate_train_mechanism(
            family_id, mechanism_id, public_state, hidden_params, intervention_args
        )
    return evaluate_unseen_mechanism(
        family_id, mechanism_id, public_state, hidden_params, intervention_args
    )


def _train_family_catalog(
    family_id: str, cost_asymmetric: bool
) -> tuple[list[tuple[str, dict[str, Any]]], list[InterventionSpec], list[InterventionSpec]]:
    if family_id == "modular_clock_router":
        passive = [
            ("p_00", {"step": 0, "shift": 0}),
            ("p_10", {"step": 1, "shift": 0}),
            ("p_01", {"step": 0, "shift": 1}),
            ("p_11", {"step": 1, "shift": 1}),
        ]
        cands_raw = [
            ("st4_sh2", {"step": 4, "shift": 2}, 1),
            ("st5_sh3", {"step": 5, "shift": 3}, 1),
            ("st6_sh2", {"step": 6, "shift": 2}, 2),
            ("st3_sh4", {"step": 3, "shift": 4}, 2),
            ("st7_sh4", {"step": 7, "shift": 4}, 4),
            ("st8_sh5", {"step": 8, "shift": 5}, 4),
        ]
        held_raw = [
            ("h_54", {"step": 5, "shift": 4}),
            ("h_63", {"step": 6, "shift": 3}),
            ("h_72", {"step": 7, "shift": 2}),
            ("h_83", {"step": 8, "shift": 3}),
            ("h_92", {"step": 9, "shift": 2}),
            ("h_94", {"step": 9, "shift": 4}),
        ]
    elif family_id == "piecewise_tax_bracket":
        passive = [
            ("p_10", {"income": 1, "deduct": 0}),
            ("p_20", {"income": 2, "deduct": 0}),
            ("p_31", {"income": 3, "deduct": 1}),
            ("p_30", {"income": 3, "deduct": 0}),
        ]
        cands_raw = [
            ("inc6_d0", {"income": 6, "deduct": 0}, 1),
            ("inc7_d0", {"income": 7, "deduct": 0}, 1),
            ("inc8_d1", {"income": 8, "deduct": 1}, 2),
            ("inc9_d2", {"income": 9, "deduct": 2}, 2),
            ("inc10_d0", {"income": 10, "deduct": 0}, 4),
            ("inc11_d2", {"income": 11, "deduct": 2}, 4),
        ]
        held_raw = [
            ("h_61", {"income": 6, "deduct": 1}),
            ("h_72", {"income": 7, "deduct": 2}),
            ("h_80", {"income": 8, "deduct": 0}),
            ("h_90", {"income": 9, "deduct": 0}),
            ("h_101", {"income": 10, "deduct": 1}),
            ("h_121", {"income": 12, "deduct": 1}),
        ]
    elif family_id == "signed_signal_mixer":
        passive = [
            ("p_00", {"p": 0, "q": 0}),
            ("p_11", {"p": 1, "q": 1}),
            ("p_22", {"p": 2, "q": 2}),
        ]
        cands_raw = [
            ("p3_qm1", {"p": 3, "q": -1}, 1),
            ("pm2_q2", {"p": -2, "q": 2}, 1),
            ("p3_q0", {"p": 3, "q": 0}, 1),
            ("pm3_qm1", {"p": -3, "q": -1}, 2),
            ("p4_qm2", {"p": 4, "q": -2}, 2),
            ("pm4_q1", {"p": -4, "q": 1}, 4),
        ]
        held_raw = [
            ("h_4m1", {"p": 4, "q": -1}),
            ("h_m33", {"p": -3, "q": 3}),
            ("h_5m2", {"p": 5, "q": -2}),
            ("h_m2m2", {"p": -2, "q": -2}),
            ("h_2m4", {"p": 2, "q": -4}),
            ("h_m14", {"p": -1, "q": 4}),
        ]
    elif family_id == "windowed_hysteresis_counter":
        passive = [
            ("p_000", {"s1": 0, "s2": 0, "s3": 0}),
            ("p_100", {"s1": 1, "s2": 0, "s3": 0}),
            ("p_011", {"s1": 0, "s2": 1, "s3": 1}),
        ]
        cands_raw = [
            ("s331", {"s1": 3, "s2": 3, "s3": 1}, 1),
            ("s420", {"s1": 4, "s2": 2, "s3": 0}, 1),
            ("s242", {"s1": 2, "s2": 4, "s3": 2}, 2),
            ("s513", {"s1": 5, "s2": 1, "s3": 3}, 2),
            ("s343", {"s1": 3, "s2": 4, "s3": 3}, 4),
            ("s622", {"s1": 6, "s2": 2, "s3": 2}, 4),
        ]
        held_raw = [
            ("h_431", {"s1": 4, "s2": 3, "s3": 1}),
            ("h_340", {"s1": 3, "s2": 4, "s3": 0}),
            ("h_522", {"s1": 5, "s2": 2, "s3": 2}),
            ("h_253", {"s1": 2, "s2": 5, "s3": 3}),
            ("h_612", {"s1": 6, "s2": 1, "s3": 2}),
            ("h_442", {"s1": 4, "s2": 4, "s3": 2}),
        ]
    elif family_id == "weighted_vote_committee":
        passive = [
            ("p_0000", {"v0": 0, "v1": 0, "v2": 0, "v3": 0, "aux": 0}),
            ("p_1111", {"v0": 1, "v1": 1, "v2": 1, "v3": 1, "aux": 0}),
        ]
        cands_raw = [
            ("v1010", {"v0": 1, "v1": 0, "v2": 1, "v3": 0, "aux": 0}, 1),
            ("v0110", {"v0": 0, "v1": 1, "v2": 1, "v3": 0, "aux": 0}, 1),
            ("v1100", {"v0": 1, "v1": 1, "v2": 0, "v3": 0, "aux": 0}, 1),
            ("v1001", {"v0": 1, "v1": 0, "v2": 0, "v3": 1, "aux": 0}, 2),
            ("v0111", {"v0": 0, "v1": 1, "v2": 1, "v3": 1, "aux": 0}, 2),
            ("v1110", {"v0": 1, "v1": 1, "v2": 1, "v3": 0, "aux": 0}, 4),
            ("v1101", {"v0": 1, "v1": 1, "v2": 0, "v3": 1, "aux": 0}, 2),
            ("v1011", {"v0": 1, "v1": 0, "v2": 1, "v3": 1, "aux": 0}, 2),
        ]
        held_raw = [
            ("h_1010", {"v0": 1, "v1": 0, "v2": 1, "v3": 0, "aux": 1}),
            ("h_0110", {"v0": 0, "v1": 1, "v2": 1, "v3": 0, "aux": 1}),
            ("h_1100", {"v0": 1, "v1": 1, "v2": 0, "v3": 0, "aux": 1}),
            ("h_0111", {"v0": 0, "v1": 1, "v2": 1, "v3": 1, "aux": 1}),
            ("h_1110", {"v0": 1, "v1": 1, "v2": 1, "v3": 0, "aux": 1}),
            ("h_1011", {"v0": 1, "v1": 0, "v2": 1, "v3": 1, "aux": 1}),
        ]
    elif family_id == "ratio_integer_allocator":
        passive = [
            ("p_6_2", {"total": 6, "shares": 2}),
            ("p_6_3", {"total": 6, "shares": 3}),
            ("p_12_3", {"total": 12, "shares": 3}),
            ("p_12_4", {"total": 12, "shares": 4}),
        ]
        cands_raw = [
            ("t7_s3", {"total": 7, "shares": 3}, 1),
            ("t8_s3", {"total": 8, "shares": 3}, 1),
            ("t7_s2", {"total": 7, "shares": 2}, 1),
            ("t10_s3", {"total": 10, "shares": 3}, 2),
            ("t11_s4", {"total": 11, "shares": 4}, 2),
            ("t13_s4", {"total": 13, "shares": 4}, 4),
        ]
        held_raw = [
            ("h_9_2", {"total": 9, "shares": 2}),
            ("h_11_3", {"total": 11, "shares": 3}),
            ("h_13_3", {"total": 13, "shares": 3}),
            ("h_14_3", {"total": 14, "shares": 3}),
            ("h_15_4", {"total": 15, "shares": 4}),
            ("h_17_4", {"total": 17, "shares": 4}),
        ]
    else:
        raise KeyError(f"Unknown H_train family: {family_id!r}")

    cands = [InterventionSpec(cid, args, cost if cost_asymmetric else 1) for cid, args, cost in cands_raw]
    held = [InterventionSpec(hid, args, 0) for hid, args in held_raw]
    return passive, cands, held


def enumerate_disjoint_state_pools(family_id: str, seed: int = 20270101) -> dict[str, list[dict[str, Any]]]:
    """Partition each H_train family's public_state space strictly disjointly across train/val/eval_id."""
    if family_id == "modular_clock_router":
        all_states = [
            {"base": b, "modulus": m, "offset": off}
            for b in (1, 2, 3)
            for m in (6, 7, 8, 9, 10, 11)
            for off in (0, 1, 2, 3)
        ]
    elif family_id == "piecewise_tax_bracket":
        all_states = [
            {"rate1": r, "cutoff": c, "flat": fl}
            for r in (1, 2, 3, 4)
            for c in (3, 4, 5)
            for fl in (0, 1, 2, 3, 4, 5)
        ]
    elif family_id == "signed_signal_mixer":
        all_states = [
            {"gain": g, "bias": b}
            for g in (1, 2, 3, 4, 5, 6)
            for b in range(12)
        ]
    elif family_id == "windowed_hysteresis_counter":
        all_states = [
            {"init": i, "hi": h, "bonus": b}
            for i in (1, 2, 3)
            for h in (5, 6, 7, 8)
            for b in range(6)
        ]
    elif family_id == "weighted_vote_committee":
        perms = [list(p) for p in itertools.permutations([0, 1, 2, 3])]
        rng = random.Random(seed + 101)
        rng.shuffle(perms)
        # Strictly partition permutations themselves so no seat ordering overlaps across splits
        train_p, val_p, eval_p = perms[:14], perms[14:18], perms[18:]
        return {
            "train": [{"flip": fl, "seat_order": p} for p in train_p for fl in (0, 1)],
            "val": [{"flip": fl, "seat_order": p} for p in val_p for fl in (0, 1)],
            "eval_id": [{"flip": fl, "seat_order": p} for p in eval_p for fl in (0, 1)],
        }
    elif family_id == "ratio_integer_allocator":
        all_states = [
            {"unit": u, "bonus": b}
            for u in (2, 3, 4, 5, 6, 7)
            for b in range(12)
        ]
    else:
        raise KeyError(f"Unknown H_train family: {family_id!r}")

    rng = random.Random(seed + TRAIN_FAMILY_NAMES.index(family_id) * 17)
    rng.shuffle(all_states)
    # 72 states -> 46 train, 10 val, 16 eval_id (100% disjoint public states!)
    return {
        "train": all_states[:46],
        "val": all_states[46:56],
        "eval_id": all_states[56:],
    }


def compute_any_exact_posterior(
    family_id: str,
    public_state: dict[str, Any],
    observations: tuple[Observation, ...] | list[Observation],
) -> tuple[dict[str, float], bool]:
    """Exact Bayesian posterior over nominal H_F for either H_train or H_unseen."""
    fam = get_any_v3_family(family_id)
    consistent: list[str] = []
    for mid in fam.nominal_mechanism_ids:
        if all(
            evaluate_any_v3_mechanism(family_id, mid, public_state, {}, obs.args) == obs.output
            for obs in observations
        ):
            consistent.append(mid)
    if not consistent:
        return dict.fromkeys(fam.nominal_mechanism_ids, 0.0), True
    w = 1.0 / len(consistent)
    return {mid: (w if mid in consistent else 0.0) for mid in fam.nominal_mechanism_ids}, False


def compute_any_posterior_predictive(
    posterior: dict[str, float],
    family_id: str,
    public_state: dict[str, Any],
    intervention_args: dict[str, Any],
) -> dict[int, float]:
    dist: dict[int, float] = {}
    for mid, prob in posterior.items():
        if prob <= 0.0:
            continue
        out = evaluate_any_v3_mechanism(family_id, mid, public_state, {}, intervention_args)
        dist[out] = dist.get(out, 0.0) + prob
    return dist


def compute_any_cost_normalized_eig(
    posterior: dict[str, float],
    family_id: str,
    public_state: dict[str, Any],
    intervention: InterventionSpec,
) -> float:
    if sum(posterior.values()) <= 0.0:
        return 0.0
    pred = compute_any_posterior_predictive(posterior, family_id, public_state, intervention.args)
    return shannon_entropy_bits(pred) / float(max(1, int(intervention.cost)))


def compute_any_step_regret(
    episode: DiagnosticEpisode,
    observations_before_step: tuple[Observation, ...] | list[Observation],
    chosen: InterventionSpec,
) -> StepRegretRecord:
    """Exact step EIG/cost regret for both H_train and H_unseen episodes."""
    post, empty = compute_any_exact_posterior(
        episode.family_id, episode.public_state, observations_before_step
    )
    if empty:
        return StepRegretRecord(
            chosen_id=chosen.intervention_id,
            chosen_cost=int(chosen.cost),
            chosen_eig_bits=0.0,
            chosen_eig_per_cost=0.0,
            optimal_eig_bits=0.0,
            optimal_eig_per_cost=0.0,
            optimal_id=chosen.intervention_id,
            eig_regret_bits=0.0,
            eig_cost_regret=0.0,
            version_space_empty=True,
        )
    best_eig = -1.0
    best_ec = -1.0
    best_id = episode.candidate_interventions[0].intervention_id
    for cand in episode.candidate_interventions:
        pred = compute_any_posterior_predictive(post, episode.family_id, episode.public_state, cand.args)
        e = shannon_entropy_bits(pred)
        ec = e / float(max(1, int(cand.cost)))
        best_eig = max(best_eig, e)
        if ec > best_ec + 1e-12:
            best_ec = ec
            best_id = cand.intervention_id
    chosen_pred = compute_any_posterior_predictive(post, episode.family_id, episode.public_state, chosen.args)
    chosen_eig = shannon_entropy_bits(chosen_pred)
    chosen_ec = chosen_eig / float(max(1, int(chosen.cost)))
    return StepRegretRecord(
        chosen_id=chosen.intervention_id,
        chosen_cost=int(chosen.cost),
        chosen_eig_bits=round(chosen_eig, 6),
        chosen_eig_per_cost=round(chosen_ec, 6),
        optimal_eig_bits=round(best_eig, 6),
        optimal_eig_per_cost=round(best_ec, 6),
        optimal_id=best_id,
        eig_regret_bits=round(max(0.0, best_eig - chosen_eig), 6),
        eig_cost_regret=round(max(0.0, best_ec - chosen_ec), 6),
        version_space_empty=False,
    )


def verify_train_episode_invariants(ep: DiagnosticEpisode) -> None:
    """Fail-closed invariant check for every H_train episode."""
    if ep.family_id in UNSEEN_FAMILY_NAMES:
        raise RuntimeError(f"LEAKAGE VIOLATION: unseen family {ep.family_id!r} in H_train!")
    if ep.hidden_params:
        raise RuntimeError(f"Non-empty hidden_params in {ep.episode_id}")
    fam = get_train_family(ep.family_id)
    cand_keys = {json.dumps(c.args, sort_keys=True) for c in ep.candidate_interventions}
    pass_keys = {json.dumps(p.args, sort_keys=True) for p in ep.passive_observations}
    for h_spec in ep.held_out_interventions:
        hk = json.dumps(h_spec.args, sort_keys=True)
        if hk in cand_keys or hk in pass_keys:
            raise RuntimeError(f"Held-out overlap in {ep.episode_id}: {h_spec.intervention_id}")
    for mid in (*fam.nominal_mechanism_ids, ep.true_mechanism_id):
        for obs in ep.passive_observations:
            if evaluate_train_mechanism(ep.family_id, mid, ep.public_state, {}, obs.args) != obs.output:
                raise RuntimeError(
                    f"Passive equivalence violated for {mid} on {ep.episode_id}/{obs.intervention_id}"
                )
    disagreements = sum(
        1
        for h_spec in ep.held_out_interventions
        if len(
            {
                evaluate_train_mechanism(ep.family_id, mid, ep.public_state, {}, h_spec.args)
                for mid in fam.nominal_mechanism_ids
            }
        )
        >= 2
    )
    if disagreements < 3:
        raise RuntimeError(f"Insufficient held-out separation ({disagreements}) in {ep.episode_id}")
    if ep.is_mechanism_shift:
        for mid in fam.nominal_mechanism_ids:
            if not any(
                evaluate_train_mechanism(ep.family_id, ep.true_mechanism_id, ep.public_state, {}, c.args)
                != evaluate_train_mechanism(ep.family_id, mid, ep.public_state, {}, c.args)
                for c in ep.candidate_interventions
            ):
                raise RuntimeError(f"Shifted rule fails to separate from {mid} in {ep.episode_id}")


def build_h_train_episodes(
    suite_name: str,
    split_key: str,
    per_family_count: int,
    seed: int,
    *,
    cost_asymmetric_fraction: float = 0.40,
    mechanism_shift_fraction: float = 0.0,
    experiment_budget: int = 3,
) -> list[DiagnosticEpisode]:
    """Deterministically build H_train episodes strictly from the assigned disjoint state pool."""
    rng = random.Random(seed)
    episodes: list[DiagnosticEpisode] = []
    for fam_id in TRAIN_FAMILY_NAMES:
        fam = get_train_family(fam_id)
        state_pool = enumerate_disjoint_state_pools(fam_id)[split_key]
        n_cost_asym = int(round(per_family_count * cost_asymmetric_fraction))
        n_shift = int(round(per_family_count * mechanism_shift_fraction))

        for idx in range(per_family_count):
            is_asym = idx >= (per_family_count - n_cost_asym)
            is_shift = idx < n_shift
            passive_raw, cands, held = _train_family_catalog(fam_id, cost_asymmetric=is_asym)
            pub_state = dict(state_pool[idx % len(state_pool)])
            true_mid = (
                fam.shifted_mechanism_id
                if is_shift
                else fam.nominal_mechanism_ids[
                    (idx + idx // len(state_pool)) % len(fam.nominal_mechanism_ids)
                ]
            )
            passive_obs = tuple(
                Observation(
                    intervention_id=pid,
                    args=dict(pargs),
                    output=evaluate_train_mechanism(fam_id, true_mid, pub_state, {}, pargs),
                    cost=0,
                )
                for pid, pargs in passive_raw
            )
            held_gt = {
                h.intervention_id: evaluate_train_mechanism(fam_id, true_mid, pub_state, {}, h.args)
                for h in held
            }
            ep = DiagnosticEpisode(
                episode_id=f"{suite_name}__{fam_id}__{idx:03d}",
                suite=suite_name,
                family_id=fam_id,
                public_state=pub_state,
                hidden_params={},
                true_mechanism_id=true_mid,
                is_mechanism_shift=is_shift,
                passive_observations=passive_obs,
                candidate_interventions=tuple(cands),
                held_out_interventions=tuple(held),
                held_out_ground_truth=held_gt,
                experiment_budget=experiment_budget,
            )
            verify_train_episode_invariants(ep)
            episodes.append(ep)
        rng.random()  # keep deterministic stream progression
    return episodes


__all__ = [
    "TRAIN_FAMILY_NAMES",
    "UNSEEN_FAMILY_NAMES",
    "build_h_train_episodes",
    "compute_any_cost_normalized_eig",
    "compute_any_exact_posterior",
    "compute_any_posterior_predictive",
    "compute_any_step_regret",
    "enumerate_disjoint_state_pools",
    "evaluate_any_v3_mechanism",
    "evaluate_train_mechanism",
    "get_any_v3_family",
    "get_train_family",
    "get_train_reference_code",
    "verify_train_episode_invariants",
]
