"""Incremental JSON prefix parser for PlayWorld v1 action plans.

Validates both complete outputs and incomplete streaming prefixes against the
PlayWorld output schema:

    {"actions": [{"type": "MOVE|COLLECT|REST|DEPOSIT|WAIT", ...}],
     "final_state": {"location": "...", "energy": N}}

The parser is deterministic and strictly side-effect-free so that it can serve
as a syntactic prefix potential during step-synchronous search or SMC.
"""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from axiom_world.worlds.playworld.spec import ACTION_GRAMMAR, Action, WorldState

_ALLOWED_TOP_KEYS = frozenset({"actions", "final_state"})
_ALLOWED_ACTION_KEYS = frozenset({"type", "target", "resource"})
_ALLOWED_FINAL_STATE_KEYS = frozenset({"location", "energy"})
_HEADER_CANONICAL = '{"actions":['
_FINAL_STATE_PREFIX = ',"final_state":{'
_WHITESPACE_RE = re.compile(r"\s+")
_TYPE_VALUE_RE = re.compile(r'"type"\s*:\s*"([^"]*)"')
_KEY_RE = re.compile(r'"([A-Za-z0-9_]+)"\s*:')


@dataclass(frozen=True)
class PrefixParseResult:
    """Result of parsing a complete or partial PlayWorld JSON plan."""

    syntax_valid: bool
    is_complete: bool
    actions: tuple[Action, ...]
    reason_code: str


def validate_action_grammar(action: Action) -> tuple[bool, str]:
    """Check that an Action carries exactly the arguments required by ACTION_GRAMMAR."""
    expected_args = ACTION_GRAMMAR.get(action.type)
    if expected_args is None:
        return False, "unknown_action_type"

    required_keys = set(expected_args.keys())
    provided_keys: set[str] = set()
    if action.target is not None:
        provided_keys.add("target")
    if action.resource is not None:
        provided_keys.add("resource")

    if provided_keys != required_keys:
        return False, "action_arguments_mismatch"
    if "target" in required_keys and not action.target:
        return False, "empty_action_target"
    if "resource" in required_keys and not action.resource:
        return False, "empty_action_resource"
    return True, "ok"


def _validate_raw_action_object(item: Any) -> tuple[Action | None, str]:
    if not isinstance(item, dict):
        return None, "action_not_object"
    unknown_keys = set(item.keys()) - _ALLOWED_ACTION_KEYS
    if unknown_keys:
        return None, "action_unknown_key"
    action_type = item.get("type")
    if action_type not in ACTION_GRAMMAR:
        return None, "unknown_action_type"
    try:
        action = Action.model_validate(item)
    except ValidationError:
        return None, "action_schema_invalid"
    ok, reason = validate_action_grammar(action)
    if not ok:
        return None, reason
    return action, "ok"


def _validate_final_state(claimed: Any) -> tuple[bool, str]:
    if not isinstance(claimed, dict):
        return False, "final_state_not_object"
    if set(claimed.keys()) - _ALLOWED_FINAL_STATE_KEYS:
        return False, "final_state_unknown_key"
    if "location" in claimed and not isinstance(claimed["location"], str):
        return False, "final_state_invalid_location"
    if "energy" in claimed and (
        isinstance(claimed["energy"], bool) or not isinstance(claimed["energy"], int)
    ):
        return False, "final_state_invalid_energy"
    return True, "ok"


def _strip_unquoted_whitespace(text: str) -> str:
    """Remove whitespace outside JSON string literals."""
    out: list[str] = []
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
            out.append(ch)
        elif not ch.isspace():
            out.append(ch)
    return "".join(out)


def _has_valid_partial_braces(stripped: str) -> bool:
    in_string = False
    escaped = False
    depth = 0
    for ch in stripped:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
            if depth > 1:
                return False
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        elif ch in "[]":
            return False
    return True


def _is_plausible_partial_object(tail: str, allowed_keys: frozenset[str], check_type: bool) -> bool:
    """Validate whether an incomplete JSON object tail can extend to a valid object."""
    stripped = tail.lstrip()
    if not stripped:
        return True
    if not stripped.startswith("{"):
        return False

    keys_ok = all(m.group(1) in allowed_keys for m in _KEY_RE.finditer(stripped))
    types_ok = (
        not check_type
        or all(m.group(1) in ACTION_GRAMMAR for m in _TYPE_VALUE_RE.finditer(stripped))
    )
    return keys_ok and types_ok and _has_valid_partial_braces(stripped)


def _validate_complete_payload(payload: Any) -> PrefixParseResult:
    error_reason: str | None = None
    if not isinstance(payload, dict):
        error_reason = "root_not_object"
    elif set(payload.keys()) - _ALLOWED_TOP_KEYS:
        error_reason = "unexpected_top_level_key"
    elif "actions" not in payload or not isinstance(payload["actions"], list):
        error_reason = "missing_actions_field"
    elif not payload["actions"]:
        error_reason = "empty_actions"

    if error_reason is not None:
        return PrefixParseResult(False, False, (), error_reason)

    actions: list[Action] = []
    for item in payload["actions"]:
        action, reason = _validate_raw_action_object(item)
        if action is None:
            return PrefixParseResult(False, False, tuple(actions), reason)
        actions.append(action)

    if "final_state" in payload:
        fs_ok, fs_reason = _validate_final_state(payload["final_state"])
        if not fs_ok:
            return PrefixParseResult(False, False, tuple(actions), fs_reason)

    return PrefixParseResult(True, True, tuple(actions), "ok")


def _parse_post_actions(after_array: str, actions: tuple[Action, ...]) -> PrefixParseResult:
    if not after_array:
        return PrefixParseResult(True, False, actions, "valid_prefix")
    if after_array == "}":
        return PrefixParseResult(True, True, actions, "ok")
    if len(after_array) < len(_FINAL_STATE_PREFIX):
        valid = _FINAL_STATE_PREFIX.startswith(after_array)
        return PrefixParseResult(valid, False, actions, "valid_prefix" if valid else "malformed_post_actions")
    if not after_array.startswith(_FINAL_STATE_PREFIX):
        return PrefixParseResult(False, False, actions, "unexpected_top_level_key")

    fs_tail = "{" + after_array[len(_FINAL_STATE_PREFIX) :]
    valid_fs = _is_plausible_partial_object(fs_tail, _ALLOWED_FINAL_STATE_KEYS, check_type=False)
    return PrefixParseResult(
        valid_fs,
        False,
        actions,
        "valid_prefix" if valid_fs else "malformed_final_state_prefix",
    )


def _scan_actions_prefix(compact: str) -> PrefixParseResult:
    decoder = json.JSONDecoder()
    pos = len(_HEADER_CANONICAL)
    actions: list[Action] = []
    length = len(compact)
    result: PrefixParseResult | None = None

    while pos < length and result is None:
        if compact[pos] == "]":
            result = (
                _parse_post_actions(compact[pos + 1 :], tuple(actions))
                if actions
                else PrefixParseResult(False, False, (), "empty_actions")
            )
            continue

        if actions:
            if compact[pos] != ",":
                result = PrefixParseResult(False, False, tuple(actions), "expected_comma_or_bracket")
                continue
            pos += 1
            if pos >= length:
                result = PrefixParseResult(True, False, tuple(actions), "valid_prefix")
                continue

        try:
            raw_item, next_pos = decoder.raw_decode(compact, pos)
        except json.JSONDecodeError:
            tail = compact[pos:]
            valid_tail = _is_plausible_partial_object(tail, _ALLOWED_ACTION_KEYS, check_type=True)
            result = PrefixParseResult(
                valid_tail,
                False,
                tuple(actions),
                "valid_prefix" if valid_tail else "malformed_action_prefix",
            )
            continue

        action, reason = _validate_raw_action_object(raw_item)
        if action is None:
            result = PrefixParseResult(False, False, tuple(actions), reason)
            continue
        actions.append(action)
        pos = next_pos

    return result if result is not None else PrefixParseResult(True, False, tuple(actions), "valid_prefix")


def parse_plan_prefix(text: str) -> PrefixParseResult:
    """Parse a complete or partial PlayWorld JSON plan output.

    Returns a ``PrefixParseResult`` indicating whether ``text`` is a valid
    prefix of the PlayWorld JSON schema, whether it is complete, and all
    completed ``Action`` objects extracted in order.
    """
    stripped = text.strip()
    if not stripped:
        return PrefixParseResult(True, False, (), "valid_prefix")

    try:
        loaded = json.loads(stripped)
    except json.JSONDecodeError:
        pass
    else:
        return _validate_complete_payload(loaded)

    compact = _strip_unquoted_whitespace(stripped)
    if len(compact) < len(_HEADER_CANONICAL):
        valid_header = _HEADER_CANONICAL.startswith(compact)
        return PrefixParseResult(
            valid_header,
            False,
            (),
            "valid_prefix" if valid_header else "malformed_header_prefix",
        )
    if not compact.startswith(_HEADER_CANONICAL):
        return PrefixParseResult(False, False, (), "unexpected_top_level_key")
    return _scan_actions_prefix(compact)


def format_plan_json(
    actions: Sequence[Action],
    final_state: WorldState | None = None,
) -> str:
    """Serialize a PlayWorld plan to canonical compact JSON."""
    serialized_actions: list[dict[str, str]] = []
    for action in actions:
        item: dict[str, str] = {"type": action.type}
        if action.target is not None:
            item["target"] = action.target
        if action.resource is not None:
            item["resource"] = action.resource
        serialized_actions.append(item)

    payload: dict[str, Any] = {"actions": serialized_actions}
    if final_state is not None:
        payload["final_state"] = {
            "location": final_state.location,
            "energy": final_state.energy,
        }
    return json.dumps(payload, separators=(",", ":"))
