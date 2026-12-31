"""Strict AST-validated Python sandbox for executing synthesized transition hypotheses.

Enforces ``docs/roadmap.md`` §13: valid syntax is insufficient; every proposed
executable hypothesis is validated for safety and executed deterministically
without imports, attribute access, I/O, or unbounded loops.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
from typing import Any


def _make_safe_range(max_loop_bound: int) -> Any:
    def _safe_range(*args: int) -> range:
        r = range(*args)
        if len(r) > max_loop_bound:
            raise ValueError(f"range length {len(r)} exceeds sandbox limit {max_loop_bound}")
        return r

    return _safe_range


_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "int": int,
    "bool": bool,
    "sum": sum,
    "len": len,
    "True": True,
    "False": False,
}

_FORBIDDEN_NODE_TYPES: tuple[type[ast.AST], ...] = (
    ast.Import,
    ast.ImportFrom,
    ast.Attribute,
    ast.Global,
    ast.Nonlocal,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.AsyncFor,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.Try,
    ast.Raise,
    ast.Delete,
    ast.Yield,
    ast.YieldFrom,
    ast.Await,
)

_FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "breakpoint",
        "memoryview",
    }
)


@dataclass(frozen=True)
class SandboxExecResult:
    """Outcome of validating and executing a synthesized hypothesis program."""

    ok: bool
    output: int | None
    error_kind: str | None = None
    error_message: str | None = None
    security_violation: bool = False


class SafeHypothesisSandbox:
    """Deterministic AST-restricted evaluator for ``def transition(state, intervention)``."""

    def __init__(
        self,
        *,
        max_code_chars: int = 2400,
        max_ast_nodes: int = 160,
        max_loop_bound: int = 64,
    ) -> None:
        self.max_code_chars = max_code_chars
        self.max_ast_nodes = max_ast_nodes
        self.max_loop_bound = max_loop_bound

    def _check_ast_node(self, node: ast.AST) -> SandboxExecResult | None:
        err: SandboxExecResult | None = None
        if isinstance(node, _FORBIDDEN_NODE_TYPES):
            err = SandboxExecResult(
                False,
                None,
                "security_forbidden_ast",
                f"Forbidden syntax node: {type(node).__name__}",
                security_violation=True,
            )
        elif isinstance(node, ast.Name) and (
            node.id.startswith("__") or node.id in _FORBIDDEN_NAMES
        ):
            err = SandboxExecResult(
                False,
                None,
                "security_forbidden_name",
                f"Forbidden identifier: {node.id!r}",
                security_violation=True,
            )
        elif isinstance(node, ast.FunctionDef) and node.name.startswith("__"):
            err = SandboxExecResult(
                False,
                None,
                "security_forbidden_name",
                f"Forbidden function name: {node.name!r}",
                security_violation=True,
            )
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
            err = SandboxExecResult(
                False,
                None,
                "security_forbidden_op",
                "Bitwise left-shift operator is forbidden in sandbox",
                security_violation=True,
            )
        elif (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Pow)
            and not (
                isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, int)
                and 0 <= node.right.value <= 6
            )
        ):
            err = SandboxExecResult(
                False,
                None,
                "security_pow_bound",
                "Exponent must be an integer constant in [0, 6]",
                security_violation=True,
            )
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "range"
        ):
            for arg in node.args:
                if (
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, int)
                    and abs(arg.value) > self.max_loop_bound
                ):
                    err = SandboxExecResult(
                        False,
                        None,
                        "security_loop_bound",
                        f"range bound {arg.value} exceeds {self.max_loop_bound}",
                        security_violation=True,
                    )
                    break
        return err

    def _parse_and_validate_ast(self, code: str) -> tuple[ast.Module | None, SandboxExecResult]:
        err: SandboxExecResult | None = None
        tree: ast.Module | None = None
        if not isinstance(code, str) or not code.strip():
            err = SandboxExecResult(False, None, "empty_code", "Empty hypothesis code")
        elif len(code) > self.max_code_chars:
            err = SandboxExecResult(
                False,
                None,
                "security_code_too_long",
                f"Code exceeds {self.max_code_chars} characters",
                security_violation=True,
            )
        else:
            try:
                tree = ast.parse(code, mode="exec")
            except SyntaxError as exc:
                err = SandboxExecResult(False, None, "syntax_error", str(exc))

        if err is not None or tree is None:
            return None, err or SandboxExecResult(False, None, "syntax_error", "Parse failed")

        nodes = list(ast.walk(tree))
        if len(nodes) > self.max_ast_nodes:
            return None, SandboxExecResult(
                False,
                None,
                "security_ast_limit",
                f"AST node count {len(nodes)} exceeds {self.max_ast_nodes}",
                security_violation=True,
            )
        has_transition_fn = False
        for node in nodes:
            err = self._check_ast_node(node)
            if err is not None:
                break
            if isinstance(node, ast.FunctionDef) and node.name == "transition":
                has_transition_fn = True
        if err is not None:
            return None, err
        if not has_transition_fn:
            return None, SandboxExecResult(
                False,
                None,
                "missing_entrypoint",
                "Code must define transition(state, intervention)",
            )
        return tree, SandboxExecResult(True, None)

    def validate_and_compile(self, code: str) -> tuple[Any | None, SandboxExecResult]:
        tree, status = self._parse_and_validate_ast(code)
        if not status.ok or tree is None:
            return None, status

        safe_builtins = dict(_SAFE_BUILTINS)
        safe_builtins["range"] = _make_safe_range(self.max_loop_bound)
        namespace: dict[str, Any] = {"__builtins__": safe_builtins}
        try:
            compiled = compile(tree, "<hypothesis>", "exec")
            exec(compiled, namespace, namespace)
        except Exception as exc:  # noqa: BLE001
            return None, SandboxExecResult(
                False, None, "compile_exec_error", f"{type(exc).__name__}: {exc}"
            )

        fn = namespace.get("transition")
        if not callable(fn):
            return None, SandboxExecResult(
                False, None, "missing_entrypoint", "transition is not callable"
            )
        return fn, SandboxExecResult(True, None)

    def evaluate(
        self,
        code: str,
        public_state: dict[str, Any],
        intervention_args: dict[str, Any],
    ) -> SandboxExecResult:
        fn, status = self.validate_and_compile(code)
        if not status.ok or fn is None:
            return status
        try:
            res = fn(copy.deepcopy(public_state), copy.deepcopy(intervention_args))
        except Exception as exc:  # noqa: BLE001
            return SandboxExecResult(False, None, "runtime_error", f"{type(exc).__name__}: {exc}")
        if isinstance(res, bool):
            return SandboxExecResult(True, int(res))
        if isinstance(res, int):
            return SandboxExecResult(True, int(res))
        return SandboxExecResult(
            False,
            None,
            "invalid_return_type",
            f"transition() must return int or bool, got {type(res).__name__}",
        )

    def check_consistency(
        self,
        code: str,
        public_state: dict[str, Any],
        observations: list[tuple[dict[str, Any], int]],
    ) -> tuple[bool, SandboxExecResult]:
        """Return (all_match, last_status) on all (intervention_args, expected_output)."""
        fn, status = self.validate_and_compile(code)
        if not status.ok or fn is None:
            return False, status
        for args, expected in observations:
            try:
                out = fn(copy.deepcopy(public_state), copy.deepcopy(args))
            except Exception as exc:  # noqa: BLE001
                return False, SandboxExecResult(
                    False, None, "runtime_error", f"{type(exc).__name__}: {exc}"
                )
            if isinstance(out, bool):
                out = int(out)
            if not isinstance(out, int):
                return False, SandboxExecResult(
                    False,
                    None,
                    "invalid_return_type",
                    f"Expected int/bool, got {type(out).__name__}",
                )
            if int(out) != int(expected):
                return False, SandboxExecResult(True, int(out), "observation_mismatch", f"{out} != {expected}")
        return True, SandboxExecResult(True, None)
