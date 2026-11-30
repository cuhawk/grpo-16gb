"""Deterministic, executable programmatic verifiers for RLVR / GRPO post-training.

Zero LLM-as-a-judge noise. Every verifier returns a structured ``VerifierResult``
with bounded reward in ``[0.0, 1.0]``, strict binary ``exact_pass``, explicit
``<think>...</think>`` format discipline tracking, and machine-readable diagnostics.

Supported Core AI verifiable tasks:
1. ``strict_json_schema``  — Draft 2020-12 JSON Schema + exact key/value assertions +
   ``<think>...</think>`` format compliance (rejects duplicate keys and NaN/Infinity).
2. ``python_unit_eval``    — AST-checked pure-Python function verification executed in
   an isolated subprocess with strict wall-clock timeouts.
3. ``math_symbolic_exact`` — Exact integer, rational (``Fraction``), and symbolic
   algebraic equivalence (using ``sympy`` when installed, plus an exact pure-Python
   AST rational-substitution verifier fallback).
"""

from __future__ import annotations

import ast
import json
import operator
import re
import subprocess
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

_THINK_EXACT_RE = re.compile(r"^\s*<think>(?P<thought>.*?)</think>\s*(?P<answer>.*)\s*$", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANSWER_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:final\s+answer|answer)\s*[:=]\s*([^\n]+)", re.IGNORECASE
)

_FORBIDDEN_IMPORTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "http",
        "urllib",
        "pathlib",
        "ctypes",
        "importlib",
        "builtins",
        "multiprocessing",
        "threading",
        "signal",
        "tempfile",
        "glob",
        "pickle",
        "marshal",
        "pty",
        "resource",
        "inspect",
    }
)
_FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
    }
)


@dataclass(slots=True)
class VerifierResult:
    """Deterministic reward outcome for one completion."""

    reward: float
    exact_pass: bool
    format_ok: bool
    task_type: str
    details: dict[str, Any] = field(default_factory=dict)


def extract_think_and_answer(completion: str) -> tuple[bool, str | None, str]:
    """Check strict single ``<think>...</think>`` prefix discipline and split answer."""
    match = _THINK_EXACT_RE.match(completion)
    if match is None:
        return False, None, completion.strip()
    thought = match.group("thought")
    answer = match.group("answer").strip()
    # Reject nested or dangling <think> tags inside the thought or answer body.
    if "<think>" in thought or "</think>" in thought or "<think>" in answer or "</think>" in answer:
        return False, None, answer
    if not thought.strip() or not answer:
        return False, None, answer
    return True, thought.strip(), answer


# --------------------------------------------------------------------------- 1. strict_json_schema


def _unique_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return obj


def _reject_nonfinite_constant(token: str) -> None:
    raise ValueError(f"disallowed JSON constant: {token}")


def verify_strict_json_schema(
    completion: str,
    schema: dict[str, Any],
    *,
    expected_fields: dict[str, Any] | None = None,
    require_think: bool = True,
    format_bonus: float = 0.2,
) -> VerifierResult:
    """Verify strict JSON output + Draft 2020-12 schema + optional ground-truth fields.

    Reward schedule (bounded in ``[0.0, 1.0]``):
    - ``format_bonus`` (default ``0.2``) if ``<think>...</think>`` format is clean.
    - ``+0.3`` if the post-think body parses as strict raw JSON (no markdown fences,
      no duplicate keys, no ``NaN``/``Infinity``).
    - ``+0.3`` if it validates against Draft 2020-12 ``schema``.
    - ``+0.2`` (or full remainder to ``1.0``) if all ``expected_fields`` match exactly.
    When ``require_think=False``, clean raw JSON + schema + expected_fields yields ``1.0``.
    """
    format_ok, _thought, body = extract_think_and_answer(completion)
    if not require_think and not format_ok:
        body = completion.strip()

    reward = format_bonus if (require_think and format_ok) else 0.0
    if body.startswith("```"):
        return VerifierResult(
            reward=round(reward, 4),
            exact_pass=False,
            format_ok=format_ok,
            task_type="strict_json_schema",
            details={"error": "markdown code fence not allowed in strict JSON output"},
        )

    try:
        parsed = json.loads(
            body,
            object_pairs_hook=_unique_object_pairs,
            parse_constant=_reject_nonfinite_constant,
        )
    except ValueError as exc:
        return VerifierResult(
            reward=round(reward, 4),
            exact_pass=False,
            format_ok=format_ok,
            task_type="strict_json_schema",
            details={"error": f"invalid JSON: {exc}"},
        )

    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    schema_errors = [err.message for err in validator.iter_errors(parsed)]
    if schema_errors:
        base = reward + (0.3 if require_think else 0.35)
        return VerifierResult(
            reward=round(min(base, 0.99), 4),
            exact_pass=False,
            format_ok=format_ok,
            task_type="strict_json_schema",
            details={"error": "schema mismatch", "schema_errors": schema_errors[:3]},
        )

    if expected_fields is not None:
        mismatches: dict[str, Any] = {}
        if not isinstance(parsed, dict):
            mismatches["$root"] = f"expected object, got {type(parsed).__name__}"
        else:
            for key, expected_val in expected_fields.items():
                actual_val = parsed.get(key)
                if actual_val != expected_val or type(actual_val) is not type(expected_val):
                    mismatches[key] = {"expected": expected_val, "actual": actual_val}
        if mismatches:
            matched = len(expected_fields) - len(mismatches)
            frac = matched / max(len(expected_fields), 1)
            base = reward + (0.55 if require_think else 0.65) + 0.2 * frac
            return VerifierResult(
                reward=round(min(base, 0.95), 4),
                exact_pass=False,
                format_ok=format_ok,
                task_type="strict_json_schema",
                details={"error": "field value mismatch", "mismatches": mismatches},
            )

    exact = format_ok if require_think else True
    final_reward = 1.0 if exact else 0.8
    return VerifierResult(
        reward=round(final_reward, 4),
        exact_pass=exact,
        format_ok=format_ok,
        task_type="strict_json_schema",
        details={"parsed": parsed},
    )


# --------------------------------------------------------------------------- 2. python_unit_eval


def _extract_python_code(text: str) -> str:
    fence = _CODE_FENCE_RE.search(text)
    if fence:
        return fence.group(1).strip()
    return text.strip()


def check_python_ast_safety(code: str) -> tuple[bool, str | None]:
    """Verify pure-Python algorithmic code contains no forbidden imports or builtins."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _FORBIDDEN_IMPORTS:
                    return False, f"forbidden import: {root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if root in _FORBIDDEN_IMPORTS:
                return False, f"forbidden import-from: {root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return False, f"forbidden builtin call: {node.func.id}"
        elif (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("__")
            and node.attr.endswith("__")
        ):
            return False, f"forbidden dunder attribute access: {node.attr}"
    return True, None


def verify_python_unit_eval(
    completion: str,
    function_name: str,
    test_cases: list[dict[str, Any]],
    *,
    require_think: bool = True,
    timeout_s: float = 2.5,
    format_bonus: float = 0.15,
) -> VerifierResult:
    """Verify pure-Python function synthesis in an isolated subprocess with strict timeout.

    Each item in ``test_cases`` has ``{"args": [...], "kwargs": {...}, "expected": ...}``.
    """
    format_ok, _thought, body = extract_think_and_answer(completion)
    if not require_think and not format_ok:
        body = completion.strip()
    code = _extract_python_code(body)
    base_reward = format_bonus if (require_think and format_ok) else 0.0

    safe, err = check_python_ast_safety(code)
    if not safe:
        return VerifierResult(
            reward=round(base_reward, 4),
            exact_pass=False,
            format_ok=format_ok,
            task_type="python_unit_eval",
            details={"error": err},
        )

    runner = f"""
import json, math, sys

namespace = {{}}
code = {code!r}
fn_name = {function_name!r}
cases = json.loads({json.dumps(test_cases)!r})

try:
    exec(compile(code, "<candidate>", "exec"), namespace, namespace)
except Exception as exc:
    print(json.dumps({{"passed": 0, "total": len(cases), "error": f"exec_error: {{type(exc).__name__}}: {{exc}}"}}))
    sys.exit(0)

fn = namespace.get(fn_name)
if not callable(fn):
    print(json.dumps({{"passed": 0, "total": len(cases), "error": f"missing callable {{fn_name}}"}}))
    sys.exit(0)

passed = 0
failures = []
for idx, case in enumerate(cases):
    args = case.get("args", [])
    kwargs = case.get("kwargs", {{}})
    expected = case["expected"]
    try:
        actual = fn(*args, **kwargs)
        ok = (actual == expected) and (type(actual) is type(expected) or (isinstance(actual, (int, float)) and isinstance(expected, (int, float)) and not isinstance(actual, bool) and not isinstance(expected, bool) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)))
        if ok:
            passed += 1
        else:
            failures.append({{"case": idx, "expected": expected, "actual": repr(actual)}})
    except Exception as exc:
        failures.append({{"case": idx, "error": f"{{type(exc).__name__}}: {{exc}}"}})

print(json.dumps({{"passed": passed, "total": len(cases), "failures": failures[:3]}}))
""".strip()

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return VerifierResult(
            reward=round(base_reward, 4),
            exact_pass=False,
            format_ok=format_ok,
            task_type="python_unit_eval",
            details={"error": f"execution timed out after {timeout_s}s"},
        )

    stdout = proc.stdout.strip().splitlines()
    if proc.returncode != 0 or not stdout:
        return VerifierResult(
            reward=round(base_reward, 4),
            exact_pass=False,
            format_ok=format_ok,
            task_type="python_unit_eval",
            details={"error": "subprocess failed", "stderr": proc.stderr[:300]},
        )

    try:
        report = json.loads(stdout[-1])
    except json.JSONDecodeError:
        return VerifierResult(
            reward=round(base_reward, 4),
            exact_pass=False,
            format_ok=format_ok,
            task_type="python_unit_eval",
            details={"error": "non-JSON runner output"},
        )

    passed = int(report.get("passed", 0))
    total = max(int(report.get("total", len(test_cases))), 1)
    frac = passed / total
    all_passed = passed == total

    if require_think:
        reward = base_reward + (1.0 - format_bonus) * frac
        exact_pass = all_passed and format_ok
    else:
        reward = frac
        exact_pass = all_passed

    return VerifierResult(
        reward=round(reward, 4),
        exact_pass=exact_pass,
        format_ok=format_ok,
        task_type="python_unit_eval",
        details=report,
    )


# --------------------------------------------------------------------------- 3. math_symbolic_exact


_ALLOWED_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _normalize_math_expr(expr: str) -> str:
    text = expr.strip()
    text = text.strip("$").strip()
    text = text.rstrip(".")
    # Convert \frac{a}{b} -> ((a)/(b))
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", text)
    text = text.replace("\\cdot", "*").replace("\\times", "*").replace("^", "**")
    text = text.replace(" ", "")
    # Insert implicit multiplication: 2x -> 2*x, 2(x+1) -> 2*(x+1), )x -> )*x, )( -> )*(
    text = re.sub(r"(\d)([A-Za-z(])", r"\1*\2", text)
    text = re.sub(r"(\))([A-Za-z0-9(])", r"\1*\2", text)
    return text


def _extract_last_boxed(body: str) -> str | None:
    """Extract content of the last balanced ``\\boxed{...}`` (handles nested braces like ``\\frac{6}{8}``)."""
    marker = "\\boxed{"
    idx = body.rfind(marker)
    if idx == -1:
        return None
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(body) and depth > 0:
        ch = body[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return body[start:pos].strip()
        pos += 1
    return None


def _extract_math_answer(body: str) -> str:
    boxed = _extract_last_boxed(body)
    if boxed is not None:
        return boxed
    ans_line = _ANSWER_LINE_RE.findall(body)
    if ans_line:
        return ans_line[-1].strip()
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _parse_math_ast(expr: str) -> tuple[ast.Expression, set[str]]:
    norm = _normalize_math_expr(expr)
    if not norm:
        raise ValueError("empty math expression")
    tree = ast.parse(norm, mode="eval")
    variables: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expression):
            continue
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                raise ValueError("non-numeric constant")
            continue
        if isinstance(node, ast.Name):
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", node.id):
                raise ValueError(f"invalid symbol {node.id}")
            variables.add(node.id)
            continue
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            continue
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
            continue
        if (
            type(node) in _ALLOWED_BINOPS
            or type(node) in _ALLOWED_UNARYOPS
            or isinstance(node, ast.Load)
        ):
            continue
        raise ValueError(f"disallowed AST node in math expression: {type(node).__name__}")
    return tree, variables


def _eval_math_ast(node: ast.AST, env: dict[str, Fraction]) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_math_ast(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, int):
            return Fraction(node.value)
        if isinstance(node.value, float):
            return Fraction(str(node.value))
        raise ValueError("unsupported constant")
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        return _ALLOWED_UNARYOPS[type(node.op)](_eval_math_ast(node.operand, env))
    if isinstance(node, ast.BinOp):
        left = _eval_math_ast(node.left, env)
        right = _eval_math_ast(node.right, env)
        if isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right.numerator) > 12:
                raise ValueError("exponent out of safe exact-rational bounds")
            return left**right.numerator
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("division by zero")
        return _ALLOWED_BINOPS[type(node.op)](left, right)
    raise ValueError(f"unsupported node: {type(node).__name__}")


def expressions_equivalent(predicted: str, expected: str) -> tuple[bool, str]:
    """Check exact numerical or symbolic equivalence between two math expressions."""
    # Optional SymPy exact check when available
    try:
        import sympy as sp

        p_expr = sp.sympify(_normalize_math_expr(predicted))
        e_expr = sp.sympify(_normalize_math_expr(expected))
        diff = sp.simplify(p_expr - e_expr)
        if diff == 0:
            return True, "sympy_exact"
        return False, f"sympy_diff={diff}"
    except ImportError:
        pass
    except Exception:
        # Fall back cleanly to exact AST rational verification below.
        pass

    try:
        p_tree, p_vars = _parse_math_ast(predicted)
        e_tree, e_vars = _parse_math_ast(expected)
    except (SyntaxError, ValueError) as exc:
        return False, f"parse_error: {exc}"

    all_vars = sorted(p_vars | e_vars)
    if not all_vars:
        try:
            p_val = _eval_math_ast(p_tree, {})
            e_val = _eval_math_ast(e_tree, {})
        except (ValueError, ZeroDivisionError) as exc:
            return False, f"eval_error: {exc}"
        return (p_val == e_val), f"exact_fraction({p_val} vs {e_val})"

    # Exact deterministic Schwartz-Zippel-style multi-point rational probing over primes
    # (exact arithmetic via Fraction — zero floating-point rounding error!).
    probe_values = [
        Fraction(3),
        Fraction(5),
        Fraction(7),
        Fraction(11),
        Fraction(-2),
        Fraction(13, 2),
    ]
    for step_idx, base in enumerate(probe_values):
        env = {var: base + Fraction(v_idx * 3 + step_idx, 1) for v_idx, var in enumerate(all_vars)}
        try:
            p_val = _eval_math_ast(p_tree, env)
            e_val = _eval_math_ast(e_tree, env)
        except ZeroDivisionError:
            continue
        except ValueError as exc:
            return False, f"eval_error: {exc}"
        if p_val != e_val:
            return False, f"mismatch_at_{env}: {p_val} != {e_val}"
    return True, "exact_rational_symbolic_probe"


def verify_math_symbolic_exact(
    completion: str,
    expected_answer: str,
    *,
    require_think: bool = True,
    format_bonus: float = 0.2,
) -> VerifierResult:
    """Verify exact numerical/symbolic equivalence plus ``<think>...</think>`` format."""
    format_ok, _thought, body = extract_think_and_answer(completion)
    if not require_think and not format_ok:
        body = completion.strip()
    extracted = _extract_math_answer(body)
    equiv, method = expressions_equivalent(extracted, expected_answer)

    if require_think:
        reward = (format_bonus if format_ok else 0.0) + ((1.0 - format_bonus) if equiv else 0.0)
        exact_pass = equiv and format_ok
    else:
        reward = 1.0 if equiv else 0.0
        exact_pass = equiv

    return VerifierResult(
        reward=round(reward, 4),
        exact_pass=exact_pass,
        format_ok=format_ok,
        task_type="math_symbolic_exact",
        details={
            "extracted": extracted,
            "expected": expected_answer,
            "method": method,
            "math_equivalent": equiv,
        },
    )


# --------------------------------------------------------------------------- Unified dispatcher


def verify_completion(
    task: dict[str, Any], completion: str, *, require_think: bool = True
) -> VerifierResult:
    """Dispatch a completion to the appropriate deterministic verifier for ``task``."""
    task_type = str(task["task_type"])
    spec = task["verifier_spec"]
    if task_type == "strict_json_schema":
        return verify_strict_json_schema(
            completion,
            spec["schema"],
            expected_fields=spec.get("expected_fields"),
            require_think=require_think,
        )
    if task_type == "python_unit_eval":
        return verify_python_unit_eval(
            completion,
            spec["function_name"],
            spec["test_cases"],
            require_think=require_think,
            timeout_s=float(spec.get("timeout_s", 2.5)),
        )
    if task_type == "math_symbolic_exact":
        return verify_math_symbolic_exact(
            completion,
            str(spec["expected_answer"]),
            require_think=require_think,
        )
    raise ValueError(f"unknown task_type: {task_type!r}")


__all__ = [
    "VerifierResult",
    "check_python_ast_safety",
    "expressions_equivalent",
    "extract_think_and_answer",
    "verify_completion",
    "verify_math_symbolic_exact",
    "verify_python_unit_eval",
    "verify_strict_json_schema",
]
