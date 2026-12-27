"""Shared Math conflict decision guard used identically by harness/solvers.py and eval/eval_dev.py."""
from __future__ import annotations
from harness import v10

import ast
import math
import re
from decimal import Decimal


def strict_numeric(text: str) -> str:
    """Extract a strict normalized numeric string, or empty string if invalid."""
    if text is None:
        return ""
    s = str(text).strip()
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1].strip()
    if "<think>" in s:
        return ""
    s = re.sub(r"^答案[：:]\s*", "", s).strip()
    s = s.replace("−", "-").replace(",", "").strip()
    if re.fullmatch(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", s):
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return "0" if s in ("", "+", "-") else s
    return ""


def calc_numeric(value) -> str:
    """The sandbox can return a finite float printed in scientific notation."""
    if isinstance(value, float) and math.isfinite(value):
        if v10.enabled("MATH_CLEAN") and abs(value - round(value)) < 1e-9:
            return str(round(value))
        value = format(Decimal(str(value)), "f")
    return strict_numeric("" if value is None else str(value))


def _to_finite_float(val: str) -> float | None:
    if not val:
        return None
    try:
        f = float(val)
    except (ValueError, TypeError):
        return None
    return f if math.isfinite(f) else None


def numeric_equal(a: str, b: str, tol: float = 1e-6) -> bool:
    fa = _to_finite_float(a)
    fb = _to_finite_float(b)
    if fa is None or fb is None:
        return False
    return abs(fa - fb) <= tol * max(1.0, abs(fa), abs(fb))


def prompt_requests_integer(raw_prompt: str) -> bool:
    return bool(
        re.search(
            r"(取整|整数|四舍五入|向上取整|向下取整|舍去小数|保留\s*0\s*位|nearest integer|integer part|round to(?: the nearest)? integer)",
            raw_prompt,
            re.IGNORECASE,
        )
    )


def prompt_requests_radians(raw_prompt: str) -> bool:
    return bool(re.search(r"(弧度|\bradians?\b|\brad\b)", raw_prompt, re.IGNORECASE))


def prompt_requests_angle(raw_prompt: str) -> bool:
    return bool(re.search(r"(°|度|角|\bangles?\b|\bdegrees?\b)", raw_prompt, re.IGNORECASE))


def _result_operations(source: str) -> set[str]:
    """Inspect calls, never comments or strings. Match the sandbox's result precedence."""
    try:
        tree = ast.parse(source or "")
    except (SyntaxError, ValueError, RecursionError):
        return set()
    # For straight-line scripts follow assignments backwards from the final
    # expression, result or answer. Keep all operations for complex control flow.
    body = tree.body
    expr = body[-1].value if body and isinstance(body[-1], ast.Expr) else None
    statements = body[:-1] if expr is not None else body
    roots = [tree]
    if all(isinstance(s, (ast.Import, ast.ImportFrom)) or (
        isinstance(s, ast.Assign) and all(isinstance(t, ast.Name) for t in s.targets)
    ) for s in statements):
        assignments = [s for s in statements if isinstance(s, ast.Assign)]
        bound = {t.id for s in assignments for t in s.targets}
        if expr is not None or bound.intersection({"result", "answer"}):
            roots = [expr] if expr is not None else []
            needed = ({n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}
                      if expr is not None else {"result" if "result" in bound else "answer"})
            for stmt in reversed(assignments):
                targets = {t.id for t in stmt.targets}
                if targets & needed:
                    roots.append(stmt.value)
                    needed -= targets
                    needed.update(n.id for n in ast.walk(stmt.value) if isinstance(n, ast.Name))
    ops = set()
    for root in roots:
        for node in ast.walk(root):
            if isinstance(node, ast.FloorDiv):
                ops.add("//")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    ops.add(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    ops.add(node.func.attr)
    return ops


def is_redundant_degrees(calc_source: str, fast_ans: str, calc_ans: str, raw_prompt: str) -> bool:
    """Detect redundant math.degrees(x) turning an already-degree angle into x * 180 / pi."""
    if not calc_source or "degrees" not in calc_source:
        return False
    if not prompt_requests_angle(raw_prompt) or prompt_requests_radians(raw_prompt):
        return False
    f_val = _to_finite_float(fast_ans)
    c_val = _to_finite_float(calc_ans)
    if f_val is None or c_val is None:
        return False
    if not (0.0 < f_val <= 360.0) or c_val <= 360.0:
        return False
    expected = f_val * (180.0 / math.pi)
    return (abs(c_val - expected) / max(1.0, abs(c_val)) <= 0.02
            and "degrees" in _result_operations(calc_source))


def is_suspicious_precision_loss(calc_source: str, fast_ans: str, calc_ans: str, raw_prompt: str) -> bool:
    """Detect int()/round()// truncating a non-integer Fast answer when rounding isn't requested."""
    if prompt_requests_integer(raw_prompt):
        return False
    f_val = _to_finite_float(fast_ans)
    c_val = _to_finite_float(calc_ans)
    if f_val is None or c_val is None:
        return False
    if abs(f_val - round(f_val)) < 1e-9:
        return False
    if abs(c_val - round(c_val)) > 1e-9:
        return False
    return bool(_result_operations(calc_source) & {"int", "round", "//", "floor", "ceil"})


def resolve_math_conflict(
    prompt: str,
    fast_value: str | None,
    calc_source: str | None,
    calc_value: str | None,
    review_value: str | None = None,
) -> tuple[str, str, float]:
    """Unified Math conflict resolver.

    Returns ``(chosen_answer, decision_reason, confidence)``.
    """
    fast_clean = strict_numeric(fast_value or "")
    calc_clean = strict_numeric(calc_value or "")
    calc_code = calc_source or ""

    # 1. Invalid calc -> keep fast.
    if not calc_clean:
        return (fast_clean, "keep_fast_invalid_calc", 0.70 if fast_clean else 0.05)

    # 2. Invalid fast -> accept calc.
    if not fast_clean:
        return (calc_clean, "accept_calc_no_fast", 0.92)

    # 3. Agreement -> boost confidence.
    if numeric_equal(fast_clean, calc_clean):
        return (fast_clean, "agree_boost", 0.95)

    # 4. Guard 1: redundant math.degrees() / radian-to-degree conversion.
    if is_redundant_degrees(calc_code, fast_clean, calc_clean, prompt):
        return (fast_clean, "reject_redundant_degrees", 0.85)

    # 5. Guard 2: suspicious precision loss via int()/round()//floor/ceil.
    if is_suspicious_precision_loss(calc_code, fast_clean, calc_clean, prompt):
        return (fast_clean, "reject_precision_loss", 0.85)

    # 6. Guard 3: optional independent review tie-breaker.
    review_clean = strict_numeric(review_value or "")
    if review_clean:
        if numeric_equal(review_clean, fast_clean):
            return (fast_clean, "review_supports_fast", 0.92)
        if numeric_equal(review_clean, calc_clean):
            return (calc_clean, "review_supports_calc", 0.92)

    # 7. Default genuine conflict: trust executed Python calc over mental fast guess.
    return (calc_clean, "accept_verified_calc", 0.90)
