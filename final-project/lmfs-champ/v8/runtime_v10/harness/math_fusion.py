"""Math multi-CALC consensus fusion and conservative Help option evidence fusion."""

from __future__ import annotations
import ast
import asyncio
import math
import operator
import re
import time
from typing import Any, Callable, Sequence
from contracts import prompt_protocol as pp
from harness import math_guard, trace_log as audit

_SAFE_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_UNIT_RE = re.compile("(cm|mm|km|kg|min|度|°|元|%|m|g|s|h)\\s*$", re.IGNORECASE)
_OPTION_LINE_RE = re.compile("(?m)^\\s*([A-D])[.、:：)\\]]\\s*(.+?)\\s*$")


def _safe_eval_math_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_math_ast(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and (not isinstance(node.value, bool))
    ):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id.lower() == "pi":
            return math.pi
        if node.id.lower() == "e":
            return math.e
        raise ValueError(f"Unsupported symbol: {node.id}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return _SAFE_UNARYOPS[type(node.op)](_safe_eval_math_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _safe_eval_math_ast(node.left)
        right = _safe_eval_math_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return _SAFE_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and (len(node.args) == 1):
        if node.func.id == "sqrt":
            arg = _safe_eval_math_ast(node.args[0])
            if arg < 0:
                raise ValueError("Negative sqrt")
            return math.sqrt(arg)
    raise ValueError("Unsafe math expression")


def parse_math_option_value(text: str | None) -> tuple[float | None, str | None]:
    """Parse numeric value and optional unit from an A-D option string without eval()."""
    if not text:
        return (None, None)
    s = str(text).strip()
    if not s:
        return (None, None)
    s = s.replace("−", "-").replace("×", "*").replace("÷", "/").replace("，", "").replace(",", "")
    unit: str | None = None
    um = _UNIT_RE.search(s)
    if um:
        raw_u = um.group(1)
        unit = "percent" if raw_u == "%" else raw_u
        s = s[: um.start()].strip()
    s = s.replace("π", "pi")
    s = re.sub("√\\s*(\\d+(?:\\.\\d+)?)", "sqrt(\\1)", s)
    s = re.sub("√\\s*\\(([^)]+)\\)", "sqrt(\\1)", s)
    s = re.sub("(\\d)\\s*(pi|sqrt\\()", "\\1*\\2", s)
    s = s.strip("() \t") if s.startswith("(") and s.endswith(")") else s.strip()
    try:
        tree = ast.parse(s, mode="eval")
        val = _safe_eval_math_ast(tree)
    except Exception:
        return (None, unit)
    if not isinstance(val, (float, int)) or not math.isfinite(val):
        return (None, unit)
    if unit == "percent":
        val /= 100.0
    return (val, unit)


def values_close(a: float, b: float, *, rel_tol: float = 0.0001, abs_tol: float = 1e-06) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))


def canonical_ast_signature(code: str | None) -> str:
    if not code or not code.strip():
        return ""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return f"invalid:{code.strip()[:64]}"
    locals_ = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and (node.id != "result"):
            locals_.setdefault(node.id, f"@{len(locals_)}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            node.id = locals_.get(node.id, node.id)
    return ast.dump(tree, include_attributes=False)


def _to_finite(text: str | None) -> float | None:
    clean = math_guard.strict_numeric(text or "")
    if not clean:
        return None
    try:
        val = float(clean)
    except (ValueError, TypeError):
        return None
    return val if math.isfinite(val) else None


async def _eval_one_calc(eval_calc_fn: Callable, code: str, timeout_s: float) -> Any:
    if asyncio.iscoroutinefunction(eval_calc_fn):
        return await eval_calc_fn(code, timeout_s)
    return await asyncio.to_thread(eval_calc_fn, code, timeout_s)


async def run_math_multi_calc(
    raw_prompt: str,
    image: Any,
    fast_value: str,
    fast_valid: bool,
    generate_many_fn: Callable,
    eval_calc_fn: Callable,
    *,
    budget_s: float = 4.0,
) -> dict[str, Any]:
    """Run 4 diverse CALC programs, apply math_guard, and fuse by numeric clustering."""
    started = time.monotonic()
    deadline = started + max(0.0, float(budget_s))
    calc_prompt = pp.build_math_calc_prompt(raw_prompt)
    perspectives = [calc_prompt] * 4
    perspectives[1:] = [
        pp.build_math_calc_prompt(
            raw_prompt
            + "\nWrite a Python script that identifies the geometric figure, applies the correct angle or area relationship with consistent units, and outputs only the numeric result."
        ),
        pp.build_math_calc_prompt(
            raw_prompt
            + "\nUse coordinates or count disjoint pieces. Read the given labels first. Finish with result = expression."
        ),
        pp.build_math_calc_prompt(
            raw_prompt
            + "\n先辨清题目所求数量，区分角度、长度和面积。只使用图中给出的条件，程序末行给出 result。"
        ),
    ]
    temperatures = (0.0, 0.2, 0.4, 0.6)
    specs: list[dict[str, Any]] = [
        {
            "prompt": perspectives[idx],
            "max_tokens": 448,
            "temperature": temp,
            "tag": f"CALC{idx}",
            "image": image,
        }
        for idx, temp in enumerate(temperatures)
    ]
    try:
        raw_codes = list(await asyncio.wait_for(generate_many_fn(specs), deadline - time.monotonic()))
    except asyncio.TimeoutError:
        raw_codes = []
        audit.emit("math_generation_timeout", branches=len(specs))
    fast_clean = math_guard.strict_numeric(fast_value) if fast_valid else ""
    fast_float = _to_finite(fast_clean)
    numeric_evidence: list[dict[str, Any]] = []
    if fast_clean and fast_float is not None:
        numeric_evidence.append(
            {
                "source": "FAST",
                "value": fast_clean,
                "float_val": fast_float,
                "ast_sig": "fast",
                "guard_flag": None,
            }
        )
    valid_calcs: list[dict[str, Any]] = []
    seen = {}
    for idx, spec in enumerate(specs):
        if spec.get("skipped"):
            continue
        branch = dict(source=spec["tag"], temperature=spec["temperature"], structured=False)
        if time.monotonic() >= deadline:
            audit.emit("math_branch", **branch, status="budget_exhausted")
            continue
        raw_code = raw_codes[idx] if idx < len(raw_codes) else None
        code = pp.strip_markdown_fences(raw_code or "").strip()
        if not code:
            audit.emit("math_branch", **branch, status="missing" if raw_code is None else "empty")
            continue
        from harness import checks_v8 as checks

        sig = canonical_ast_signature(code)
        branch.update(ast_hash=audit.digest(sig), code_hash=audit.digest(code))
        if sig in seen:
            audit.emit("math_branch", **branch, status="duplicate", duplicate_of=seen[sig])
            continue
        timeout_s = min(1.0, deadline - time.monotonic())
        try:
            exec_res = await asyncio.wait_for(_eval_one_calc(eval_calc_fn, code, timeout_s), timeout_s)
        except Exception as exc:
            audit.emit("math_branch", **branch, status="exec_error", exception=type(exc).__name__)
            continue
        raw_val = exec_res.get("value") if isinstance(exec_res, dict) else exec_res
        clean_val = math_guard.calc_numeric(raw_val)
        certificate = None
        f_val = _to_finite(clean_val)
        if not clean_val or f_val is None:
            audit.emit(
                "math_branch", **branch, status="invalid_number" if raw_val is not None else "no_result"
            )
            continue
        seen[sig] = spec["tag"]
        guard_flag: str | None = None
        if fast_clean and math_guard.is_redundant_degrees(code, fast_clean, clean_val, raw_prompt):
            guard_flag = "reject_redundant_degrees"
        elif fast_clean and math_guard.is_suspicious_precision_loss(
            code, fast_clean, clean_val, raw_prompt
        ):
            guard_flag = "reject_precision_loss"
        audit.emit("math_branch", **branch, status=guard_flag or "valid")
        ev = {
            "source": f"CALC{idx}",
            "value": clean_val,
            "float_val": f_val,
            "ast_sig": sig,
            "guard_flag": guard_flag,
            "code": code,
        }
        numeric_evidence.append({k: v for k, v in ev.items() if k != "code"})
        if guard_flag is None:
            if certificate is not None:
                ev["certificate"] = certificate
            valid_calcs.append(ev)
    if not valid_calcs:
        return {
            "chosen": fast_clean,
            "confidence": 0.65 if fast_clean else 0.05,
            "valid": bool(fast_clean),
            "source": "fast_fallback_no_calc",
            "conflict": True,
            "numeric_evidence": numeric_evidence,
            "clusters": [],
        }
    if len(valid_calcs) == 1:
        c0 = valid_calcs[0]
        chosen, reason, conf = math_guard.resolve_math_conflict(
            raw_prompt, fast_clean, c0["code"], c0["value"]
        )
        agrees = math_guard.numeric_equal(fast_clean, c0["value"])
        if fast_clean and (not agrees):
            if reason == "accept_verified_calc":
                conf = 0.72
            else:
                chosen, reason, conf = (fast_clean, "retain_fast_conflict", 0.6)
        return {
            "chosen": chosen,
            "confidence": conf,
            "valid": bool(chosen),
            "source": f"single_calc:{reason}",
            "conflict": not agrees and bool(fast_clean),
            "numeric_evidence": numeric_evidence,
            "clusters": [
                {
                    "value": c0["value"],
                    "float_val": c0["float_val"],
                    "sources": [c0["source"]],
                    "distinct_asts": 1,
                    "has_fast": agrees,
                }
            ],
        }
    clusters: list[dict[str, Any]] = []
    for calc in valid_calcs:
        placed = False
        for cl in clusters:
            if math_guard.numeric_equal(cl["value"], calc["value"]):
                if "certificate" in calc:
                    cl["value"] = checks.representative(cl["value"], calc["certificate"])
                cl["sources"].append(calc["source"])
                cl["ast_sigs"].add(calc["ast_sig"])
                cl["min_idx"] = min(cl["min_idx"], int(calc["source"].replace("CALC", "")))
                placed = True
                break
        if not placed:
            clusters.append(
                {
                    "value": calc["value"],
                    "float_val": calc["float_val"],
                    "sources": [calc["source"]],
                    "ast_sigs": {calc["ast_sig"]},
                    "has_fast": math_guard.numeric_equal(fast_clean, calc["value"]),
                    "min_idx": int(calc["source"].replace("CALC", "")),
                }
            )
    for cl in clusters:
        cl["distinct_asts"] = len(cl["ast_sigs"])
    clusters.sort(
        key=lambda cl: (
            cl["distinct_asts"],
            len(cl["sources"]),
            1 if cl["has_fast"] else 0,
            -cl["min_idx"],
        ),
        reverse=True,
    )
    top = clusters[0]
    public_clusters = [
        {
            "value": cl["value"],
            "float_val": cl["float_val"],
            "sources": list(cl["sources"]),
            "distinct_asts": cl["distinct_asts"],
            "has_fast": cl["has_fast"],
        }
        for cl in clusters
    ]
    conflict = len(clusters) > 1 or (fast_float is not None and (not top["has_fast"]))
    fast_cl = next((cl for cl in clusters if cl["has_fast"]), None)
    if fast_cl is not None and fast_cl["distinct_asts"] >= 2:
        return {
            "chosen": fast_cl["value"],
            "confidence": 0.95,
            "valid": True,
            "source": "fast_plus_multi_calc_agree",
            "conflict": conflict,
            "numeric_evidence": numeric_evidence,
            "clusters": public_clusters,
        }
    if top["distinct_asts"] >= 3:
        return {
            "chosen": top["value"],
            "confidence": 0.92,
            "valid": True,
            "source": "multi_calc_consensus",
            "conflict": conflict,
            "numeric_evidence": numeric_evidence,
            "clusters": public_clusters,
        }
    if len(clusters) == 2 and len(clusters[0]["sources"]) == len(clusters[1]["sources"]):
        chosen_cl = fast_cl if fast_cl is not None else top
        size = top["distinct_asts"]
        suffix = "keep_fast" if fast_cl is not None else "top"
        return {
            "chosen": chosen_cl["value"],
            "confidence": 0.55,
            "valid": True,
            "source": f"split_{size}_{size}_{suffix}",
            "conflict": True,
            "numeric_evidence": numeric_evidence,
            "clusters": public_clusters,
        }
    if len(clusters) >= 3 and top["distinct_asts"] == 1:
        if fast_clean:
            return {
                "chosen": fast_clean,
                "confidence": 0.4,
                "valid": True,
                "source": "high_disagreement_keep_fast",
                "conflict": True,
                "numeric_evidence": numeric_evidence,
                "clusters": public_clusters,
            }
        c0 = valid_calcs[0]
        return {
            "chosen": c0["value"],
            "confidence": 0.4,
            "valid": True,
            "source": "high_disagreement_keep_calc0",
            "conflict": True,
            "numeric_evidence": numeric_evidence,
            "clusters": public_clusters,
        }
    conf = 0.85 if top["distinct_asts"] >= 2 else 0.65
    return {
        "chosen": top["value"],
        "confidence": conf,
        "valid": True,
        "source": "calc_majority",
        "conflict": conflict,
        "numeric_evidence": numeric_evidence,
        "clusters": public_clusters,
    }


def _parse_options(hint_text: str) -> dict[str, tuple[float | None, str | None]]:
    options: dict[str, tuple[float | None, str | None]] = {}
    for m in _OPTION_LINE_RE.finditer(hint_text or ""):
        options[m.group(1)] = parse_math_option_value(m.group(2))
    return options


def _is_calc_source(source: Any) -> bool:
    s = str(source or "").strip()
    if not s:
        return False
    return s.upper().startswith("CALC") and s.upper() != "FAST" and (s != "math_fast")


def fuse_math_help_evidence(
    hint_text: str, numeric_evidence: Sequence[dict[str, Any]], choice_probs: dict[str, float]
) -> dict[str, Any]:
    """Conservatively fuse numeric CALC evidence with multimodal A-D choice_probs.

    Requires at least 2 distinct non-rejected CALC scripts matching a unique option
    to boost that option's score; otherwise leaves choice_probs untouched.
    """
    labels = tuple((k for k in ("A", "B", "C", "D") if k in choice_probs))
    if not labels:
        return {"fused": False, "probs": dict(choice_probs), "best": None, "reason": "no_choice_probs"}
    top_choice = max(labels, key=lambda k: choice_probs[k])
    options = _parse_options(hint_text)
    if len(options) < 2 or all((v[0] is None for v in options.values())):
        return {
            "fused": False,
            "probs": dict(choice_probs),
            "best": top_choice,
            "reason": "unparseable_options",
        }
    match_counts: dict[str, int] = {k: 0 for k in labels}
    match_calc_sigs: dict[str, set[str]] = {k: set() for k in labels}
    for ev in numeric_evidence:
        if ev.get("guard_flag") is not None:
            continue
        if not _is_calc_source(ev.get("source")):
            continue
        val = ev.get("float_val")
        if val is None or not math.isfinite(float(val)):
            continue
        fval = float(val)
        matched_letters: list[str] = []
        for letter in labels:
            opt_val, opt_unit = options.get(letter, (None, None))
            if opt_val is None:
                continue
            if values_close(fval, opt_val):
                matched_letters.append(letter)
            elif opt_unit == "percent" and values_close(fval, opt_val * 100.0):
                matched_letters.append(letter)
        if len(matched_letters) == 1:
            ltr = matched_letters[0]
            sig = str(ev.get("ast_sig") or "").strip() or str(ev.get("source") or "").strip()
            if sig:
                match_counts[ltr] += 1
                match_calc_sigs[ltr].add(sig)
    ev_ranked = sorted(labels, key=lambda k: (len(match_calc_sigs[k]), match_counts[k]), reverse=True)
    ev_best = ev_ranked[0]
    ev_best_n = len(match_calc_sigs[ev_best])
    ev_second_n = len(match_calc_sigs[ev_ranked[1]]) if len(ev_ranked) > 1 else 0
    if ev_best_n < 2:
        return {
            "fused": False,
            "probs": dict(choice_probs),
            "best": top_choice,
            "reason": "insufficient_distinct_calc_evidence",
            "distinct_calc_count": ev_best_n,
        }
    if ev_best_n == ev_second_n:
        return {
            "fused": False,
            "probs": dict(choice_probs),
            "best": top_choice,
            "reason": "tied_calc_evidence",
            "distinct_calc_count": ev_best_n,
        }
    alpha = 2.5
    weighted = {k: max(1e-09, float(choice_probs[k])) * (alpha if k == ev_best else 1.0) for k in labels}
    total = sum(weighted.values())
    fused_probs = {k: round(v / total, 6) for k, v in weighted.items()}
    best = max(labels, key=lambda k: fused_probs[k])
    return {
        "fused": True,
        "probs": fused_probs,
        "best": best,
        "evidence_target": ev_best,
        "strong_consensus": True,
        "distinct_calc_count": ev_best_n,
        "alpha": alpha,
        "reason": "strong_calc_consensus_boost",
    }
