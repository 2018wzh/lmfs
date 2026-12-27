"""CodeT behavioral clustering, Gold/Silver/Bronze assert filtering, and strict C0 guard."""
from __future__ import annotations

import ast
import asyncio
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from contracts import prompt_protocol as pp
from harness.sandbox import check_ast_compliance

TIER_WEIGHTS: dict[str, float] = {
    "gold": 10.0,
    "silver": 3.0,
    "bronze": 1.0,
}

_DISALLOWED_CALLS = frozenset({"open", "random", "time", "os", "sys", "input", "eval", "exec", "compile"})
_DISALLOWED_IMPORTS = frozenset({"random", "time", "os", "sys", "subprocess", "socket", "pathlib", "shutil"})


@dataclass(frozen=True)
class TestCaseSpec:
    line: str
    tier: str  # "gold", "silver", "bronze"
    weight: float
    source: str


@dataclass
class CodeTResult:
    code: str
    source: str
    replaced_c0: bool
    replace_reason: str
    pass_at_k_proxy: bool
    candidates_count: int
    valid_candidates: int
    tests_used: dict[str, int]
    dropped_tests: list[dict[str, Any]]
    clusters: list[dict[str, Any]]
    repaired: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _signature(raw_prompt: str) -> ast.FunctionDef | None:
    matches = list(re.finditer(r"(?m)^\s*(def\s+[A-Za-z_]\w*\s*\([^)]*\)(?:\s*->[^:\n]+)?\s*:)", raw_prompt))
    if not matches:
        return None
    sig = matches[-1].group(1).strip()
    try:
        mod = ast.parse(sig + "\n    pass")
    except SyntaxError:
        return None
    return next((n for n in mod.body if isinstance(n, ast.FunctionDef)), None)


def extract_func_signature(raw_prompt: str) -> tuple[str, int] | None:
    """Return (func_name, positional_arity) from the final `def ...:` in raw_prompt."""
    func = _signature(raw_prompt)
    if func is None:
        return None
    args = func.args
    arity = len(args.posonlyargs) + len(args.args)
    return func.name, arity


def _contains_float_const(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, float):
            return True
    return False


def _has_disallowed_call_or_import(node: ast.AST) -> str | None:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Import):
            for alias in sub.names:
                root = alias.name.split(".")[0]
                if root in _DISALLOWED_IMPORTS:
                    return f"disallowed_import:{root}"
        if isinstance(sub, ast.ImportFrom):
            root = (sub.module or "").split(".")[0]
            if root in _DISALLOWED_IMPORTS:
                return f"disallowed_import:{root}"
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name) and sub.func.id in _DISALLOWED_CALLS:
                return f"disallowed_call:{sub.func.id}"
            if isinstance(sub.func, ast.Attribute):
                if isinstance(sub.func.value, ast.Name) and sub.func.value.id in _DISALLOWED_IMPORTS:
                    return f"disallowed_call:{sub.func.value.id}.{sub.func.attr}"
    return None


def _is_literal_expr(node: ast.AST) -> bool:
    try:
        ast.literal_eval(node)
        return True
    except (ValueError, TypeError):
        return False


def _extract_assert_lines(raw_text: str | None) -> list[str]:
    if not raw_text:
        return []
    text = pp.strip_markdown_fences(raw_text)
    lines: list[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("assert "):
            lines.append(s)
    return lines


def _input_key(call: ast.Call, parameters: Sequence[str]) -> str:
    """Canonicalize a full positional or named call without evaluating it."""
    if parameters and call.keywords:
        bound = dict(zip(parameters, call.args))
        for kw in call.keywords:
            if kw.arg not in parameters or kw.arg in bound:
                return ast.dump(call)
            bound[kw.arg] = kw.value
        if len(bound) == len(parameters):
            call = ast.Call(func=call.func, args=[bound[p] for p in parameters], keywords=[])
    return ast.dump(call)


def filter_generated_asserts(
    raw_lines: Sequence[str],
    func_name: str,
    expected_arity: int | None = None,
    *,
    seen_inputs: set[str] | None = None,
    tier: str = "bronze",
    source: str = "gen",
    line_sources: Sequence[str] | None = None,
    parameters: Sequence[str] = (),
) -> tuple[list[TestCaseSpec], list[dict[str, Any]]]:
    """Filter all test batches together. A conflicting input loses every generated vote."""
    kept: dict[str, tuple[str, TestCaseSpec]] = {}
    conflicts: set[str] = set()
    dropped: list[dict[str, Any]] = []
    seen = seen_inputs if seen_inputs is not None else set()
    weight = TIER_WEIGHTS.get(tier, 1.0)

    for idx, raw in enumerate(raw_lines):
        line = str(raw).strip()
        if not line.startswith("assert "):
            dropped.append({"line": line, "reason": "not_assert"})
            continue
        try:
            tree = ast.parse(line)
        except SyntaxError:
            dropped.append({"line": line, "reason": "syntax_error"})
            continue
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
            dropped.append({"line": line, "reason": "not_single_assert"})
            continue
        test_node = tree.body[0].test
        if not isinstance(test_node, ast.Compare) or len(test_node.ops) != 1 or not isinstance(test_node.ops[0], ast.Eq):
            dropped.append({"line": line, "reason": "not_eq_compare"})
            continue

        bad = _has_disallowed_call_or_import(test_node)
        if bad:
            dropped.append({"line": line, "reason": bad})
            continue

        lhs, rhs = test_node.left, test_node.comparators[0]
        if ast.dump(lhs, include_attributes=False) == ast.dump(rhs, include_attributes=False):
            dropped.append({"line": line, "reason": "tautology"})
            continue
        if _is_literal_expr(lhs) and _is_literal_expr(rhs):
            dropped.append({"line": line, "reason": "literal_tautology"})
            continue
        if _contains_float_const(lhs) or _contains_float_const(rhs):
            dropped.append({"line": line, "reason": "exact_float_equality"})
            continue

        # Identify which side calls func_name.
        call_node: ast.Call | None = None
        if isinstance(lhs, ast.Call) and isinstance(lhs.func, ast.Name) and lhs.func.id == func_name:
            call_node = lhs
        elif isinstance(rhs, ast.Call) and isinstance(rhs.func, ast.Name) and rhs.func.id == func_name:
            call_node = rhs
        if call_node is None:
            dropped.append({"line": line, "reason": "wrong_func_name"})
            continue
        if expected_arity is not None and len(call_node.args) + len(call_node.keywords) != expected_arity:
            dropped.append({"line": line, "reason": "arity_mismatch"})
            continue

        expected = rhs if call_node is lhs else lhs
        if not _is_literal_expr(expected) or not all(
            _is_literal_expr(arg) for arg in [*call_node.args, *(kw.value for kw in call_node.keywords)]
        ):
            dropped.append({"line": line, "reason": "nonliteral_test"})
            continue
        input_dump = _input_key(call_node, parameters)
        if input_dump in seen:
            dropped.append({"line": line, "reason": "duplicate_input"})
            continue
        value = ast.dump(expected)
        previous = kept.get(input_dump)
        if previous and previous[0] != value:
            dropped.append({"line": previous[1].line, "reason": "conflicting_expected"})
            del kept[input_dump]
            conflicts.add(input_dump)
        if input_dump in conflicts:
            dropped.append({"line": line, "reason": "conflicting_expected"})
        elif previous:
            dropped.append({"line": line, "reason": "duplicate_input"})
        else:
            origin = line_sources[idx] if line_sources is not None else source
            kept[input_dump] = (value, TestCaseSpec(line, tier, weight, origin))

    seen.update(kept)
    seen.update(conflicts)
    return [spec for _, spec in kept.values()], dropped


def _norm_code_ast(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    return ast.dump(tree, include_attributes=False)


def consensus_cluster(clusters, gold):
    passing = [g for g in clusters if not g["has_crash"] and g["gold_pass"] == gold
               and g["silver_pass"] + g["bronze_pass"] > 0]
    return max(passing, key=lambda g: (g["size"], g["weighted_pass"], g["contains_c0"]),
               default=None)


def _cell_signature(cell: dict[str, Any] | None) -> tuple[bool, str]:
    if not cell:
        return (False, "MISSING")
    from harness import v9
    if v9.trial("CODE_DIVERSE_CODET") and cell.get("actual"):
        return (bool(cell.get("passed")), str(cell["actual"]))
    if cell.get("passed"):
        return (True, "PASS")
    err = str(cell.get("error") or cell.get("reason") or cell.get("actual") or "FAIL")
    return (False, err[:120])


def cluster_and_score_codet(
    candidates: Sequence[dict[str, Any]],
    tests: Sequence[TestCaseSpec],
    matrix_results: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group valid candidates by behavioral signature across tests and score S(G).

    Returns (clusters_sorted, dropped_all_fail_bronze).
    """
    n_tests = len(tests)
    dropped_bronze: list[dict[str, Any]] = []

    # Identify Bronze tests failing on ALL syntactically valid candidates.
    valid_indices = [i for i, c in enumerate(candidates) if c.get("valid")]
    active_test_indices: list[int] = []
    for t_idx, spec in enumerate(tests):
        if spec.tier == "bronze" and valid_indices:
            any_pass = any(
                bool((matrix_results[i].get("results") or [{}])[t_idx].get("passed"))
                for i in valid_indices
                if i < len(matrix_results) and t_idx < len(matrix_results[i].get("results") or [])
            )
            if not any_pass:
                dropped_bronze.append({"line": spec.line, "tier": spec.tier, "reason": "all_candidates_failed_bronze"})
                continue
        active_test_indices.append(t_idx)

    # Group by behavioral signature tuple.
    groups: dict[tuple[tuple[bool, str], ...], dict[str, Any]] = {}
    for i, cand in enumerate(candidates):
        if not cand.get("valid"):
            continue
        m_row = matrix_results[i] if i < len(matrix_results) else {}
        res_list = m_row.get("results") or []
        sig = tuple(
            _cell_signature(res_list[t_idx] if t_idx < len(res_list) else None)
            for t_idx in active_test_indices
        )
        if sig not in groups:
            gold_pass = 0
            gold_mask: list[bool] = []
            silver_pass = 0
            bronze_pass = 0
            weighted_pass = 0.0
            pass_mask: list[bool] = []
            for t_idx in range(n_tests):
                passed = t_idx < len(res_list) and bool(res_list[t_idx].get("passed"))
                pass_mask.append(passed)
                spec = tests[t_idx]
                if spec.tier == "gold":
                    gold_mask.append(passed)
                    if passed:
                        gold_pass += 1
                elif spec.tier == "silver" and passed:
                    silver_pass += 1
                elif spec.tier == "bronze" and passed and t_idx in active_test_indices:
                    bronze_pass += 1
                if passed and t_idx in active_test_indices:
                    weighted_pass += spec.weight
            groups[sig] = {
                "sig": sig,
                "members": [],
                "size": 0,
                "rep_index": i,
                "rep_source": cand.get("source", f"C{i}"),
                "rep_code": cand["code"],
                "contains_c0": False,
                "gold_pass": gold_pass,
                "gold_mask": tuple(gold_mask),
                "silver_pass": silver_pass,
                "bronze_pass": bronze_pass,
                "weighted_pass": weighted_pass,
                "pass_mask": tuple(pass_mask),
                "has_crash": bool(m_row.get("crash")),
                "score": 0.0,
            }
        g = groups[sig]
        g["members"].append(cand.get("source", f"C{i}"))
        # Candidates are AST-deduplicated. Repeated samples are diagnostic only.
        g["size"] += 1
        if cand.get("is_c0"):
            g["contains_c0"] = True

    clusters: list[dict[str, Any]] = []
    for g in groups.values():
        g["score"] = round((g["size"] ** 0.5) * g["weighted_pass"], 6)
        clusters.append(g)

    clusters.sort(
        key=lambda g: (g["gold_pass"], g["score"], g["size"], 1 if g["contains_c0"] else 0),
        reverse=True,
    )
    return clusters, dropped_bronze


def should_replace_c0(
    c0_cluster: dict[str, Any] | None,
    best_cluster: dict[str, Any] | None,
    tests: Sequence[TestCaseSpec],
    c0_info: dict[str, Any] | None = None,
    best_info: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Strict R10 Greedy C0 Protection Gate.

    NEVER replaces C0 on a single Bronze assert alone.
    """
    if best_cluster is None:
        return False, "no_best_cluster"
    c0_info = c0_info or {}
    if best_cluster.get("has_crash"):
        return False, "best_unverified"
    if c0_cluster is not None and c0_cluster.get("has_crash"):
        return False, "baseline_unverified"
    if c0_cluster is None or not c0_info.get("valid", True):
        # A missing/invalid program differs from a timed-out verification.
        reliable_passes = (
            best_cluster.get("gold_pass", 0)
            + best_cluster.get("silver_pass", 0)
            + best_cluster.get("bronze_pass", 0)
        )
        if reliable_passes >= 1:
            return True, "c0_crash_or_invalid"
        return False, "c0_invalid_but_best_unverified"

    if best_cluster is c0_cluster or best_cluster.get("contains_c0"):
        return False, "best_is_c0"

    c0_gmask = c0_cluster.get("gold_mask", ())
    best_gmask = best_cluster.get("gold_mask", ())
    no_gold_regression = all((not cg) or bg for cg, bg in zip(c0_gmask, best_gmask))

    if not no_gold_regression:
        return False, "gold_regression"

    # Rule 2: C0 fails a Gold test and best passes all Gold that C0 passed plus strictly more.
    if best_cluster.get("gold_pass", 0) > c0_cluster.get("gold_pass", 0):
        return True, "strictly_more_gold_pass"

    # Rule 3: >= 2 independent valid discriminating tests (Silver/Bronze) pass on best and fail on C0.
    c0_mask = c0_cluster.get("pass_mask", ())
    best_mask = best_cluster.get("pass_mask", ())
    if len(c0_mask) != len(tests) or len(best_mask) != len(tests):
        return False, "incomplete_matrix"
    if any(old and not new for old, new in zip(c0_mask, best_mask)):
        return False, "pass_set_regression"
    discriminating = sum(
        spec.tier in ("silver", "bronze") and not old and new
        for spec, old, new in zip(tests, c0_mask, best_mask)
    )
    if discriminating >= 2:
        return True, f"discriminating_tests_{discriminating}"

    return False, "keep_c0_protected"


def _normalize_matrix_result(raw: Any, n_codes: int, n_tests: int) -> list[dict[str, Any]]:
    """Preserve ordered case flags. A numeric pass count is never a per-case flag."""
    rows = raw.get("results", raw) if isinstance(raw, dict) else raw
    out: list[dict[str, Any]] = []
    for i in range(n_codes):
        if isinstance(rows, list) and len(rows) == n_codes and isinstance(rows[i], dict):
            row = rows[i]
            cases = row.get("results", row.get("cases"))
            if cases is None and n_tests == 1 and isinstance(row.get("passed"), bool):
                cases = [row]
            if (not row.get("crash") and row.get("status", "done") in ("done", "failed")
                    and isinstance(cases, list) and len(cases) == n_tests
                    and all(isinstance(c, dict) and isinstance(c.get("passed"), bool) for c in cases)):
                out.append({"results": cases, "crash": False})
                continue
        out.append({"results": [], "crash": True})
    return out


HIGH_T_K6_CODE_SPECS: tuple[tuple[str, float, str], ...] = (
    ("C0", 0.0, ""),
    ("C1", 0.35, "\n请用最直接简洁的实现方式完成函数。"),
    ("C2", 0.65, "\n请仔细确认 Python 标准库 API 语义与边界条件。"),
    ("C3", 0.85, "\n请采用一种独立的算法思路实现该函数。"),
    ("C4", 0.95, "\n请写一个最简单清晰的暴力/参考实现，确保语义完全正确。"),
    ("C5", 0.75, "\n请严格核对题目规格、边界输入与返回类型后给出实现。"),
)


async def run_codet(
    raw_prompt: str,
    public_tests: Sequence[str],
    generate_many_fn: Callable,
    verify_matrix_fn: Callable,
    *,
    budget_s: float = 4.5,
    enable_repair: bool = True,
    high_temp_k6: bool = True,
    incumbent: str | None = None,
) -> CodeTResult:
    """Protect the actual incumbent when supplied. Standalone probes protect generated C0."""
    started = time.monotonic()
    deadline = started + max(0.0, float(budget_s))
    alternative = os.getenv("V7_CODE_ALT") == "1"

    signature = _signature(raw_prompt)
    parameters = tuple(arg.arg for arg in (*signature.args.posonlyargs, *signature.args.args)) if signature else ()
    func_name = signature.name if signature else "solution"
    arity = len(parameters) if signature else None
    base_code_prompt = pp.build_code_prompt(raw_prompt) if signature else raw_prompt

    if high_temp_k6:
        gen_specs: list[dict[str, Any]] = [
            {
                "prompt": base_code_prompt + hint,
                "max_tokens": 512,
                "temperature": temp,
                "tag": tag,
            }
            for tag, temp, hint in HIGH_T_K6_CODE_SPECS
        ] + [
            {
                "prompt": (
                    f"{pp.PREFIXES['code_test']}\n"
                    f"题目：\n{raw_prompt}\n\n"
                    f"请写出3条常规单元测试，每行一条 `assert {func_name}(...) == ...`。\n"
                    f"不要使用浮点精确相等，不要导入随机/时间/文件模块，不要解释。\n{pp.ANSWER_TRIGGER}"
                ),
                "max_tokens": 256,
                "temperature": 0.10,
                "tag": "T0",
            },
            {
                "prompt": (
                    f"{pp.PREFIXES['code_test']}\n"
                    f"题目：\n{raw_prompt}\n\n"
                    f"请写出3条合法的边界单元测试（空值、单元素、负数或零等），每行一条 `assert {func_name}(...) == ...`。\n"
                    f"不要使用浮点精确相等，不要导入随机/时间/文件模块，不要解释。\n{pp.ANSWER_TRIGGER}"
                ),
                "max_tokens": 256,
                "temperature": 0.25,
                "tag": "T1",
            },
            {
                "prompt": (
                    f"{pp.PREFIXES['code_test']}\n"
                    f"题目：\n{raw_prompt}\n\n"
                    f"请写出3条容易出错的角落/空输入/负数/返回类型单元测试，每行一条 `assert {func_name}(...) == ...`。\n"
                    f"不要使用浮点精确相等，不要导入随机/时间/文件模块，不要解释。\n{pp.ANSWER_TRIGGER}"
                ),
                "max_tokens": 256,
                "temperature": 0.40,
                "tag": "T2",
            },
        ]
        n_codes = 6
        n_tests = 3
    else:
        gen_specs = [
            {"prompt": base_code_prompt, "max_tokens": 512, "temperature": 0.0, "tag": "C0"},
            {
                "prompt": base_code_prompt.replace(
                    pp.ANSWER_TRIGGER,
                    "注意：仔细核对返回类型与边界输入（空输入、极值、重复元素）。\n" + pp.ANSWER_TRIGGER,
                ),
                "max_tokens": 512,
                "temperature": 0.20,
                "tag": "C1",
            },
            {
                "prompt": base_code_prompt.replace(
                    pp.ANSWER_TRIGGER,
                    "注意：请尝试另一种清晰的算法实现思路。\n" + pp.ANSWER_TRIGGER,
                ),
                "max_tokens": 512,
                "temperature": 0.45,
                "tag": "C2",
            },
            {
                "prompt": base_code_prompt.replace(
                    pp.ANSWER_TRIGGER,
                    "注意：使用简洁可靠的 Python 标准库实现。\n" + pp.ANSWER_TRIGGER,
                ),
                "max_tokens": 512,
                "temperature": 0.65,
                "tag": "C3",
            },
            {
                "prompt": (
                    f"{pp.PREFIXES['code_test']}\n"
                    f"题目：\n{raw_prompt}\n\n"
                    f"请写出3条常规单元测试，每行一条 `assert {func_name}(...) == ...`。\n"
                    f"不要使用浮点精确相等，不要导入随机/时间/文件模块，不要解释。\n{pp.ANSWER_TRIGGER}"
                ),
                "max_tokens": 256,
                "temperature": 0.10,
                "tag": "T0",
            },
            {
                "prompt": (
                    f"{pp.PREFIXES['code_test']}\n"
                    f"题目：\n{raw_prompt}\n\n"
                    f"请写出3条合法的边界单元测试（空值、单元素、负数或零等），每行一条 `assert {func_name}(...) == ...`。\n"
                    f"不要使用浮点精确相等，不要导入随机/时间/文件模块，不要解释。\n{pp.ANSWER_TRIGGER}"
                ),
                "max_tokens": 256,
                "temperature": 0.25,
                "tag": "T1",
            },
        ]
        n_codes = 4
        n_tests = 2

    from harness import v9
    diverse = v9.trial("CODE_DIVERSE_CODET")
    if diverse:
        for spec, temp in zip(gen_specs[:n_codes], (0., .3, .5, .65, .3, .5)):
            spec["temperature"] = temp
    if high_temp_k6 and (os.getenv("V76_REVIEW")=="1" or os.getenv("V76_CASES")=="1"):
        from harness.review_roles import code_roles
        gen_specs=code_roles(gen_specs,base_code_prompt,incumbent,func_name)
    high = v9.trial("CODE_HIGH_BUDGET")
    if high:
        for i, temp in enumerate((0., .15, .25, .35, .45, .55, .65, .75)):
            if i >= n_codes:
                gen_specs.insert(i, dict(gen_specs[0], tag=f"C{i}"))
            gen_specs[i]["temperature"] = temp
        n_codes = 8
    raw_outputs = list(await generate_many_fn(gen_specs)) if time.monotonic() < deadline else []
    retryable = len(raw_outputs) != len(gen_specs) or any(r is None for r in raw_outputs)
    raw_outputs.extend([None] * (len(gen_specs) - len(raw_outputs)))
    code_raws = raw_outputs[:n_codes]
    test_raws = raw_outputs[n_codes : n_codes + n_tests]

    # Keep all generated slots. Only add a sandbox row if fast is a distinct AST.
    from harness.v8 import on
    from harness import checks_v8 as checks
    dedup_map: dict[str, dict[str, Any]] = {}
    candidates: list[dict[str, Any]] = []
    for idx, raw_code in enumerate(code_raws):
        tag = f"C{idx}"
        if not raw_code:
            candidates.append({"source": tag, "code": "", "valid": False, "is_c0": idx == 0, "count": 1, "ast_err": "empty"})
            continue
        try:
            code, _, ast_ok = pp.extract_code_submission_with_meta(raw_code, raw_prompt)
        except Exception:
            code = pp.strip_markdown_fences(raw_code)
            ast_ok = _norm_code_ast(code) is not None
        ast_err = check_ast_compliance(code) if (code and ast_ok) else "syntax_error"
        if not ast_err and on("CODE_V2"):ast_err=checks.code_error(code,raw_prompt,func_name)
        norm_ast = _norm_code_ast(code) if ast_err is None else None
        if norm_ast is not None and norm_ast in dedup_map:
            existing = dedup_map[norm_ast]
            existing["count"] += 1
            continue
        entry = {
            "source": tag,
            "code": code,
            "valid": ast_err is None,
            "is_c0": idx == 0,
            "count": 1,
            "ast_err": ast_err,
        }
        if norm_ast is not None:
            dedup_map[norm_ast] = entry
        candidates.append(entry)

    if incumbent and check_ast_compliance(incumbent) is None and (
            not on("CODE_V2") or not checks.code_error(incumbent,raw_prompt,func_name)):
        key = _norm_code_ast(incumbent)
        protected = dedup_map.get(key)
        if protected is None:
            protected = {"source": "FAST", "code": incumbent, "valid": True, "count": 1}
            candidates.append(protected)
        for entry in candidates:
            entry["is_c0"] = entry is protected

    # Build Gold/Silver/Bronze test suite.
    tests: list[TestCaseSpec] = []
    seen_inputs: set[str] = set()
    for pt in public_tests:
        line = str(pt).strip()
        if line.startswith("assert "):
            tests.append(TestCaseSpec(line=line, tier="gold", weight=TIER_WEIGHTS["gold"], source="public"))
            try:
                node = ast.parse(line).body[0]
                if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
                    for side in (node.test.left, *node.test.comparators):
                        if isinstance(side, ast.Call) and isinstance(side.func, ast.Name) and side.func.id == func_name:
                            seen_inputs.add(_input_key(side, parameters))
            except SyntaxError:
                pass

    generated, origins = [], []
    for t_idx, raw_t in enumerate(test_raws):
        extracted = _extract_assert_lines(raw_t)
        generated.extend(extracted)
        origins.extend([f"T{t_idx}"] * len(extracted))
    if on("CODE_V2"):
        for test in tests:
            transformed=checks.metamorphic(test.line,raw_prompt)
            if transformed:
                generated.append(transformed)
                origins.append("metamorphic")
    kept, dropped_tests = filter_generated_asserts(
        generated, func_name, arity, seen_inputs=seen_inputs, line_sources=origins, parameters=parameters,
    )
    if on("CODE_V2"):
        dropped_tests.extend(dict(line=t.line,reason="domain") for t in kept if not checks.check_assert(t.line,raw_prompt))
        kept=[t for t in kept if checks.check_assert(t.line,raw_prompt)]
    tests.extend(kept)

    valid_candidates = [c for c in candidates if c["valid"]]
    c0_entry = next(c for c in candidates if c["is_c0"])

    tests_used = {
        "gold": sum(1 for t in tests if t.tier == "gold"),
        "silver": sum(1 for t in tests if t.tier == "silver"),
        "bronze": sum(1 for t in tests if t.tier == "bronze"),
    }

    public_passed = 0

    def diagnostics():
        return {
            "elapsed_s": round(time.monotonic() - started, 3),
            "policy": "eligible_first" if alternative else "cluster_first",
            "retryable": retryable,
            "protected_source": c0_entry["source"],
            "public_passed": public_passed,
            "duplicate_asts": sum(c["count"] - 1 for c in candidates),
            "dropped_counts": dict(Counter(t["reason"] for t in dropped_tests)),
        }

    rem_budget = deadline - time.monotonic()
    if not valid_candidates or not tests or rem_budget <= 0:
        retryable |= rem_budget <= 0 or not valid_candidates or not (generated or tests)
        return CodeTResult(
            code=c0_entry["code"],
            source=c0_entry["source"],
            replaced_c0=False,
            replace_reason="budget_exhausted" if rem_budget <= 0 else "no_valid_candidates_or_tests",
            pass_at_k_proxy=False,
            candidates_count=len(candidates),
            valid_candidates=len(valid_candidates),
            tests_used=tests_used,
            dropped_tests=dropped_tests,
            clusters=[],
            repaired=False,
            diagnostics=diagnostics(),
        )

    test_lines = [t.line for t in tests]
    raw_matrix = await verify_matrix_fn(
        [c["code"] for c in candidates],
        test_lines,
        timeout_s=min(1.0, rem_budget / 2.0),
        total_timeout_s=min(2.5, rem_budget),
    )
    matrix = _normalize_matrix_result(raw_matrix, len(candidates), len(tests))
    retryable |= time.monotonic() >= deadline or any(
        c["valid"] and row["crash"] for c, row in zip(candidates, matrix)
    )

    clusters, dropped_all_fail = cluster_and_score_codet(candidates, tests, matrix)
    dropped_tests.extend(dropped_all_fail)

    c0_cluster = next((g for g in clusters if g["contains_c0"]), None)
    best_cluster = clusters[0] if clusters else None
    if alternative:
        # Evaluate admissibility before popularity so that a minority solution
        # passing additional tests can challenge a larger, weaker cluster.
        eligible = [g for g in clusters if should_replace_c0(c0_cluster, g, tests, c0_entry)[0]]
        if eligible:
            best_cluster = max(eligible, key=lambda g: (g["gold_pass"], g["weighted_pass"], g["score"]))
    replace, reason = should_replace_c0(c0_cluster, best_cluster, tests, c0_info=c0_entry, best_info=None)
    if diverse and kept:
        winner = consensus_cluster(clusters, tests_used["gold"])
        if winner:
            best_cluster = winner
            replace, reason = not winner["contains_c0"], "execution_consensus"
        elif c0_cluster and c0_cluster["gold_pass"] == tests_used["gold"]:
            replace, reason = False, "no_passing_consensus"
    if retryable and c0_entry["valid"]:
        replace, reason = False, "incomplete_verification"

    chosen_cluster = best_cluster if replace else c0_cluster
    chosen_code = chosen_cluster["rep_code"] if replace else c0_entry["code"]
    chosen_source = chosen_cluster["rep_source"] if replace else c0_entry["source"]
    public_passed = chosen_cluster["gold_pass"] if chosen_cluster else 0
    repaired = False

    # Both debug attempts share the original solver deadline.
    total_gold = tests_used["gold"]
    self_failed = high and chosen_cluster and not all(chosen_cluster["pass_mask"])
    needs_repair = public_passed < total_gold or self_failed
    if v9.trial("CODE_SELF_DEBUG"):
        if enable_repair and deadline - time.monotonic() >= 4:
            row = next(r for c, r in zip(candidates, matrix) if c["code"] == chosen_code)
            for minimum in (4., 4.5):
                left = deadline - time.monotonic()
                if left < minimum or all(cell["passed"] for cell in row["results"]):
                    break
                try:
                    patch = await asyncio.wait_for(
                        _debug_once(raw_prompt, chosen_code, tests, row, generate_many_fn,
                                    verify_matrix_fn, deadline, generated, origins), left)
                except Exception:
                    break
                if not patch or time.monotonic() >= deadline:
                    break
                chosen_code, row = patch
                chosen_source = reason = "self_debug"
                repaired = replace = True
                retryable = False
    elif enable_repair and not retryable and needs_repair and (deadline - time.monotonic()) > 0.8:
        fail_lines: list[str] = []
        if chosen_cluster is not None:
            for t_idx, passed in enumerate(chosen_cluster["pass_mask"]):
                if not passed and (high or tests[t_idx].tier in ("gold", "silver")):
                    fail_lines.append(tests[t_idx].line)
        repair_note = "错误摘要：代码存在语法/运行错误或未通过以下测试：\n" + ("\n".join(fail_lines[:3]) if fail_lines else "语法/运行异常")
        if high:
            repair_note = "Previous solution:\n" + chosen_code[:2500] + "\n" + repair_note
        repair_prompt = base_code_prompt.replace(
            pp.ANSWER_TRIGGER,
            f"{repair_note}\n请修复上述问题并输出完整函数。\n{pp.ANSWER_TRIGGER}",
        )
        repair_outputs = await generate_many_fn([{"prompt": repair_prompt, "max_tokens": 512, "temperature": 0.0, "tag": "REPAIR"}])
        repair_out = repair_outputs[0] if repair_outputs else None
        retryable = repair_out is None or deadline <= time.monotonic()
        if repair_out and not retryable:
            try:
                r_code, _, r_ok = pp.extract_code_submission_with_meta(repair_out, raw_prompt)
            except Exception:
                r_code = pp.strip_markdown_fences(repair_out)
                r_ok = _norm_code_ast(r_code) is not None
            rem_r = deadline - time.monotonic()
            if r_code and r_ok and check_ast_compliance(r_code) is None and rem_r > 0:
                r_raw_mat = await verify_matrix_fn(
                    [r_code],
                    test_lines,
                    timeout_s=min(0.8, rem_r),
                    total_timeout_s=min(1.5, rem_r),
                )
                r_mat = _normalize_matrix_result(r_raw_mat, 1, len(tests))[0]
                retryable = r_mat["crash"] or time.monotonic() >= deadline
                r_res = r_mat.get("results") or []
                r_gold_pass = sum(
                    1 for t_idx, t in enumerate(tests)
                    if t.tier == "gold" and t_idx < len(r_res) and r_res[t_idx].get("passed")
                )
                r_gold_mask = tuple(
                    t_idx < len(r_res) and bool(r_res[t_idx].get("passed"))
                    for t_idx, t in enumerate(tests)
                    if t.tier == "gold"
                )
                base_gold_mask = chosen_cluster["gold_mask"] if chosen_cluster else ()
                no_reg = all((not bg) or rg for bg, rg in zip(base_gold_mask, r_gold_mask))
                improves_self = (self_failed and len(r_res) == len(tests)
                                 and all(cell.get("passed") for cell in r_res))
                if not retryable and no_reg and (r_gold_pass > public_passed or improves_self):
                    chosen_code = r_code
                    chosen_source = "REPAIR"
                    public_passed = r_gold_pass
                    replace = True
                    reason = "repair_improved"
                    repaired = True

    pass_at_k = any(
        (g["gold_pass"] == total_gold if total_gold > 0 else (g["silver_pass"] + g["bronze_pass"]) > 0)
        for g in clusters if g["members"] != ["FAST"]
    )
    compact_clusters = [
        {
            "source": g["rep_source"],
            "members": g["members"],
            "size": g["size"],
            "score": g["score"],
            "gold_pass": g["gold_pass"],
            "silver_pass": g["silver_pass"],
            "bronze_pass": g["bronze_pass"],
            "contains_c0": g["contains_c0"],
            "pass_mask": list(g["pass_mask"]),
        }
        for g in clusters
    ]
    return CodeTResult(
        code=chosen_code,
        source=chosen_source,
        replaced_c0=replace,
        replace_reason=reason,
        pass_at_k_proxy=pass_at_k,
        candidates_count=len(candidates),
        valid_candidates=len(valid_candidates),
        tests_used=tests_used,
        dropped_tests=dropped_tests,
        clusters=compact_clusters,
        repaired=repaired,
        diagnostics=diagnostics(),
    )

async def _debug_once(prompt, code, tests, row, generate, verify, deadline, generated, origins):
    old = row["results"]
    if row["crash"] or deadline - time.monotonic() < 4:
        return
    failures = []
    for test, case in zip(tests, old):
        err = case.get("error") or case.get("exception") or case.get("error_type") or ""
        votes = {origin for line, origin in zip(generated, origins) if line == test.line}
        if not case["passed"] and (len(votes) >= 2 or test.tier in ("gold", "silver") or
                                   (err and not str(err).startswith("AssertionError"))):
            failures.append(f"{test.line}\n{err} expected={case.get('expected')} actual={case.get('actual')}")
    if not failures:
        return
    feedback = ( "\nPrevious solution:\n" + code +
        "\nFailing tests:\n" + "\n".join(failures[:3]) +
        "\nFix the underlying bug. Return the complete corrected function.")
    request = pp.build_code_prompt(prompt).replace(pp.ANSWER_TRIGGER, feedback + "\n" + pp.ANSWER_TRIGGER)
    out = await generate([dict(prompt=request, tag="SELF_DEBUG", temperature=0., max_tokens=768)])
    patch, _, ok = pp.extract_code_submission_with_meta(out[0], prompt)
    left = deadline - time.monotonic()
    if not ok or not patch or check_ast_compliance(patch) is not None or left <= 0:
        return
    raw = await verify([patch], [t.line for t in tests], timeout_s=min(1., left),
                       total_timeout_s=min(2.5, left))
    result = _normalize_matrix_result(raw, 1, len(tests))[0]
    new = result["results"]
    if result["crash"] or any(c.get("crash") or c.get("exception") or
            not str(c.get("error") or c.get("error_type") or "").strip() in ("", "AssertionError")
            for c in new):
        return
    if any(a["passed"] and not b["passed"] for a, b in zip(old, new)):
        return
    if sum(c["passed"] for c in new) > sum(c["passed"] for c in old):
        return patch, result
