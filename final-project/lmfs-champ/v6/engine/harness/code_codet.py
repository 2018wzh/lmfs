"""CodeT behavioral clustering, Gold/Silver/Bronze assert filtering, and strict C0 guard."""
from __future__ import annotations

import ast
import re
import time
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


def extract_func_signature(raw_prompt: str) -> tuple[str, int] | None:
    """Return (func_name, positional_arity) from the final `def ...:` in raw_prompt."""
    matches = list(re.finditer(r"(?m)^\s*(def\s+[A-Za-z_]\w*\s*\([^)]*\)(?:\s*->[^:\n]+)?\s*:)", raw_prompt))
    if not matches:
        return None
    sig = matches[-1].group(1).strip()
    try:
        mod = ast.parse(sig + "\n    pass")
    except SyntaxError:
        return None
    func = next((n for n in mod.body if isinstance(n, ast.FunctionDef)), None)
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


def filter_generated_asserts(
    raw_lines: Sequence[str],
    func_name: str,
    expected_arity: int | None = None,
    *,
    seen_inputs: set[str] | None = None,
    tier: str = "bronze",
    source: str = "gen",
) -> tuple[list[TestCaseSpec], list[dict[str, Any]]]:
    """Validate generated `assert f(...) == ...` lines strictly via AST."""
    kept: list[TestCaseSpec] = []
    dropped: list[dict[str, Any]] = []
    seen = set(seen_inputs) if seen_inputs is not None else set()
    weight = TIER_WEIGHTS.get(tier, 1.0)

    for raw in raw_lines:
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

        input_dump = ast.dump(call_node, include_attributes=False)
        if input_dump in seen:
            dropped.append({"line": line, "reason": "duplicate_input"})
            continue
        seen.add(input_dump)
        kept.append(TestCaseSpec(line=line, tier=tier, weight=weight, source=source))

    return kept, dropped


def _norm_code_ast(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    return ast.dump(tree, include_attributes=False)


def _cell_signature(cell: dict[str, Any] | None) -> tuple[bool, str]:
    if not cell:
        return (False, "MISSING")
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
        weight_mult = max(1, int(cand.get("count", 1)))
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
        g["size"] += weight_mult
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
    best_info = best_info or {}

    if c0_cluster is None or not c0_info.get("valid", True) or c0_cluster.get("has_crash"):
        # Rule 1: C0 invalid / crashed and best passes >=1 reliable test (or is valid).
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
    discriminating = 0
    for idx, spec in enumerate(tests):
        if spec.tier in ("silver", "bronze"):
            if idx < len(c0_mask) and idx < len(best_mask) and (not c0_mask[idx]) and best_mask[idx]:
                discriminating += 1
    if discriminating >= 2:
        return True, f"discriminating_tests_{discriminating}"

    # Rule 4: |best_cluster| >= 2 independent solutions and strictly higher score with no Gold regression.
    if best_cluster.get("size", 0) >= 2 and best_cluster.get("score", 0.0) > c0_cluster.get("score", 0.0):
        return True, "consensus_cluster_higher_score"

    return False, "keep_c0_protected"


def _normalize_matrix_result(raw: Any, n_codes: int, n_tests: int) -> list[dict[str, Any]]:
    """Keep sandbox cases in order. A numeric pass count is never a per-test result."""
    rows = raw.get("results", raw) if isinstance(raw, dict) else raw
    out: list[dict[str, Any]] = []
    for i in range(n_codes):
        if isinstance(rows, list) and i < len(rows) and isinstance(rows[i], dict):
            row = rows[i]
            cases = row.get("results", row.get("cases"))
            crash = bool(row.get("crash")) or row.get("status", "done") not in ("done", "failed")
            if cases is None and n_tests == 1 and isinstance(row.get("passed"), bool):
                cases = [row]
            if (not isinstance(cases, list) or len(cases) != n_tests or
                    not all(isinstance(c, dict) and isinstance(c.get("passed"), bool) for c in cases)):
                out.append({"results": [], "crash": True})
            else:
                out.append({"results": cases, "crash": crash})
        else:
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
) -> CodeTResult:
    """Run CodeT multi-candidate generation, independent test filtering, clustering, and C0 guard."""
    started = time.monotonic()
    deadline = started + max(0.5, float(budget_s))

    sig_info = extract_func_signature(raw_prompt)
    func_name = sig_info[0] if sig_info else "solution"
    arity = sig_info[1] if sig_info else None
    base_code_prompt = pp.build_code_prompt(raw_prompt) if sig_info else raw_prompt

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

    raw_outputs = list(await generate_many_fn(gen_specs))
    code_raws = raw_outputs[:n_codes]
    test_raws = raw_outputs[n_codes : n_codes + n_tests]

    # Extract & AST-dedup code candidates while preserving C0 identity and count.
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
        norm_ast = _norm_code_ast(code) if ast_err is None else None
        if norm_ast is not None and norm_ast in dedup_map:
            existing = dedup_map[norm_ast]
            existing["count"] += 1
            if idx == 0:
                existing["is_c0"] = True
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

    # Build Gold/Silver/Bronze test suite.
    tests: list[TestCaseSpec] = []
    dropped_tests: list[dict[str, Any]] = []
    seen_inputs: set[str] = set()
    for pt in public_tests:
        line = str(pt).strip()
        if line.startswith("assert "):
            tests.append(TestCaseSpec(line=line, tier="gold", weight=TIER_WEIGHTS["gold"], source="public"))
            try:
                node = ast.parse(line).body[0]
                if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
                    seen_inputs.add(ast.dump(node.test.left, include_attributes=False))
            except SyntaxError:
                pass

    for t_idx, raw_t in enumerate(test_raws):
        extracted = _extract_assert_lines(raw_t)
        kept_t, dropped_t = filter_generated_asserts(
            extracted,
            func_name,
            arity,
            seen_inputs=seen_inputs,
            tier="bronze",
            source=f"T{t_idx}",
        )
        tests.extend(kept_t)
        dropped_tests.extend(dropped_t)

    valid_candidates = [c for c in candidates if c["valid"]]
    c0_entry = next((c for c in candidates if c["is_c0"]), None)

    tests_used = {
        "gold": sum(1 for t in tests if t.tier == "gold"),
        "silver": sum(1 for t in tests if t.tier == "silver"),
        "bronze": sum(1 for t in tests if t.tier == "bronze"),
    }

    if not valid_candidates or not tests:
        chosen = c0_entry or (candidates[0] if candidates else {"code": "", "source": "empty", "valid": False})
        return CodeTResult(
            code=chosen["code"],
            source=chosen["source"],
            replaced_c0=False,
            replace_reason="no_valid_candidates_or_tests",
            pass_at_k_proxy=False,
            candidates_count=len(candidates),
            valid_candidates=len(valid_candidates),
            tests_used=tests_used,
            dropped_tests=dropped_tests,
            clusters=[],
            repaired=False,
            diagnostics={"elapsed_s": round(time.monotonic() - started, 3)},
        )

    test_lines = [t.line for t in tests]
    rem_budget = max(0.5, deadline - time.monotonic())
    raw_matrix = await verify_matrix_fn(
        [c["code"] for c in candidates],
        test_lines,
        timeout_s=min(1.0, rem_budget / 2.0),
        total_timeout_s=min(2.5, rem_budget),
    )
    matrix = _normalize_matrix_result(raw_matrix, len(candidates), len(tests))

    clusters, dropped_all_fail = cluster_and_score_codet(candidates, tests, matrix)
    dropped_tests.extend(dropped_all_fail)

    c0_cluster = next((g for g in clusters if g["contains_c0"]), None)
    best_cluster = clusters[0] if clusters else None
    replace, reason = should_replace_c0(c0_cluster, best_cluster, tests, c0_info=c0_entry, best_info=None)

    chosen_cluster = best_cluster if replace else (c0_cluster or best_cluster)
    chosen_code = chosen_cluster["rep_code"] if chosen_cluster else (c0_entry["code"] if c0_entry else "")
    chosen_source = chosen_cluster["rep_source"] if chosen_cluster else (c0_entry["source"] if c0_entry else "empty")
    repaired = False

    # Optional 1-round targeted repair if remaining budget > 0.8s and failure matches trigger.
    total_gold = tests_used["gold"]
    needs_repair = (
        chosen_cluster is None
        or chosen_cluster.get("has_crash")
        or (total_gold > 0 and chosen_cluster.get("gold_pass", 0) < total_gold)
        or (c0_entry is not None and not c0_entry["valid"] and (chosen_cluster is None or chosen_cluster.get("gold_pass", 0) < total_gold))
    )
    if enable_repair and needs_repair and (deadline - time.monotonic()) > 0.8:
        fail_lines: list[str] = []
        if chosen_cluster is not None:
            for t_idx, passed in enumerate(chosen_cluster["pass_mask"]):
                if not passed and tests[t_idx].tier in ("gold", "silver"):
                    fail_lines.append(tests[t_idx].line)
        repair_note = "错误摘要：代码存在语法/运行错误或未通过以下测试：\n" + ("\n".join(fail_lines[:3]) if fail_lines else "语法/运行异常")
        repair_prompt = base_code_prompt.replace(
            pp.ANSWER_TRIGGER,
            f"{repair_note}\n请修复上述问题并输出完整函数。\n{pp.ANSWER_TRIGGER}",
        )
        repair_out = (await generate_many_fn([{"prompt": repair_prompt, "max_tokens": 512, "temperature": 0.0, "tag": "REPAIR"}]))[0]
        if repair_out:
            try:
                r_code, _, r_ok = pp.extract_code_submission_with_meta(repair_out, raw_prompt)
            except Exception:
                r_code = pp.strip_markdown_fences(repair_out)
                r_ok = _norm_code_ast(r_code) is not None
            if r_code and r_ok and check_ast_compliance(r_code) is None:
                rem_r = max(0.3, deadline - time.monotonic())
                r_raw_mat = await verify_matrix_fn(
                    [r_code],
                    test_lines,
                    timeout_s=min(0.8, rem_r),
                    total_timeout_s=min(1.5, rem_r),
                )
                r_mat = _normalize_matrix_result(r_raw_mat, 1, len(tests))[0]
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
                base_gold_pass = chosen_cluster["gold_pass"] if chosen_cluster else 0
                base_gold_mask = chosen_cluster["gold_mask"] if chosen_cluster else ()
                no_reg = all((not bg) or rg for bg, rg in zip(base_gold_mask, r_gold_mask))
                if no_reg and (
                    chosen_cluster is None
                    or chosen_cluster.get("has_crash")
                    or r_gold_pass > base_gold_pass
                ):
                    chosen_code = r_code
                    chosen_source = "REPAIR"
                    replace = True
                    reason = "repair_improved"
                    repaired = True

    pass_at_k = any(
        (g["gold_pass"] == total_gold if total_gold > 0 else (g["silver_pass"] + g["bronze_pass"]) > 0)
        for g in clusters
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
        diagnostics={"elapsed_s": round(time.monotonic() - started, 3)},
    )
