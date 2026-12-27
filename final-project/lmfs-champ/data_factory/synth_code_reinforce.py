"""Minimal-Diff & Clean Python Code Data Factory ([CODE] contract-compliant).

Asks QEngine (qwen4-35b-a3b, enable_thinking=False, concurrency<=2) to generate:
  - Clean, idiomatic Python function specs + minimal-diff sibling pairs
  - >= 6 independent `assert expr == expected` tests (including >= 2 edge cases)

Hard bans:
  - `hits=set(pos)` / `hits = set(pos)`
  - Unused boilerplate local variables
  - Markdown fences or `<think>` tags inside code
  - Trailing top-level asserts/prints/main guards inside target source
  - Duplicate normalized AST skeleton
  - Any failing assert or AST compliance violation in isolated sandbox
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import (  # noqa: E402
    QEngineClient,
    build_code_prompt,
    check_ast_compliance,
    estimate_tokens,
    extract_json_object,
    has_banned_code_pattern,
    normalize_ast_skeleton,
    run_isolated_python,
    strip_think_and_fences,
)

CODE_FAMILIES: list[tuple[str, str]] = [
    ("odd_vs_even_length", "Contrast odd vs even length sequence handling (median, middle element(s), pair folding, split)."),
    ("adjacent_vs_global_diff", "Contrast adjacent element max/min difference vs global max/min difference, handling <2 elements."),
    ("inplace_vs_return_new", "Specify clearly whether to return a new list/dict without mutating input (verify non-mutation semantics)."),
    ("second_distinct_vs_sorted_neg2", "Find second-largest/smallest DISTINCT value vs with duplicates, handling all-equal or short inputs."),
    ("max_subarray_sum_vs_product", "Kadane-style max subarray sum or max subarray product with all-negative and zero elements."),
    ("dp_negative_empty_edges", "Small clean dynamic programming (coin change, climbing stairs, LIS/LCS, house robber) with empty/0/negative edges."),
    ("stdlib_api_semantics", "Idiomatic use of collections/heapq/bisect/itertools/fractions/datetime/re with subtle boundary semantics."),
    ("interval_merge_overlap", "Merge, intersect, or count overlapping closed/half-open intervals with touching endpoints."),
    ("string_parse_tokenize_edge", "Clean string parsing, run-length encoding, anagram/palindrome, or whitespace/punctuation edge cases."),
    ("grid_bfs_edge", "Compact 2D grid traversal, neighbor counting, shortest path, or matrix rotation with 1x1/empty edges."),
]

_SYSTEM_PROMPT = (
    "You are a senior Python algorithms engineer writing benchmark-grade training tasks. "
    "Respond ONLY with a single valid JSON object. No prose outside JSON."
)

_USER_TEMPLATE = """Create ONE clean, self-contained Python coding problem in the category:
Category: {family}
Focus: {hint}
Variant: {variant_hint}
Seed: {seed_tag}

Requirements:
1. `description`: clear Chinese problem specification stating exact return value, type, and edge-case behavior (empty list, single element, duplicates, negatives, etc.).
2. `signature`: single-line Python function header ending with `:`, e.g. `def solve_example(nums):`
3. `code`: clean, idiomatic, complete executable Python source defining that exact function name and parameter list.
   - NO markdown fences, NO `<think>`, NO trailing asserts/tests/prints/`if __name__ == "__main__"`.
   - NO `hits=set(pos)` / `hits = set(pos)` and NO unused variables.
   - Only pure builtins or explicit imports from: math, collections, itertools, functools, operator, heapq, bisect, string, statistics, fractions, decimal, typing, copy, datetime, numbers, re.
4. `tests`: JSON list of 6 to 8 independent assert strings.
   - EVERY test MUST have exact form `assert <func_call> == <literal_expression>` (single `==` comparison!).
   - Include at least 2 edge-case tests (e.g. empty input, single element, duplicates, all negatives, boundary).
   - Double-check every expected value carefully by hand so ALL tests pass!
5. Return ONLY JSON with exact keys:
   {{"family": "{family}", "description": "...", "signature": "def ...:", "code": "...", "tests": ["assert ...", ...]}}"""

_CODE_SANDBOX_WORKER = r'''
import ast
import builtins
import contextlib
import io
import json
import sys

ALLOWED = {
    "math", "cmath", "collections", "itertools", "functools", "operator", "heapq",
    "re", "bisect", "string", "statistics", "fractions", "decimal", "typing",
    "random", "array", "copy", "datetime", "numbers",
}
modules = {name: __import__(name) for name in sorted(ALLOWED)}
snapshots = {name: vars(m).copy() for name, m in modules.items()}

def _load(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in modules or any(n.startswith("_") or n == "*" for n in fromlist or ()):
        raise ImportError("disallowed import: " + str(name))
    return modules[name]

safe = {k: v for k, v in vars(builtins).items() if k not in {
    "open", "eval", "exec", "compile", "input", "breakpoint", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "help", "exit", "quit", "__loader__", "__spec__"
}}
safe["__import__"] = _load

def reset():
    for name, m in modules.items():
        ns = vars(m)
        ns.clear()
        ns.update(snapshots[name])

def main():
    req = json.loads(sys.stdin.read())
    code = req["code"]
    tests = req["tests"]
    tree = ast.parse(code)
    cases = []
    for line in tests:
        buf = io.StringIO()
        item = {"test": line, "passed": False, "error": ""}
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                stmt = ast.parse(line).body[0]
                if not isinstance(stmt, ast.Assert):
                    raise ValueError("not an assert")
                expr = stmt.test
                if not (isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], ast.Eq)):
                    raise ValueError("assert must be single == comparison")
                env = {"__name__": "submission", "__builtins__": safe.copy()}
                exec(compile(tree, "submission.py", "exec"), env)
                expected = eval(compile(ast.Expression(expr.comparators[0]), "test", "eval"), env)
                actual = eval(compile(ast.Expression(expr.left), "test", "eval"), env)
                assert actual == expected, f"got {actual!r} != {expected!r}"
                item["passed"] = True
            except BaseException as exc:
                item["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            finally:
                reset()
        cases.append(item)
    print(json.dumps({
        "status": "done",
        "passed": sum(c["passed"] for c in cases),
        "total": len(cases),
        "cases": cases,
    }))

if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:200]}"}))
'''


def _validate_assert_eq_lines(tests: Any) -> tuple[list[str], str | None]:
    if not isinstance(tests, list):
        return [], "tests_not_list"
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in tests:
        if not isinstance(raw, str):
            continue
        line = raw.strip()
        if not line.startswith("assert "):
            continue
        if line in seen:
            continue
        try:
            mod = ast.parse(line)
            if len(mod.body) != 1 or not isinstance(mod.body[0], ast.Assert):
                continue
            expr = mod.body[0].test
            if not (isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], ast.Eq)):
                continue
        except SyntaxError:
            continue
        seen.add(line)
        cleaned.append(line)
    if len(cleaned) < 6:
        return [], f"too_few_valid_asserts:{len(cleaned)}"
    return cleaned, None


def _check_clean_toplevel(code: str, fn_name: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"syntax_error:{exc}"
    has_target = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            has_target = True
        elif isinstance(node, (ast.Assert, ast.Expr, ast.If)):
            return f"disallowed_toplevel_{type(node).__name__}"
    if not has_target:
        return "missing_target_function"
    return None


def validate_code_candidate(
    description: str,
    signature: str,
    raw_code: str,
    raw_tests: Any,
    *,
    seen_skeletons: set[str] | None = None,
    timeout_s: float = 5.0,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate spec, hard bans, AST compliance, AST uniqueness, and >= 6 sandbox asserts."""
    desc = str(description).strip()
    sig = str(signature).strip()
    if len(desc) < 12:
        return None, "description_too_short"
    if not re.fullmatch(r"def\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)(?:\s*->\s*[^:]+)?\s*:", sig):
        return None, "invalid_signature"
    try:
        sig_fn = ast.parse(sig + "\n    pass").body[0]
        if not isinstance(sig_fn, ast.FunctionDef):
            return None, "invalid_signature_ast"
        fn_name = sig_fn.name
    except SyntaxError:
        return None, "invalid_signature_syntax"

    code = strip_think_and_fences(str(raw_code)).strip()
    ban = has_banned_code_pattern(code)
    if ban:
        return None, ban

    ast_err = check_ast_compliance(code)
    if ast_err:
        return None, f"ast_compliance:{ast_err}"

    top_err = _check_clean_toplevel(code, fn_name)
    if top_err:
        return None, top_err

    tests, test_err = _validate_assert_eq_lines(raw_tests)
    if test_err:
        return None, test_err

    _, skel_hash = normalize_ast_skeleton(code)
    if seen_skeletons is not None and skel_hash in seen_skeletons:
        return None, "duplicate_ast_skeleton"

    res = run_isolated_python({"code": code, "tests": tests}, _CODE_SANDBOX_WORKER, timeout_s=timeout_s)
    if res.get("status") != "done":
        return None, f"sandbox:{res.get('error', res.get('status'))}"
    if res.get("passed", 0) != res.get("total", -1) or res.get("total", 0) < 6:
        first_fail = next((c.get("error", "") for c in res.get("cases", []) if not c.get("passed")), "")
        return None, f"tests_failed:{res.get('passed')}/{res.get('total')}:{first_fail[:60]}"

    return {
        "description": desc,
        "signature": sig,
        "function_name": fn_name,
        "code": code,
        "tests": tests,
        "skeleton_hash": skel_hash,
    }, None


def make_code_record(
    validated: dict[str, Any],
    *,
    sample_id: str,
    family: str,
    variant: str = "primary",
    max_tokens: int = 3500,
) -> tuple[dict[str, Any] | None, str | None]:
    raw_prompt = validated["description"].rstrip() + "\n\n" + validated["signature"]
    prompt = build_code_prompt(raw_prompt)
    target = validated["code"]
    est = estimate_tokens(prompt + "\n" + target)
    if est > max_tokens:
        return None, f"too_many_tokens:{est}"
    return {
        "id": sample_id,
        "kind": "code",
        "prefix": "[CODE]",
        "image": "",
        "prompt": prompt,
        "target": target,
        "meta": {
            "source": "w8_code_reinforce",
            "family": family,
            "variant": variant,
            "function_name": validated["function_name"],
            "ast_skeleton": validated["skeleton_hash"],
            "tests": validated["tests"],
            "n_tests": len(validated["tests"]),
            "est_tokens": est,
        },
    }, None


async def run_factory(
    *,
    target_count: int,
    max_attempts: int,
    base_url: str,
    model: str,
    concurrency: int,
    output_path: Path,
    stats_path: Path | None,
    seed: int,
    max_tokens: int,
) -> dict[str, Any]:
    client = QEngineClient(base_url=base_url, model=model, concurrency=concurrency)
    rng = random.Random(seed)
    seen_skeletons: set[str] = set()
    accepted_records: list[dict[str, Any]] = []
    reject_reasons: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    attempts = 0
    accepted = 0
    t0 = time.perf_counter()
    lock = asyncio.Lock()

    async def worker(worker_idx: int) -> None:
        nonlocal attempts, accepted
        while True:
            async with lock:
                if accepted >= target_count or attempts >= max_attempts:
                    return
                idx = attempts
                attempts += 1
                family, hint = CODE_FAMILIES[idx % len(CODE_FAMILIES)]
                variant = "sibling_A" if idx % 2 == 0 else "sibling_B_edge_variant"
                variant_hint = (
                    "Standard clear variant focusing on exact boundary definition."
                    if variant == "sibling_A"
                    else "Subtle minimal-diff sibling variant (different tie-break, strict vs non-strict, distinct vs all, or empty-input default)."
                )
                local_seed = rng.randint(1, 10_000_000)

            user_prompt = _USER_TEMPLATE.format(
                family=family,
                hint=hint,
                variant_hint=variant_hint,
                seed_tag=f"w{worker_idx}-i{idx}-s{local_seed}",
            )
            try:
                raw = await client.complete(
                    _SYSTEM_PROMPT,
                    user_prompt,
                    temperature=0.75,
                    max_tokens=1600,
                )
                obj = extract_json_object(raw)
            except Exception as exc:
                async with lock:
                    reject_reasons[f"llm_or_json:{type(exc).__name__}"] += 1
                continue

            validated, err = await asyncio.to_thread(
                validate_code_candidate,
                obj.get("description", ""),
                obj.get("signature", ""),
                obj.get("code", ""),
                obj.get("tests", []),
                seen_skeletons=None,
            )
            if err or validated is None:
                async with lock:
                    reject_reasons[str(err).split(":", 1)[0]] += 1
                continue

            async with lock:
                if accepted >= target_count:
                    return
                if validated["skeleton_hash"] in seen_skeletons:
                    reject_reasons["duplicate_ast_skeleton"] += 1
                    continue
                sample_id = f"w8_code_{accepted:05d}"
                rec, rec_err = make_code_record(
                    validated,
                    sample_id=sample_id,
                    family=family,
                    variant=variant,
                    max_tokens=max_tokens,
                )
                if rec_err or rec is None:
                    reject_reasons[str(rec_err).split(":", 1)[0]] += 1
                    continue
                seen_skeletons.add(validated["skeleton_hash"])
                accepted_records.append(rec)
                accepted += 1
                family_counts[family] += 1
                print(
                    f"[CODE] accepted={accepted}/{target_count} "
                    f"attempts={attempts} family={family} tests={len(validated['tests'])}",
                    flush=True,
                )

    workers = [asyncio.create_task(worker(i)) for i in range(client.concurrency)]
    await asyncio.gather(*workers)

    elapsed_s = time.perf_counter() - t0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in accepted_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "factory": "synth_code_reinforce",
        "target_count": target_count,
        "accepted_count": accepted,
        "attempts": attempts,
        "yield_rate": round(accepted / max(1, attempts), 4),
        "unique_ast_skeletons": len(seen_skeletons),
        "elapsed_s": round(elapsed_s, 2),
        "samples_per_min": round(accepted / max(elapsed_s / 60.0, 1e-6), 2),
        "concurrency": client.concurrency,
        "model": model,
        "family_counts": dict(family_counts),
        "reject_reasons": dict(reject_reasons),
        "output": str(output_path),
    }
    if stats_path:
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Sandbox-verified minimal-diff Python code data factory")
    ap.add_argument("--target-count", type=int, default=20)
    ap.add_argument("--max-attempts", type=int, default=0, help="0 => target_count * 5")
    ap.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=3500)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--stats-out", type=Path, default=None)
    args = ap.parse_args()

    max_attempts = args.max_attempts if args.max_attempts > 0 else args.target_count * 5
    stats = asyncio.run(
        run_factory(
            target_count=args.target_count,
            max_attempts=max_attempts,
            base_url=args.base_url,
            model=args.model,
            concurrency=args.concurrency,
            output_path=args.output,
            stats_path=args.stats_out,
            seed=args.seed,
            max_tokens=args.max_tokens,
        )
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0 if stats["accepted_count"] >= args.target_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
