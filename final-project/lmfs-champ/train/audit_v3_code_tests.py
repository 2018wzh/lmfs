"""Mutation audit for V3 code test generation (`code_test.jsonl`).

Verifies generated assert lines against matching reference solutions from
`w8_v25_full/code.jsonl` (or any reference JSONL keyed by id or normalized
prompt) using `harness.sandbox.SandboxPool.verify_code`.

For each matched task:
1. Confirms reference solution passes ALL generated asserts (`ref_pass_rate`).
2. Generates up to `--max-mutants-per-task` (default 5) AST mutants:
   - `>` <-> `>=`
   - `<` <-> `<=`
   - `+` <-> `-`
   - numeric `ast.Constant` offset `+1` (excluding bools)
   - flip `reverse=True/False` keyword argument
   - drop simple `if ...: return ...` early return
3. Measures `MutationScore = killed / valid_mutants`.
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.sandbox import SandboxPool

_WS_PUNCT_RE = re.compile(r"[\s。.,，！!？?\"'“”‘’()（）\[\]{}:：;；、\-—_]+")


def _norm_prompt(s: str) -> str:
    return _WS_PUNCT_RE.sub("", (s or "").strip().lower())


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing JSONL: {path}")
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def extract_assert_lines(target: str) -> list[str]:
    lines: list[str] = []
    for ln in (target or "").splitlines():
        s = ln.strip()
        if s.startswith("assert "):
            lines.append(s)
    return lines


def _extract_code_body(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        parts = s.splitlines()
        if len(parts) >= 2:
            if parts[-1].strip().startswith("```"):
                parts = parts[1:-1]
            else:
                parts = parts[1:]
            return "\n".join(parts).strip()
    return s


def _ast_dump_safe(code: str) -> str | None:
    try:
        return ast.dump(ast.parse(code))
    except SyntaxError:
        return None


def _candidate_mutation_sites(tree: ast.AST) -> list[tuple[str, int, int, str]]:
    """Return deterministic list of (kind, lineno, col_offset, detail) mutation sites."""
    sites: list[tuple[str, int, int, str]] = []
    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", -1)
        col = getattr(node, "col_offset", -1)
        if isinstance(node, ast.Compare):
            for idx, op in enumerate(node.ops):
                if isinstance(op, (ast.Gt, ast.GtE, ast.Lt, ast.LtE)):
                    sites.append(("cmp", lineno, col, f"{idx}:{type(op).__name__}"))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            sites.append(("binop", lineno, col, type(node.op).__name__))
        elif (
            isinstance(node, ast.Call)
            and any(kw.arg == "reverse" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool) for kw in node.keywords)
        ):
            sites.append(("flip_reverse", lineno, col, "reverse"))
        elif (
            isinstance(node, ast.If)
            and len(node.body) == 1
            and isinstance(node.body[0], ast.Return)
            and not node.orelse
        ):
            sites.append(("drop_early_return", lineno, col, "if_return"))
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
        ):
            sites.append(("const_plus_1", lineno, col, str(node.value)))
    return sites


class _SingleSiteMutator(ast.NodeTransformer):
    def __init__(self, target_site: tuple[str, int, int, str]) -> None:
        self.kind, self.lineno, self.col, self.detail = target_site
        self.applied = False

    def _match(self, node: ast.AST) -> bool:
        return (
            not self.applied
            and getattr(node, "lineno", -1) == self.lineno
            and getattr(node, "col_offset", -1) == self.col
        )

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        node = self.generic_visit(node)
        if self.kind == "cmp" and self._match(node):
            idx_s, op_name = self.detail.split(":", 1)
            idx = int(idx_s)
            if idx < len(node.ops):
                op = node.ops[idx]
                swap = {
                    ast.Gt: ast.GtE(),
                    ast.GtE: ast.Gt(),
                    ast.Lt: ast.LtE(),
                    ast.LtE: ast.Lt(),
                }
                if type(op) in swap and type(op).__name__ == op_name:
                    node.ops[idx] = swap[type(op)]
                    self.applied = True
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        node = self.generic_visit(node)
        if self.kind == "binop" and self._match(node):
            if isinstance(node.op, ast.Add):
                node.op = ast.Sub()
                self.applied = True
            elif isinstance(node.op, ast.Sub):
                node.op = ast.Add()
                self.applied = True
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node = self.generic_visit(node)
        if self.kind == "flip_reverse" and self._match(node):
            for kw in node.keywords:
                if kw.arg == "reverse" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
                    kw.value = ast.Constant(value=not kw.value.value)
                    self.applied = True
                    break
        return node

    def visit_If(self, node: ast.If) -> ast.AST:
        if self.kind == "drop_early_return" and self._match(node):
            self.applied = True
            return ast.copy_location(ast.Pass(), node)
        return self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if (
            self.kind == "const_plus_1"
            and self._match(node)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
        ):
            self.applied = True
            return ast.copy_location(ast.Constant(value=node.value + 1), node)
        return node


def generate_ast_mutants(ref_code: str, max_mutants: int = 5) -> list[tuple[str, str]]:
    """Generate up to max_mutants distinct valid AST mutants as (kind, mutated_code)."""
    if max_mutants <= 0:
        return []
    try:
        base_tree = ast.parse(ref_code)
    except SyntaxError:
        return []
    base_dump = ast.dump(base_tree)
    seen_dumps: set[str] = {base_dump}
    out: list[tuple[str, str]] = []

    # Prioritize structural/semantic operators before raw constant offsets
    priority = {"cmp": 0, "binop": 1, "flip_reverse": 2, "drop_early_return": 3, "const_plus_1": 4}
    sites = sorted(_candidate_mutation_sites(base_tree), key=lambda s: (priority.get(s[0], 9), s[1], s[2]))

    for site in sites:
        if len(out) >= max_mutants:
            break
        mut_tree = copy.deepcopy(base_tree)
        transformer = _SingleSiteMutator(site)
        mut_tree = transformer.visit(mut_tree)
        if not transformer.applied:
            continue
        ast.fix_missing_locations(mut_tree)
        try:
            mut_code = ast.unparse(mut_tree)
        except Exception:
            continue
        mut_dump = _ast_dump_safe(mut_code)
        if mut_dump is None or mut_dump in seen_dumps:
            continue
        seen_dumps.add(mut_dump)
        out.append((site[0], mut_code))
    return out


def _index_reference_solutions(ref_rows: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, str]]:
    by_id: dict[str, str] = {}
    by_prompt: dict[str, str] = {}
    for r in ref_rows:
        code = _extract_code_body(str(r.get("target") or r.get("code") or ""))
        if not code:
            continue
        rid = str(r.get("id") or "").strip()
        if rid:
            by_id[rid] = code
        meta = r.get("meta") if isinstance(r.get("meta"), dict) else {}
        for pkey in (r.get("prompt"), meta.get("raw_prompt"), meta.get("source_prompt")):
            if pkey:
                np = _norm_prompt(str(pkey))
                if np:
                    by_prompt[np] = code
    return by_id, by_prompt


def audit_code_tests(
    code_test_jsonl: Path,
    ref_code_jsonl: Path,
    *,
    max_mutants_per_task: int = 5,
    limit: int | None = None,
    timeout_s: float = 1.5,
    workers: int = 4,
) -> dict[str, Any]:
    started = time.perf_counter()
    test_rows = _load_jsonl(code_test_jsonl)
    if limit is not None:
        test_rows = test_rows[:limit]
    ref_rows = _load_jsonl(ref_code_jsonl)
    ref_by_id, ref_by_prompt = _index_reference_solutions(ref_rows)

    matched = 0
    unmatched = 0
    no_asserts = 0
    ref_passed = 0
    valid_mutants_total = 0
    killed_mutants_total = 0
    mutant_kind_counts: Counter[str] = Counter()
    mutant_kind_killed: Counter[str] = Counter()
    per_task: list[dict[str, Any]] = []

    with SandboxPool(workers) as pool:
        for idx, row in enumerate(test_rows):
            rid = str(row.get("id") or f"row_{idx}")
            meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
            ref_id = str(row.get("orig_id") or meta.get("orig_id") or meta.get("ref_id") or meta.get("source_id") or rid).strip()
            ref_code = ref_by_id.get(ref_id) or ref_by_id.get(rid)
            if not ref_code:
                for pkey in (row.get("prompt"), meta.get("raw_prompt"), meta.get("source_prompt")):
                    if pkey:
                        ref_code = ref_by_prompt.get(_norm_prompt(str(pkey)))
                        if ref_code:
                            break
            if not ref_code:
                unmatched += 1
                per_task.append({"id": rid, "status": "unmatched"})
                continue

            matched += 1
            asserts = extract_assert_lines(str(row.get("target") or ""))
            if not asserts:
                no_asserts += 1
                per_task.append({"id": rid, "status": "no_asserts"})
                continue

            ref_res = pool.verify_code(ref_code, asserts, timeout_s=timeout_s)
            ref_ok = (ref_res.get("status") == "done" and ref_res.get("passed") == len(asserts))
            if ref_ok:
                ref_passed += 1

            task_valid_mut = 0
            task_killed_mut = 0
            if ref_ok:
                mutants = generate_ast_mutants(ref_code, max_mutants=max_mutants_per_task)
                for m_kind, m_code in mutants:
                    task_valid_mut += 1
                    mutant_kind_counts[m_kind] += 1
                    m_res = pool.verify_code(m_code, asserts, timeout_s=timeout_s)
                    killed = not (m_res.get("status") == "done" and m_res.get("passed") == len(asserts))
                    if killed:
                        task_killed_mut += 1
                        mutant_kind_killed[m_kind] += 1
                valid_mutants_total += task_valid_mut
                killed_mutants_total += task_killed_mut

            per_task.append({
                "id": rid,
                "status": "ok" if ref_ok else "ref_failed",
                "num_asserts": len(asserts),
                "ref_passed": ref_ok,
                "valid_mutants": task_valid_mut,
                "killed_mutants": task_killed_mut,
                "mutation_score": round(task_killed_mut / task_valid_mut, 4) if task_valid_mut else None,
            })

    ref_pass_rate = round(ref_passed / matched, 4) if matched else 0.0
    mutation_score = round(killed_mutants_total / valid_mutants_total, 4) if valid_mutants_total else 0.0
    by_kind = {
        k: {
            "valid": mutant_kind_counts[k],
            "killed": mutant_kind_killed[k],
            "kill_rate": round(mutant_kind_killed[k] / mutant_kind_counts[k], 4) if mutant_kind_counts[k] else 0.0,
        }
        for k in sorted(mutant_kind_counts)
    }

    return {
        "task": "W9-D4_code_test_mutation_audit",
        "code_test_jsonl": str(code_test_jsonl),
        "ref_code_jsonl": str(ref_code_jsonl),
        "max_mutants_per_task": max_mutants_per_task,
        "total_rows": len(test_rows),
        "matched": matched,
        "unmatched": unmatched,
        "no_asserts": no_asserts,
        "ref_passed": ref_passed,
        "ref_pass_rate": ref_pass_rate,
        "valid_mutants": valid_mutants_total,
        "killed_mutants": killed_mutants_total,
        "mutation_score": mutation_score,
        "by_mutant_kind": by_kind,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "per_task": per_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit V3 code_test.jsonl via AST mutation testing.")
    parser.add_argument("--code-test-jsonl", type=Path, required=True)
    parser.add_argument("--ref-code-jsonl", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=Path("reports/w9_wave2/w9d4_test_mutation_audit.json"))
    parser.add_argument("--max-mutants-per-task", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout-s", type=float, default=1.5)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    report = audit_code_tests(
        args.code_test_jsonl,
        args.ref_code_jsonl,
        max_mutants_per_task=args.max_mutants_per_task,
        limit=args.limit,
        timeout_s=args.timeout_s,
        workers=args.workers,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "matched": report["matched"],
        "ref_passed": report["ref_passed"],
        "ref_pass_rate": report["ref_pass_rate"],
        "valid_mutants": report["valid_mutants"],
        "killed_mutants": report["killed_mutants"],
        "mutation_score": report["mutation_score"],
        "out_json": str(args.out_json),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
