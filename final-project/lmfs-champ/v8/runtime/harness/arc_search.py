"""ARC Program Search and Progressive D4 (2->4->8) Transduction Voting engine."""
from __future__ import annotations

import asyncio
import json
from serving.backend import expert_scope
import os
import re
import time
from collections import Counter
from contextvars import ContextVar
from typing import Any, Sequence

from contracts import prompt_protocol as pp
from harness import trace_log as audit, hybrid_decision as hybrid, v9
from harness.arc_cpu_solver import solve_arc_cpu
from harness.sandbox import check_ast_compliance
from harness.session import Candidate, QuestionSession
from serving.backend import GenerationRequest

Grid = list[list[int]]
TrainPairs = list[tuple[Grid, Grid]]
ARC_DEADLINE = ContextVar("arc_deadline", default=float("inf"))


def _remaining_s(session: QuestionSession) -> float:
    return min(session.safe_remaining_ms() / 1000, ARC_DEADLINE.get() - time.monotonic())


D4_OPS: tuple[str, ...] = (
    "id",
    "flip_h",
    "rot180",
    "flip_v",
    "rot90",
    "rot270",
    "transpose",
    "anti_transpose",
)

D4_INVERSE: dict[str, str] = {
    "id": "id",
    "rot90": "rot270",
    "rot180": "rot180",
    "rot270": "rot90",
    "flip_h": "flip_h",
    "flip_v": "flip_v",
    "transpose": "transpose",
    "anti_transpose": "anti_transpose",
}

# Progressive schedule: 2 -> 4 -> 8 symmetries.
D4_STAGES: tuple[tuple[str, ...], ...] = (
    ("id", "flip_h"),
    ("rot180", "flip_v"),
    ("rot90", "rot270", "transpose", "anti_transpose"),
)

# Mix reflected/rotated and transposed/untransposed views before retrying identity.
_BATCH_OPS = ("rot90", "flip_h", "rot180", "transpose", "rot270", "flip_v", "anti_transpose", "id")


def recolor(grid, shift):
    """Cycle the nine foreground labels. Negating shift inverts the view."""
    return [[1 + (c - 1 + shift) % 9 if c else 0 for c in row]
            for row in _validate_grid(grid)]


def _validate_grid(grid: Sequence[Sequence[int]]) -> Grid:
    pp.grid_to_compact(grid)
    return [list(map(int, row)) for row in grid]


def apply_d4(grid: Sequence[Sequence[int]], op: str) -> Grid:
    """Apply one of the 8 D4 dihedral symmetries to a rectangular 2D integer grid."""
    g = _validate_grid(grid)
    h, w = len(g), len(g[0])
    if op == "id":
        return g
    if op == "rot90":
        return [[g[h - 1 - r][c] for r in range(h)] for c in range(w)]
    if op == "rot180":
        return [row[::-1] for row in g[::-1]]
    if op == "rot270":
        return [[g[r][w - 1 - c] for r in range(h)] for c in range(w)]
    if op == "flip_h":
        return [row[::-1] for row in g]
    if op == "flip_v":
        return g[::-1]
    if op == "transpose":
        return [[g[r][c] for r in range(h)] for c in range(w)]
    if op == "anti_transpose":
        return [[g[h - 1 - r][w - 1 - c] for r in range(h)] for c in range(w)]
    raise ValueError(f"Unknown D4 symmetry op: {op!r}")


def invert_d4(grid: Sequence[Sequence[int]], op: str) -> Grid:
    """Apply the exact inverse D4 symmetry back to canonical coordinates."""
    if op not in D4_INVERSE:
        raise ValueError(f"Unknown D4 symmetry op: {op!r}")
    return apply_d4(grid, D4_INVERSE[op])


def _clean_text(text: str) -> str:
    s = (text or "").strip()
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1].strip()
    if "<think>" in s:
        return ""
    if s.startswith("答案："):
        s = s[3:].strip()
    elif s.startswith("答案:"):
        s = s[3:].strip()
    return s


def _build_transformed_arc_prompt(pairs: TrainPairs, test_input: Grid, op: str) -> str:
    blocks: list[str] = []
    for idx, (inp, out) in enumerate(pairs):
        t_inp = pp.grid_to_compact(apply_d4(inp, op))
        t_out = pp.grid_to_compact(apply_d4(out, op))
        blocks.append(f"--Example {idx}--\nINPUT:\n{t_inp}\nOUTPUT:\n{t_out}")
    t_test = pp.grid_to_compact(apply_d4(test_input, op))
    blocks.append(f"--Test Input--\n{t_test}")
    body = "\n".join(blocks) + "\n仅输出测试输入对应的紧凑数字网格。"
    return f"{pp.PREFIXES['arc_grid']}\n{body}\n{pp.ANSWER_TRIGGER}"


def _d4_grid_shape(pairs: TrainPairs, test_input: Grid, op: str) -> tuple[int, int] | None:
    t_pairs = [(apply_d4(x, op), apply_d4(y, op)) for x, y in pairs]
    t_test = apply_d4(test_input, op)
    shape = lambda g: (len(g), len(g[0]))
    outputs = {shape(y) for _, y in t_pairs}
    if all(shape(x) == shape(y) for x, y in t_pairs):
        return shape(t_test)
    if len(outputs) == 1:
        return next(iter(outputs))
    return None


def _d4_request(pairs: TrainPairs, test_input: Grid, op: str) -> GenerationRequest:
    prompt = _build_transformed_arc_prompt(pairs, test_input, op)
    shape = _d4_grid_shape(pairs, test_input, op)
    if shape is None:
        return GenerationRequest(prompt, max_tokens=256)
    h, w = shape
    regex = rf"[0-9]{{{w}}}(?:\n[0-9]{{{w}}}){{{h - 1}}}"
    return GenerationRequest(prompt, max_tokens=min(1024, h * w + h + 16), regex=regex)


class ArcProgramSearch:
    """Bounded k-candidate program search with sandbox verification & consensus clustering."""

    def __init__(
        self,
        *,
        k: int = 3,
        program_timeout_s: float = 1.5,
        min_budget_ms: float = 50.0,
        d4_max_ops: int = 8,
        enable_cpu_solver: bool = False,
        enable_feedback_repair: bool = False,
        cpu_budget_ms: float = 50.0,
    ) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        if d4_max_ops not in (2, 4, 8):
            raise ValueError("d4_max_ops must be one of 2, 4, 8")
        self.k = int(k)
        self.program_timeout_s = float(program_timeout_s)
        self.min_budget_ms = float(min_budget_ms)
        self.d4_max_ops = int(d4_max_ops)
        self.enable_cpu_solver = bool(enable_cpu_solver)
        self.enable_feedback_repair = bool(enable_feedback_repair)
        self.cpu_budget_ms = float(cpu_budget_ms)

    @staticmethod
    def _score_near_miss(res: dict[str, Any], total_pairs: int) -> tuple[float, bool, bool, bool]:
        """Compute S = 0.6 * P_exact + 0.2 * P_shape + 0.2 * P_fg and repair trigger flags."""
        pairs_diag = res.get("pairs") or []
        passed = int(res.get("passed", 0))
        denom = max(1, total_pairs)
        p_exact = passed / denom
        if pairs_diag:
            shape_matches = sum(1 for p in pairs_diag if p.get("shape_match"))
            p_shape = shape_matches / len(pairs_diag)
            p_fg = sum(float(p.get("fg_accuracy", 0.0) or 0.0) for p in pairs_diag) / len(pairs_diag)
            all_shapes_match = (shape_matches == len(pairs_diag))
            explicit_type_err = any(
                any(tag in str(p.get("error") or "") for tag in ("IndexError", "ValueError", "TypeError"))
                for p in pairs_diag
            )
        else:
            p_shape = 0.0
            p_fg = 0.0
            all_shapes_match = False
            err_str = str(res.get("error") or "")
            explicit_type_err = any(tag in err_str for tag in ("IndexError", "ValueError", "TypeError"))
        score = 0.6 * p_exact + 0.2 * p_shape + 0.2 * p_fg
        should_repair = (passed >= 1) or (all_shapes_match and p_fg >= 0.50) or explicit_type_err
        return score, should_repair, all_shapes_match, explicit_type_err

    @staticmethod
    def _build_train_feedback(res: dict[str, Any]) -> str:
        """Build concise train-pair-only error summary (never references test output)."""
        lines: list[str] = []
        for p in (res.get("pairs") or [])[:4]:
            idx = p.get("index", 0)
            if p.get("exact_match"):
                lines.append(f"Example {idx}: PASS")
                continue
            parts = [f"Example {idx}: FAIL"]
            if not p.get("shape_match"):
                parts.append(f"shape expected={p.get('expected_shape')} actual={p.get('actual_shape')}")
            fg = p.get("fg_accuracy")
            if isinstance(fg, (int, float)):
                parts.append(f"fg_acc={fg:.2f}")
            cdiff = p.get("color_diff")
            if isinstance(cdiff, dict) and cdiff:
                parts.append(f"color_diff={cdiff}")
            err = p.get("error")
            if err:
                parts.append(f"error={str(err)[:120]}")
            lines.append(", ".join(parts))
        return "\n".join(lines) if lines else str(res.get("error") or "failed on train examples")

    async def _search_with_feedback_repair(
        self,
        session: QuestionSession,
        sandbox: Any,
        pairs: TrainPairs,
        test_input: Grid,
        base_prompt: str,
        gen_id: str,
    ) -> Candidate | None:
        total_pairs = len(pairs)
        temps = (0.0, 0.20, 0.40, 0.60)
        hints = (
            "",
            "\n注意颜色映射与几何对称，仅输出完整 transform(grid) 函数。",
            "\n请简洁编写无副作用的 transform(grid) 函数，仅输出代码。",
            "\n仔细检查输出尺寸与边界索引，仅输出完整 transform(grid) 函数。",
        )
        reqs = [
            GenerationRequest(base_prompt + hints[i], max_tokens=256, temperature=temps[i])
            for i in range(4)
        ]
        timeout_s = _remaining_s(session)
        try:
            from harness import v9
            if v9.enabled("ARC_STAGGER"):
                from dataclasses import replace
                async def dispatch(i):
                    if i:
                        await asyncio.sleep(min(.12, timeout_s*.08))
                    if session.is_current(gen_id) and _remaining_s(session) > .05:
                        return await session.call_generate(reqs[i] if i else replace(reqs[i], max_tokens=128))
                batch = asyncio.gather(*(dispatch(i) for i in range(len(reqs))))
            else:
                batch = session.call_generate_many(reqs, timeout_s=timeout_s * (.8 if hybrid.pressured(session) else 1.))
            raw_results = await asyncio.wait_for(
                batch,
                timeout=timeout_s,
            )
        except asyncio.TimeoutError:
            return None

        diagnostics: list[dict[str, Any]] = []
        clusters: dict[str, dict[str, Any]] = {}
        near_misses: list[tuple[float, bool, str, dict[str, Any]]] = []

        seen_programs=set()
        async def _eval_prog(prog: str) -> dict[str, Any]:
            if duplicate_program(prog,seen_programs):
                return {"status":"duplicate"}
            per_prog_timeout = min(self.program_timeout_s, _remaining_s(session))
            if per_prog_timeout <= 0:
                return {"status": "timeout"}
            return await asyncio.to_thread(
                sandbox.eval_arc_program_detailed, prog, pairs, test_input, per_prog_timeout
            )

        for idx, res_obj in enumerate(raw_results):
            if not session.is_current(gen_id) or _remaining_s(session) <= 0:
                break
            if res_obj is None:
                diagnostics.append({"idx": idx, "round": 1, "status": "empty_or_error", "passed": 0, "total": total_pairs})
                continue
            prog = pp.strip_markdown_fences(_clean_text(res_obj.text))
            violation = check_ast_compliance(prog) if prog else "Empty program"
            if violation:
                diagnostics.append({"idx": idx, "round": 1, "status": "rejected", "error": violation, "passed": 0, "total": total_pairs})
                continue

            ev = await _eval_prog(prog)
            passed = int(ev.get("passed", 0))
            status = str(ev.get("status", "failed"))
            score, should_repair, _, _ = self._score_near_miss(ev, total_pairs)
            diagnostics.append(
                {
                    "idx": idx,
                    "round": 1,
                    "status": status,
                    "passed": passed,
                    "total": total_pairs,
                    "score": round(score, 4),
                    "should_repair": should_repair,
                }
            )
            if status == "done" and passed == total_pairs:
                try:
                    out_grid = _validate_grid(ev["test_output"])
                    key = pp.grid_to_official_json(out_grid)
                    entry = clusters.setdefault(key, {"count": 0, "programs": []})
                    entry["count"] += 1
                    entry["programs"].append(idx)
                except (KeyError, ValueError, TypeError):
                    diagnostics[-1]["status"] = "invalid_output_grid"
            else:
                near_misses.append((score, should_repair, prog, ev))

        if clusters:
            best_key, best_entry = max(clusters.items(), key=lambda kv: (kv[1]["count"], -kv[1]["programs"][0]))
            total_passing = sum(v["count"] for v in clusters.values())
            confidence = min(0.99, 0.90 + 0.06 * (best_entry["count"] / max(1, total_passing)))
            return Candidate(
                answer=best_key,
                confidence=confidence,
                valid=True,
                source="arc_program_search",
                completed_at=time.monotonic(),
                meta={
                    "round": 1,
                    "repaired": False,
                    "cluster_votes": best_entry["count"],
                    "cluster_total_passing": total_passing,
                    "clusters": {k: v["count"] for k, v in clusters.items()},
                    "diagnostics": diagnostics,
                },
            )

        # Conditional K=2 targeted repair on top near-miss (train-only feedback).
        if not near_misses or _remaining_s(session) <= 0.6:
            return None
        near_misses.sort(key=lambda item: item[0], reverse=True)
        top_score, trigger_repair, top_prog, top_ev = near_misses[0]
        if not trigger_repair:
            return None

        feedback = self._build_train_feedback(top_ev)
        repair_prompt = (
            f"{base_prompt}\n\n"
            f"此前候选代码：\n```python\n{top_prog}\n```\n"
            f"训练样例执行反馈：\n{feedback}\n"
            "请修复上述错误，输出完整的 transform(grid) 函数，不要解释。\n"
            f"{pp.ANSWER_TRIGGER}"
        )
        repair_reqs = [
            GenerationRequest(repair_prompt, max_tokens=256, temperature=0.15),
            GenerationRequest(repair_prompt, max_tokens=256, temperature=0.35),
        ]
        rem_s = _remaining_s(session)
        try:
            repair_results = await asyncio.wait_for(
                session.call_generate_many(repair_reqs, timeout_s=rem_s),
                timeout=rem_s,
            )
        except asyncio.TimeoutError:
            return None

        for r_idx, r_obj in enumerate(repair_results):
            if not session.is_current(gen_id) or _remaining_s(session) <= 0:
                break
            if r_obj is None:
                continue
            r_prog = pp.strip_markdown_fences(_clean_text(r_obj.text))
            violation = check_ast_compliance(r_prog) if r_prog else "Empty program"
            if violation:
                diagnostics.append({"idx": r_idx, "round": 2, "status": "rejected", "error": violation, "passed": 0, "total": total_pairs})
                continue
            ev = await _eval_prog(r_prog)
            passed = int(ev.get("passed", 0))
            status = str(ev.get("status", "failed"))
            diagnostics.append({"idx": r_idx, "round": 2, "status": status, "passed": passed, "total": total_pairs})
            if status == "done" and passed == total_pairs:
                try:
                    out_grid = _validate_grid(ev["test_output"])
                    key = pp.grid_to_official_json(out_grid)
                    entry = clusters.setdefault(key, {"count": 0, "programs": []})
                    entry["count"] += 1
                    entry["programs"].append(r_idx)
                except (KeyError, ValueError, TypeError):
                    diagnostics[-1]["status"] = "invalid_output_grid"

        if not clusters:
            return None
        best_key, best_entry = max(clusters.items(), key=lambda kv: (kv[1]["count"], -kv[1]["programs"][0]))
        return Candidate(
            answer=best_key,
            confidence=0.95,
            valid=True,
            source="arc_program_search_repair",
            completed_at=time.monotonic(),
            meta={
                "round": 2,
                "repaired": True,
                "seed_score": round(top_score, 4),
                "cluster_votes": best_entry["count"],
                "cluster_total_passing": sum(v["count"] for v in clusters.values()),
                "clusters": {k: v["count"] for k, v in clusters.items()},
                "diagnostics": diagnostics,
            },
        )

    async def search_programs(
        self,
        session: QuestionSession,
        pairs: TrainPairs,
        test_input: Grid,
    ) -> Candidate | None:
        """Generate up to k candidate transform(grid) programs and cluster passing test outputs."""
        if not pairs:
            return None
        budget_ms = _remaining_s(session) * 1000
        if budget_ms < self.min_budget_ms:
            return None

        # Tier 0: the optional relations share the same 180 ms rule budget.
        if self.enable_cpu_solver:
            cpu_budget = min(self.cpu_budget_ms, budget_ms)
            solver = solve_arc_cpu
            if os.getenv("V7_ARC_EXTRA") == "1":
                if os.getenv("V81_RELATION")=="1":
                    from harness.arc_consistency import solve_arc_cpu as solver
                elif os.getenv("V74_OBJECTS")=="1":
                    from harness.arc_objects import solve_arc_cpu as solver
                else:
                    from harness.arc_relations import solve_arc_cpu as solver
                cpu_budget = min(180, budget_ms)
            elif os.getenv("V6_ARC_RULES") == "2":
                from harness.arc_more import solve_arc_cpu as solver
                cpu_budget = min(180, budget_ms)
            elif os.getenv("V6_ARC_RULES") == "1":
                from harness.arc_v6 import solve_arc_cpu as solver
                cpu_budget = min(180, budget_ms)
            cpu_res = None
            turbo = v9.trial("ARC_DSL_TURBO")
            if turbo:
                from harness.arc_turbo import solve_arc_cpu as turbo_solver
                end = time.monotonic() + min(180, budget_ms) / 1000
                cpu_res = await asyncio.to_thread(turbo_solver, pairs, test_input, budget_ms=min(135, budget_ms))
                cpu_budget = max(0, int(1000 * (end - time.monotonic())))
                if cpu_res:
                    solver = turbo_solver
            if cpu_res is None and on("ARC_DSL_V2") and (not turbo or cpu_budget):
                from harness.arc_dsl_v8 import solve_arc_cpu as v8_solver
                cpu_budget=cpu_budget if turbo else min(180,budget_ms)
                started_cpu=time.monotonic()
                cpu_res=await asyncio.to_thread(v8_solver,pairs,test_input,budget_ms=min(100,cpu_budget))
                cpu_budget=max(0,min(cpu_budget,180)-int(1000*(time.monotonic()-started_cpu)))
                if cpu_res:
                    solver = v8_solver
            if cpu_res is None and cpu_budget:
                cpu_res = await asyncio.to_thread(solver, pairs, test_input, budget_ms=cpu_budget)
            audit.emit("arc_rules", engine=solver.__module__, limit_ms=cpu_budget,
                       rule=cpu_res.get("rule") if cpu_res else None)
            if cpu_res is not None:
                try:
                    out_grid = _validate_grid(cpu_res["output"])
                    official = pp.grid_to_official_json(out_grid)
                    return Candidate(
                        answer=official,
                        confidence=0.96,
                        valid=True,
                        source="arc_cpu_solver",
                        completed_at=time.monotonic(),
                        meta=dict(cpu_res),
                    )
                except (KeyError, ValueError, TypeError):
                    pass

        sandbox = getattr(session.solver, "sandbox", None)
        if sandbox is None:
            return None
        if _remaining_s(session) * 1000 < self.min_budget_ms:
            return None

        if v9.trial("ARC_COLOR_TTA") and _remaining_s(session) <= 6.8:
            return None  # Reserve the bounded search window for grid votes.
        raw_prompt = session.state.get("prompt", "")
        base_prompt = pp.build_arc_program_prompt(raw_prompt)
        gen_id = session.generation_id

        if self.enable_feedback_repair and hasattr(sandbox, "eval_arc_program_detailed"):
            return await self._search_with_feedback_repair(
                session, sandbox, pairs, test_input, base_prompt, gen_id
            )

        hints = (
            "",
            "\n注意颜色映射与几何对称，仅输出完整 transform(grid) 函数。",
            "\n请简洁编写无副作用的 transform(grid) 函数，仅输出代码。",
        )

        total_pairs = len(pairs)
        diagnostics = [
            {"idx": i, "status": "cancelled", "passed": 0, "total": total_pairs}
            for i in range(min(self.k, len(hints)))
        ]
        answers: dict[int, str] = {}

        seen_programs=set()
        async def _check_one(idx: int) -> None:
            diag = diagnostics[idx]
            if not session.is_current(gen_id) or _remaining_s(session) <= 0:
                return
            if stagger and idx:
                await asyncio.sleep(min(.12, max(0., _remaining_s(session)*.08)))
                if answers or not session.is_current(gen_id) or _remaining_s(session) <= .05:
                    return
            req = GenerationRequest(base_prompt + hints[idx], max_tokens=128 if stagger and not idx else 256)
            res = await session.call_generate(req)
            if not session.is_current(gen_id):
                return
            prog = pp.strip_markdown_fences(_clean_text(res.text)) if res else ""
            if not prog:
                diag["status"] = "empty_or_error"
                return
            if duplicate_program(prog,seen_programs):
                diag["status"]="duplicate"
                return
            violation = check_ast_compliance(prog)
            if violation:
                diag.update(status="rejected", error=violation)
                return

            timeout = min(self.program_timeout_s, _remaining_s(session))
            if timeout <= 0:
                return
            checked = await asyncio.to_thread(sandbox.run_arc_program, prog, pairs, test_input, timeout)
            diag.update(status=checked.get("status", "failed"), passed=int(checked.get("passed", 0)),
                        first_failure=checked.get("first_failure"), error=checked.get("error"))
            if diag["status"] != "done" or diag["passed"] != total_pairs:
                return
            try:
                answers[idx] = pp.grid_to_official_json(_validate_grid(checked["test_output"]))
            except (KeyError, ValueError, TypeError):
                diag["status"] = "invalid_output_grid"

        # Verify each result immediately. Leave time for backend cancellation and
        # collect nearby votes without keeping a passing answer behind a slow sibling.
        stagger = v9.enabled("ARC_STAGGER")
        tasks = [asyncio.create_task(_check_one(i)) for i in range(len(diagnostics))]
        pending = set(tasks)
        try:
            while pending and session.is_current(gen_id):
                remaining = _remaining_s(session) - 0.03
                if remaining <= 0:
                    break
                if answers:
                    _, pending = await asyncio.wait(pending, timeout=min(remaining, 0.05))
                    break
                done, pending = await asyncio.wait(pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    break
        finally:
            for task in pending:
                task.cancel()
            results = await asyncio.gather(*tasks, return_exceptions=True)
        for diag, result in zip(diagnostics, results):
            if isinstance(result, Exception):
                diag.update(status="error", error=type(result).__name__)
        audit.emit("arc_programs", statuses=[d["status"] for d in diagnostics], passing=len(answers))
        if not answers or not session.is_current(gen_id):
            return None

        # All answers passed every example. Preserve prompt order on tied counts.
        clusters = Counter(answers[i] for i in sorted(answers))
        best_key, votes = clusters.most_common(1)[0]
        vote_share = votes / len(answers)
        confidence = min(0.99, 0.88 + 0.08 * vote_share + 0.03 * (votes - 1) / max(1, self.k - 1))
        return Candidate(
            answer=best_key,
            confidence=confidence,
            valid=True,
            source="arc_program_search",
            completed_at=time.monotonic(),
            meta={
                "cluster_votes": votes,
                "cluster_total_passing": len(answers),
                "clusters": dict(clusters),
                "diagnostics": diagnostics,
            },
        )

    async def _batch_views(self, session, pairs, test_input, gen_id):
        slots = asyncio.Semaphore(min(2 if hybrid.pressured(session) else 4, session.max_inflight))
        attempted = []
        seen = set()
        completed = {}

        views = list(_BATCH_OPS[:self.d4_max_ops])
        cross = v9.trial("ARC_CROSS_BUDGET")
        if cross:
            views = [f"{op}:{shift}:{expert}"
                     for op, shift in zip(_BATCH_OPS, (0, 1, 4, 0, 7, 2, 5, 8))
                     for expert in ("arc-v9", "B")]
        elif v9.trial("ARC_COLOR_TTA"):
            views.extend(f"{op}:{shift}" for op, shift in zip(_BATCH_OPS, (1, 4, 7, 2, 5, 8)))

        async def one(key):
            op, _, suffix = key.partition(":")
            suffix, _, expert = suffix.partition(":")
            shift = int(suffix or 0)
            async with slots:
                if not session.is_current(gen_id) or _remaining_s(session) * 1000 < self.min_budget_ms:
                    return
                if shift:
                    examples = [(recolor(x, shift), recolor(y, shift)) for x, y in pairs]
                    req = _d4_request(examples, recolor(test_input, shift), op)
                else:
                    req = _d4_request(pairs, test_input, op)
                # Symmetric examples can produce the same greedy request in several views.
                identity = (expert, req.prompt)
                if identity in seen or _remaining_s(session) <= 0.03:
                    return
                seen.add(identity)
                attempted.append(key)
                with expert_scope(expert or None):
                    res = await session.call_generate(req)
                if res is None or not session.is_current(gen_id) or _remaining_s(session) <= 0:
                    return
                completed[key] = None
                try:
                    text = _clean_text(res.text)
                    if req.regex and not re.fullmatch(req.regex, text):
                        return
                    grid = pp.compact_to_grid(text)
                    if shift:
                        grid = recolor(grid, -shift)
                    completed[key] = pp.grid_to_official_json(invert_d4(grid, op))
                except (ValueError, TypeError):
                    pass

        tasks = [asyncio.create_task(one(op)) for op in views]
        try:
            await asyncio.wait(tasks, timeout=max(0, _remaining_s(session) - 0.03))
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            results = await asyncio.gather(*tasks, return_exceptions=True)
        # Tie order must not depend on network completion order.
        votes = Counter(completed[op] for op in views if completed.get(op))
        if cross and votes:
            votes = shape_votes(pairs, test_input, votes)
        stage = max(n for n in (0, 2, 4, 8) if n <= len(completed))
        audit.emit("arc_batch", attempted=attempted, completed=len(completed),
                   cancelled=sum(task.cancelled() for task in tasks),
                   errors=sum(isinstance(r, Exception) for r in results))
        return votes, attempted, stage

    async def _serial_views(self, session, pairs, test_input, gen_id):
        votes: Counter[str] = Counter()
        ops_attempted: list[str] = []
        stage_completed = 0

        for op in D4_OPS[:self.d4_max_ops]:
            if not session.is_current(gen_id) or _remaining_s(session) * 1000 < self.min_budget_ms:
                break
            req = _d4_request(pairs, test_input, op)
            remaining = _remaining_s(session) - 0.03
            if remaining <= 0:
                break
            ops_attempted.append(op)
            try:
                res = await asyncio.wait_for(session.call_generate(req), timeout=remaining)
            except asyncio.TimeoutError:
                break
            if res is None or not session.is_current(gen_id):
                break
            if len(ops_attempted) in (2, 4, 8):
                stage_completed = len(ops_attempted)
            try:
                pred_grid = pp.compact_to_grid(_clean_text(res.text))
                canonical = invert_d4(pred_grid, op)
                votes[pp.grid_to_official_json(canonical)] += 1
            except (ValueError, TypeError):
                continue
        return votes, ops_attempted, stage_completed

    async def vote_d4(
        self,
        session: QuestionSession,
        pairs: TrainPairs,
        test_input: Grid,
    ) -> Candidate | None:
        """Progressive 2 -> 4 -> 8 D4 transduction voting bounded by remaining monotonic time."""
        if not pairs:
            return None
        gen_id = session.generation_id
        batch = os.getenv("V7_ARC_BATCH") == "1" or v9.trial("ARC_COLOR_TTA") or v9.trial("ARC_CROSS_BUDGET")
        collect = self._batch_views if batch else self._serial_views
        votes, ops_attempted, stage_completed = await collect(session, pairs, test_input, gen_id)
        if not votes or not session.is_current(gen_id):
            return None

        best_key, best_count = votes.most_common(1)[0]
        total_votes = sum(votes.values())
        prior = session.best_candidate()
        weak = best_count < 2 or (batch and sum(n == best_count for n in votes.values()) > 1)
        resolved=False
        if on("ARC_DSL_V2") and sum(n==best_count for n in votes.values())>1:
            from harness.arc_dsl_v8 import invariant_choice
            selected=invariant_choice(pairs,test_input,votes)
            if not selected:return None
            best_key,weak,resolved=selected,False,True
        keep_prior = weak and prior is not None and prior.valid
        audit.emit("arc_d4", attempts=len(ops_attempted), valid_votes=total_votes,
                   winner_votes=best_count, keep_prior=keep_prior)
        if keep_prior:
            return None
        alternate=None
        if os.getenv('V71_ARC_CHECK')=='1' and not weak and not resolved:
            from harness.exact_check import public_colors
            from harness.visual_recheck import note
            alternate=public_colors(pairs,votes)
            note(session,'arc_public_check',changed=bool(alternate),winner_votes=best_count,
                 new_votes=votes.get(alternate,0),valid_votes=total_votes)
            if alternate is not None:
                best_key=alternate
                best_count=votes[best_key]
        confidence = 0.55 if weak else min(0.89, 0.55 + 0.30 * (best_count / total_votes))
        if alternate is not None:confidence=max(.61,confidence)
        return Candidate(
            answer=best_key,
            confidence=confidence,
            valid=True,
            source=f"arc_d4_vote_{stage_completed or len(ops_attempted)}",
            completed_at=time.monotonic(),
            meta={
                "stage_completed": stage_completed,
                "ops_attempted": ops_attempted,
                "valid_votes": total_votes,
                "vote_counts": dict(votes),
                "public_constraint_changed": alternate is not None,
            },
        )

from harness.v8 import on

def duplicate_program(source, seen):
    import ast
    from harness import v9
    if not (on("ARC_DSL_V2") or v9.enabled("ARC_STAGGER")):return False
    try:key=ast.dump(ast.parse(source))
    except (SyntaxError,ValueError,RecursionError):return False
    if key in seen:return True
    seen.add(key)
    return False



def shape_votes(pairs, test, votes):
    def size(grid):
        return len(grid), len(grid[0])

    if all(size(x) == size(y) for x, y in pairs):
        return Counter({k: n for k, n in votes.items() if size(json.loads(k)) == size(test)})
    shapes = {k: size(json.loads(k)) for k in votes}
    counts = Counter()
    for k, n in votes.items():
        counts[shapes[k]] += n
    # Prefer the demonstrated fixed shape, otherwise the modal predicted shape.
    targets = {size(y) for _, y in pairs}
    if len(targets) > 1:
        targets = {s for s in counts if counts[s] == max(counts.values())}
    return Counter({k: n * (1.25 if shapes[k] in targets else 1) for k, n in votes.items()})
