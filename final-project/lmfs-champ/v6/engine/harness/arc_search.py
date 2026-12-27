"""ARC Program Search and Progressive D4 (2->4->8) Transduction Voting engine."""
from __future__ import annotations

import asyncio
import time
from collections import Counter
from typing import Any, Sequence

from contracts import prompt_protocol as pp
import os
from harness.arc_cpu_solver import solve_arc_cpu
from harness.sandbox import check_ast_compliance
from harness.session import Candidate, QuestionSession
from serving.backend import GenerationRequest

Grid = list[list[int]]
TrainPairs = list[tuple[Grid, Grid]]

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
        timeout_s = max(0.05, session.safe_remaining_ms() / 1000.0)
        try:
            raw_results = await asyncio.wait_for(
                session.call_generate_many(reqs, timeout_s=timeout_s),
                timeout=timeout_s,
            )
        except (asyncio.TimeoutError, asyncio.CancelledError):
            return None

        diagnostics: list[dict[str, Any]] = []
        clusters: dict[str, dict[str, Any]] = {}
        near_misses: list[tuple[float, bool, str, dict[str, Any]]] = []

        async def _eval_prog(prog: str) -> dict[str, Any]:
            per_prog_timeout = max(0.05, min(self.program_timeout_s, session.safe_remaining_ms() / 1000.0))
            return await asyncio.to_thread(
                sandbox.eval_arc_program_detailed, prog, pairs, test_input, per_prog_timeout
            )

        for idx, res_obj in enumerate(raw_results):
            if not session.is_current(gen_id) or session.safe_remaining_ms() <= 0:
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
        if not near_misses or (session.safe_remaining_ms() / 1000.0) <= 0.6:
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
        rem_s = max(0.05, session.safe_remaining_ms() / 1000.0)
        try:
            repair_results = await asyncio.wait_for(
                session.call_generate_many(repair_reqs, timeout_s=rem_s),
                timeout=rem_s,
            )
        except (asyncio.TimeoutError, asyncio.CancelledError):
            return None

        for r_idx, r_obj in enumerate(repair_results):
            if not session.is_current(gen_id) or session.safe_remaining_ms() <= 0:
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
        budget_ms = session.safe_remaining_ms()
        if budget_ms < self.min_budget_ms:
            return None

        # Tier 0: deterministic pure-Python CPU rule enumerator (<50ms).
        if self.enable_cpu_solver:
            cpu_budget = min(self.cpu_budget_ms, budget_ms)
            solver = solve_arc_cpu
            if os.getenv("V6_ARC_RULES") == "3":
                from harness.arc_relations import solve_arc_cpu as solver
                cpu_budget = min(180, budget_ms)
            elif os.getenv("V6_ARC_RULES") == "2":
                from harness.arc_more import solve_arc_cpu as solver
                cpu_budget = min(180, budget_ms)
            elif os.getenv("V6_ARC_RULES") == "1":
                from harness.arc_v6 import solve_arc_cpu as solver
                cpu_budget = min(180, budget_ms)
            cpu_res = await asyncio.to_thread(solver, pairs, test_input, budget_ms=cpu_budget)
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
        if session.safe_remaining_ms() < self.min_budget_ms:
            return None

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

        async def _gen_one(idx: int) -> str | None:
            suffix = hints[idx % len(hints)]
            req = GenerationRequest(base_prompt + suffix, max_tokens=256)
            res = await session.call_generate(req)
            if res is None or not session.is_current(gen_id):
                return None
            return pp.strip_markdown_fences(_clean_text(res.text))

        timeout_s = max(0.05, session.safe_remaining_ms() / 1000.0)
        try:
            programs = await asyncio.wait_for(
                asyncio.gather(*(_gen_one(i) for i in range(self.k)), return_exceptions=True),
                timeout=timeout_s,
            )
        except (asyncio.TimeoutError, asyncio.CancelledError):
            return None

        diagnostics: list[dict[str, Any]] = []
        clusters: dict[str, dict[str, Any]] = {}
        total_pairs = len(pairs)

        for idx, prog in enumerate(programs):
            if not session.is_current(gen_id) or session.safe_remaining_ms() <= 0:
                break
            if isinstance(prog, BaseException) or not prog:
                diagnostics.append({"idx": idx, "status": "empty_or_error", "passed": 0, "total": total_pairs})
                continue
            violation = check_ast_compliance(prog)
            if violation:
                diagnostics.append({"idx": idx, "status": "rejected", "error": violation, "passed": 0, "total": total_pairs})
                continue

            per_prog_timeout = max(0.05, min(self.program_timeout_s, session.safe_remaining_ms() / 1000.0))
            res = await asyncio.to_thread(sandbox.run_arc_program, prog, pairs, test_input, per_prog_timeout)
            passed = int(res.get("passed", 0))
            status = str(res.get("status", "failed"))
            diagnostics.append(
                {
                    "idx": idx,
                    "status": status,
                    "passed": passed,
                    "total": total_pairs,
                    "first_failure": res.get("first_failure"),
                    "error": res.get("error"),
                }
            )
            if status != "done" or passed != total_pairs:
                continue
            try:
                out_grid = _validate_grid(res["test_output"])
                key = pp.grid_to_official_json(out_grid)
            except (KeyError, ValueError, TypeError):
                diagnostics[-1]["status"] = "invalid_output_grid"
                continue

            pass_rate = passed / total_pairs
            entry = clusters.setdefault(
                key,
                {"count": 0, "pass_rate_sum": 0.0, "programs": []},
            )
            entry["count"] += 1
            entry["pass_rate_sum"] += pass_rate
            entry["programs"].append(idx)

        if not clusters:
            return None

        best_key, best_entry = max(
            clusters.items(),
            key=lambda kv: (kv[1]["count"], kv[1]["pass_rate_sum"], -kv[1]["programs"][0]),
        )
        vote_share = best_entry["count"] / max(1, sum(v["count"] for v in clusters.values()))
        confidence = min(0.99, 0.88 + 0.08 * vote_share + 0.03 * min(1.0, (best_entry["count"] - 1) / max(1, self.k - 1)))
        return Candidate(
            answer=best_key,
            confidence=confidence,
            valid=True,
            source="arc_program_search",
            completed_at=time.monotonic(),
            meta={
                "cluster_votes": best_entry["count"],
                "cluster_total_passing": sum(v["count"] for v in clusters.values()),
                "clusters": {k: v["count"] for k, v in clusters.items()},
                "diagnostics": diagnostics,
            },
        )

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
        votes: Counter[str] = Counter()
        ops_attempted: list[str] = []
        stage_completed = 0

        for stage in D4_STAGES:
            if len(ops_attempted) >= self.d4_max_ops:
                break
            if not session.is_current(gen_id) or session.safe_remaining_ms() < self.min_budget_ms:
                break
            for op in stage:
                if len(ops_attempted) >= self.d4_max_ops:
                    break
                if not session.is_current(gen_id) or session.safe_remaining_ms() < self.min_budget_ms:
                    break
                ops_attempted.append(op)
                prompt = _build_transformed_arc_prompt(pairs, test_input, op)
                shape = _d4_grid_shape(pairs, test_input, op)
                regex = None
                max_tokens = 256
                if shape is not None:
                    h, w = shape
                    regex = rf"[0-9]{{{w}}}(?:\n[0-9]{{{w}}}){{{h - 1}}}"
                    max_tokens = min(1024, h * w + h + 16)
                req = GenerationRequest(prompt, max_tokens=max_tokens, regex=regex)
                try:
                    res = await asyncio.wait_for(
                        session.call_generate(req),
                        timeout=max(0.02, session.safe_remaining_ms() / 1000.0),
                    )
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    break
                if res is None or not session.is_current(gen_id):
                    break
                try:
                    pred_grid = pp.compact_to_grid(_clean_text(res.text))
                    canonical = invert_d4(pred_grid, op)
                    key = pp.grid_to_official_json(canonical)
                    votes[key] += 1
                except (ValueError, TypeError):
                    continue
            if len(ops_attempted) in (2, 4, 8):
                stage_completed = len(ops_attempted)

        if not votes:
            return None

        best_key, best_count = votes.most_common(1)[0]
        total_votes = sum(votes.values())
        confidence = min(0.89, 0.55 + 0.30 * (best_count / total_votes))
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
            },
        )
