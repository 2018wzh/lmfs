"""ARC Program Search and Progressive D4 (2->4->8) Transduction Voting engine."""

from __future__ import annotations
from harness import v10
import asyncio
import re
import time
from collections import Counter
from contextvars import ContextVar
from typing import Sequence
from contracts import prompt_protocol as pp
from harness import trace_log as audit, hybrid_decision as hybrid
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
D4_STAGES: tuple[tuple[str, ...], ...] = (
    ("id", "flip_h"),
    ("rot180", "flip_v"),
    ("rot90", "rot270", "transpose", "anti_transpose"),
)
_BATCH_OPS = ("rot90", "flip_h", "rot180", "transpose", "rot270", "flip_v", "anti_transpose", "id")


def deep_views(session):
    if not v10.active(session) or getattr(session, "arc_train_matched", False):
        return 0
    ms = session.safe_remaining_ms()
    return 16 if ms >= 5500 else 12 if ms >= 3500 else 0


def recolor(grid, shift):
    """Cycle the nine foreground labels. Negating shift inverts the view."""
    return [[1 + (c - 1 + shift) % 9 if c else 0 for c in row] for row in _validate_grid(grid)]


def _validate_grid(grid: Sequence[Sequence[int]]) -> Grid:
    pp.grid_to_compact(grid)
    return [list(map(int, row)) for row in grid]


def apply_d4(grid: Sequence[Sequence[int]], op: str) -> Grid:
    """Apply one of the 8 D4 dihedral symmetries to a rectangular 2D integer grid."""
    g = _validate_grid(grid)
    h, w = (len(g), len(g[0]))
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
    if all((shape(x) == shape(y) for x, y in t_pairs)):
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
    regex = f"[0-9]{{{w}}}(?:\\n[0-9]{{{w}}}){{{h - 1}}}"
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
    ) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        if d4_max_ops not in (2, 4, 8):
            raise ValueError("d4_max_ops must be one of 2, 4, 8")
        self.k = int(k)
        self.program_timeout_s = float(program_timeout_s)
        self.min_budget_ms = float(min_budget_ms)
        self.d4_max_ops = int(d4_max_ops)

    async def search_programs(
        self, session: QuestionSession, pairs: TrainPairs, test_input: Grid
    ) -> Candidate | None:
        """Generate up to k candidate transform(grid) programs and cluster passing test outputs."""
        session.arc_train_matched = False
        if not pairs:
            return None
        budget_ms = _remaining_s(session) * 1000
        if budget_ms < self.min_budget_ms:
            return None
        sandbox = getattr(session.solver, "sandbox", None)
        if sandbox is None:
            return None
        if _remaining_s(session) * 1000 < self.min_budget_ms:
            return None
        if session.opponent_active:
            return None
        raw_prompt = session.state.get("prompt", "")
        base_prompt = v10.program_prompt(raw_prompt)
        gen_id = session.generation_id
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

        async def _check_one(idx: int) -> None:
            diag = diagnostics[idx]
            if not session.is_current(gen_id) or _remaining_s(session) <= 0:
                return
            req = GenerationRequest(base_prompt + hints[idx], max_tokens=256)
            res = await session.call_generate(req)
            if not session.is_current(gen_id):
                return
            prog = v10.program(_clean_text(res.text)) if res else ""
            if not prog:
                diag["status"] = "empty_or_error"
                return
            violation = check_ast_compliance(prog)
            if violation:
                diag.update(status="rejected", error=violation)
                return
            timeout = min(self.program_timeout_s, _remaining_s(session))
            if timeout <= 0:
                return
            evaluate = sandbox.run_arc_program
            checked = await asyncio.to_thread(evaluate, prog, pairs, test_input, timeout)
            diag.update(
                status=checked.get("status", "failed"),
                passed=int(checked.get("passed", 0)),
                first_failure=checked.get("first_failure"),
                error=checked.get("error"),
            )
            if diag["passed"] == total_pairs:
                session.arc_train_matched = True
            if diag["status"] != "done" or diag["passed"] != total_pairs:
                return
            try:
                answers[idx] = pp.grid_to_official_json(_validate_grid(checked["test_output"]))
            except (KeyError, ValueError, TypeError):
                diag["status"] = "invalid_output_grid"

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
                done, pending = await asyncio.wait(
                    pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
                )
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
        clusters = Counter((answers[i] for i in sorted(answers)))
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
        views = list(_BATCH_OPS[: self.d4_max_ops])
        count = deep_views(session)
        if count:
            views = list(_BATCH_OPS) + [f"{op}:{i + 1}" for i, op in enumerate(_BATCH_OPS[: count - 8])]
        else:
            views.extend((f"{op}:{shift}" for op, shift in zip(_BATCH_OPS, (1, 4, 7, 2, 5, 8))))

        async def one(key):
            op, _, suffix = key.partition(":")
            shift = int(suffix or 0)
            async with slots:
                if count and (not v10.active(session) or _remaining_s(session) < 0.15):
                    return
                if not session.is_current(gen_id) or _remaining_s(session) * 1000 < self.min_budget_ms:
                    return
                if shift:
                    examples = [(recolor(x, shift), recolor(y, shift)) for x, y in pairs]
                    req = _d4_request(examples, recolor(test_input, shift), op)
                else:
                    req = _d4_request(pairs, test_input, op)
                if req.prompt in seen or _remaining_s(session) <= 0.03:
                    return
                seen.add(req.prompt)
                attempted.append(key)
                res = await session.call_generate(req)
                if res is None or not session.is_current(gen_id) or _remaining_s(session) <= 0:
                    return
                completed[key] = None
                try:
                    text = _clean_text(res.text)
                    if req.regex and (not re.fullmatch(req.regex, text)):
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
        votes = Counter((completed[op] for op in views if completed.get(op)))
        stage = max((n for n in (0, 2, 4, 8, 12, 16) if n <= len(completed)))
        audit.emit(
            "arc_batch",
            attempted=attempted,
            completed=len(completed),
            cancelled=sum((task.cancelled() for task in tasks)),
            errors=sum((isinstance(r, Exception) for r in results)),
        )
        return (votes, attempted, stage)

    async def vote_d4(
        self, session: QuestionSession, pairs: TrainPairs, test_input: Grid
    ) -> Candidate | None:
        """Progressive 2 -> 4 -> 8 D4 transduction voting bounded by remaining monotonic time."""
        if not pairs:
            return None
        gen_id = session.generation_id
        if session.opponent_active:
            return None
        collect = self._batch_views
        votes, ops_attempted, stage_completed = await collect(session, pairs, test_input, gen_id)
        if not votes or not session.is_current(gen_id):
            return None
        best_key, best_count = votes.most_common(1)[0]
        total_votes = sum(votes.values())
        prior = session.best_candidate()
        weak = best_count < 2 or sum((n == best_count for n in votes.values())) > 1
        keep_prior = weak and prior is not None and prior.valid
        audit.emit(
            "arc_d4",
            attempts=len(ops_attempted),
            valid_votes=total_votes,
            winner_votes=best_count,
            keep_prior=keep_prior,
        )
        if keep_prior:
            return None
        confidence = 0.55 if weak else min(0.89, 0.55 + 0.3 * (best_count / total_votes))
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
