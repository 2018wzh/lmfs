"""Offline test suite for native lmfs.v1 QuestionSession and unified Anytime Solvers."""
from __future__ import annotations

import ast
import asyncio
import math
import sys
import time
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contracts import prompt_protocol as pp
from harness.sandbox import SandboxPool
from harness.session import Candidate, Priority, QuestionSession
from harness.solvers import (
    ArcSolver,
    CastSolver,
    CodeSolver,
    MathSolver,
    create_session_for_question,
)
from serving.backend import ChoiceScores, GenerationResult, SequenceScore, SequenceScores


class FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) for ch in text]


class FakeBackend:
    """Deterministic async backend simulating streaming, HTTP abort hook, score, and latency."""

    def __init__(
        self,
        *,
        responses: dict[str, str] | None = None,
        delays: dict[str, float] | None = None,
        score_probs: list[float] | None = None,
        score_delay_s: float = 0.0,
        stream_started: asyncio.Event | None = None,
    ) -> None:
        self.responses = responses or {}
        self.delays = delays or {}
        self.score_probs = score_probs
        self.score_delay_s = score_delay_s
        self.stream_started = stream_started
        self.tokenizer = FakeTokenizer()

        self.requests: list[tuple[str, str]] = []
        self.aborted_ids: list[str] = []
        self.active_ids: set[str] = set()
        self.score_calls: int = 0
        self.continuation_calls: int = 0

    def _pick_response(self, prompt: str) -> tuple[str, float]:
        # Match most specific (longest) key first so verify prompts override base prefix responses.
        for key in sorted(self.responses.keys(), key=len, reverse=True):
            if key in prompt:
                return self.responses[key], self.delays.get(key, 0.0)
        return "默认答案", 0.0

    async def generate(self, request: Any) -> GenerationResult:
        rid = request.request_id
        self.active_ids.add(rid)
        self.requests.append((rid, request.prompt))
        if self.stream_started is not None:
            self.stream_started.set()
        text, delay = self._pick_response(request.prompt)
        try:
            if delay > 0:
                await asyncio.sleep(delay)
            return GenerationResult(
                request_id=rid,
                text=text,
                token_ids=(1, 2),
                finish_reason="stop",
                ttft_ms=1.0,
                elapsed_ms=max(1.0, delay * 1000.0),
            )
        finally:
            self.active_ids.discard(rid)

    async def cancel(self, request_id: str) -> None:
        self.aborted_ids.append(request_id)
        self.active_ids.discard(request_id)

    async def score(self, prompt: str, token_ids: Any, image: Any = None) -> ChoiceScores:
        self.score_calls += 1
        if self.score_delay_s > 0:
            await asyncio.sleep(self.score_delay_s)
        ids = tuple(token_ids)
        if self.score_probs is not None and len(self.score_probs) == len(ids):
            probs = tuple(float(p) for p in self.score_probs)
        else:
            raw = [float(i + 1) for i in range(len(ids))]
            s = sum(raw)
            probs = tuple(x / s for x in raw)
        logs = tuple(math.log(max(p, 1e-12)) for p in probs)
        order = sorted(range(len(ids)), key=probs.__getitem__, reverse=True)
        entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs if p > 0)
        return ChoiceScores(
            token_ids=ids,
            logprobs=logs,
            probs=probs,
            top1=ids[order[0]],
            top2=ids[order[1]],
            margin=probs[order[0]] - probs[order[1]],
            entropy=entropy,
            elapsed_ms=1.0,
        )

    async def score_continuation(self, prompts: Any, continuations: Any, image: Any = None) -> SequenceScores:
        self.continuation_calls += 1
        seqs = []
        for cont in continuations:
            seqs.append(SequenceScore(token_ids=(1,), logprobs=(-0.1,), total_logprob=-0.1 * len(cont), length=1))
        return SequenceScores(sequences=tuple(seqs), elapsed_ms=1.0)


SAMPLE_STATES: dict[str, dict[str, Any]] = {
    "arc": {
        "number": 1,
        "kind": "arc",
        "prompt": "--Example 0--\nINPUT:\n[[1, 0]]\nOUTPUT:\n[[2, 0]]\n--Test Input--\n[[1, 1]]",
        "remaining": 5.0,
    },
    "picture": {
        "number": 2,
        "kind": "picture",
        "prompt": "图中的动物是什么？",
        "image": b"fake-png",
        "remaining": 5.0,
    },
    "poem": {
        "number": 3,
        "kind": "poem",
        "prompt": "关关雎鸠，在河之＿。",
        "remaining": 5.0,
    },
    "riddle": {
        "number": 4,
        "kind": "riddle",
        "prompt": "什么东西越洗越脏？",
        "remaining": 5.0,
    },
    "math": {
        "number": 5,
        "kind": "math",
        "prompt": "计算 6 * 7。",
        "remaining": 5.0,
    },
    "code": {
        "number": 6,
        "kind": "code",
        "prompt": "编写函数返回两数之和。\ndef add(a, b):",
        "tests": ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"],
        "remaining": 5.0,
    },
    "cast": {
        "number": 7,
        "kind": "cast",
        "prompt": "根据画面判断角色。\n候选名单：甲、乙、丙、丁、戊、己、庚、辛、壬。",
        "image": b"fake-cast",
        "tiles": [1, 5],
        "remaining": 5.0,
    },
    "object": {
        "number": 8,
        "kind": "object",
        "prompt": "猜一个常见文具。",
        "events": [{"action": "ask", "value": "能写字吗？", "reply": "是"}],
        "remaining": 5.0,
    },
}


def _default_responses() -> dict[str, str]:
    return {
        "[GRID]": "22",
        "[PROGRAM]": "def transform(g):\n    return [[2 if c == 1 else c for c in row] for row in g]",
        "[PICTURE]": "猫",
        "[POEM]": "洲",
        "[RIDDLE]": "水",
        "[MATH]": "42",
        "[CALC]": "result = 6 * 7",
        "[CODE]": "def add(a, b):\n    return a + b",
        "[GUESS]": "铅笔",
        "[ASK]": "需要用电吗？",
    }


@pytest.mark.parametrize("kind", sorted(pp.VALID_KINDS))
def test_full_lifecycle_all_8_tasks(kind: str) -> None:
    async def run() -> None:
        backend = FakeBackend(
            responses=_default_responses(),
            score_probs=[0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.10, 0.55],
        )
        session = create_session_for_question(SAMPLE_STATES[kind], backend, buzz_threshold=0.50)
        await session.on_event("preview", SAMPLE_STATES[kind])
        await asyncio.sleep(0.05)
        buzz = await session.on_event("buzz_open")
        assert buzz is True
        submitted = await session.on_event("my_turn")
        assert submitted is not None
        assert submitted.valid is True
        assert submitted.answer.strip() != ""
        await session.on_event("result")
        assert session.is_purged is True
        assert session.candidates == []
        assert session.best_candidate() is None

    asyncio.run(run())


def test_opponent_turn_aborts_backend_stream_hook() -> None:
    async def run() -> None:
        started = asyncio.Event()
        backend = FakeBackend(
            responses={"[RIDDLE]": "水"},
            delays={"[RIDDLE]": 5.0},
            stream_started=started,
        )
        session = create_session_for_question(SAMPLE_STATES["riddle"], backend)
        await session.on_event("preview", SAMPLE_STATES["riddle"])
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert len(session.active_request_ids()) == 1
        active_rid = session.active_request_ids()[0]

        await session.on_event("opponent_turn")
        # Must call backend.cancel(request_id), NOT merely Task.cancel().
        assert active_rid in backend.aborted_ids
        assert active_rid in session.aborted_request_ids
        assert session.active_request_ids() == ()
        assert session.opponent_active is True

    asyncio.run(run())


def test_stale_generation_id_and_late_score_cannot_contaminate() -> None:
    async def run() -> None:
        backend = FakeBackend(
            score_probs=[0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.03, 0.90],
            score_delay_s=0.15,
        )
        session = create_session_for_question(SAMPLE_STATES["cast"], backend)
        old_gen = session.generation_id

        # Launch a slow non-streaming score call for question 1.
        score_task = asyncio.create_task(
            session.call_score("提示答案：", pp.QWEN35_TOKEN_IDS["cast"], b"img")
        )
        await asyncio.sleep(0.02)

        # Simulate question switch / new_question purge before score returns.
        await session.on_event("new_question")
        assert session.generation_id != old_gen
        assert session.is_purged is True

        # Late score result MUST be dropped.
        late_result = await score_task
        assert late_result is None

        # Explicit stale candidate write MUST be rejected.
        accepted = session.record_candidate(
            Candidate("旧答案", 0.99, True, "stale", time.monotonic()),
            generation_id=old_gen,
        )
        assert accepted is False
        assert session.candidates == []

    asyncio.run(run())


def test_deadline_and_300ms_margin_returns_fast_before_timeout() -> None:
    async def run() -> None:
        backend = FakeBackend(
            responses={
                "[RIDDLE]": "水",
                "直接回答，不解释。": "迟到的验证答案",
            },
            delays={
                "[RIDDLE]": 0.01,
                "直接回答，不解释。": 2.0,
            },
        )
        # Deadline = 0.55s, margin = 300ms -> safe budget ~0.25s.
        state = {**SAMPLE_STATES["riddle"], "remaining": 0.55}
        session = create_session_for_question(state, backend, submit_margin_ms=300.0)
        t0 = time.monotonic()
        await session.on_event("preview", state)
        await asyncio.sleep(0.05)
        submitted = await session.on_event("my_turn")
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        assert submitted is not None
        assert submitted.answer == "水"
        assert submitted.valid is True
        # Returned well before the 0.55s deadline (and didn't wait 2.0s for verify).
        assert elapsed_ms < 520.0
        # Verify request was aborted via backend hook.
        assert len(backend.aborted_ids) >= 1

    asyncio.run(run())


def test_opponent_wrong_exclusion_reranks_cast_and_math_choice() -> None:
    async def run() -> None:
        # Cast: 壬 (0.50) > 辛 (0.30) > 庚 (0.10) > others
        cast_backend = FakeBackend(
            score_probs=[0.01, 0.01, 0.01, 0.01, 0.01, 0.05, 0.10, 0.30, 0.50],
        )
        cast_session = create_session_for_question(SAMPLE_STATES["cast"], cast_backend)
        fast_cast = await cast_session.solver.fast(cast_session)
        cast_session.record_candidate(fast_cast)
        assert cast_session.best_candidate().answer == "壬"

        after_wrong_1 = await cast_session.on_event("opponent_wrong", {"answer": "壬"})
        assert after_wrong_1 is not None
        assert after_wrong_1.answer == "辛"

        after_wrong_2 = await cast_session.on_event("opponent_wrong", {"wrong_answers": ["辛"]})
        assert after_wrong_2 is not None
        assert after_wrong_2.answer == "庚"

        # Math choice mode (hint present): B (0.60) > C (0.25) > A (0.10) > D (0.05)
        math_state = {**SAMPLE_STATES["math"], "hint": "A. 40  B. 42  C. 44  D. 46"}
        math_backend = FakeBackend(score_probs=[0.10, 0.60, 0.25, 0.05])
        math_session = create_session_for_question(math_state, math_backend)
        fast_math = await math_session.solver.fast(math_session)
        math_session.record_candidate(fast_math)
        assert math_session.best_candidate().answer == "B"

        reranked_math = await math_session.on_event("opponent_wrong", {"answer": "B"})
        assert reranked_math is not None
        assert reranked_math.answer == "C"

    asyncio.run(run())


def test_math_and_code_protection_with_real_sandbox() -> None:
    async def run() -> None:
        with SandboxPool(1) as pool:
            # --- MATH: valid Fast "42", broken Verify calc (syntax error / division by zero) ---
            math_backend = FakeBackend(
                responses={
                    "[MATH]": "42",
                    "[CALC]": "result = 1 / 0",
                }
            )
            math_session = QuestionSession(
                "m1",
                "math",
                math_backend,
                solver=MathSolver(sandbox=pool),
                state=SAMPLE_STATES["math"],
                deadline_s=5.0,
            )
            fast_m = await math_session.solver.fast(math_session)
            math_session.record_candidate(fast_m)
            assert fast_m.valid is True and fast_m.answer == "42"

            verify_m = await math_session.solver.verify(math_session)
            assert verify_m is None  # broken calc MUST return None
            math_session.record_candidate(verify_m, protect_valid=True)
            assert math_session.best_candidate().answer == "42"

            # Valid Verify calc succeeds and upgrades confidence.
            math_backend.responses["[CALC]"] = "result = 6 * 7"
            verify_m_ok = await math_session.solver.verify(math_session)
            assert verify_m_ok is not None and verify_m_ok.valid is True and verify_m_ok.answer == "42"
            assert verify_m_ok.confidence > fast_m.confidence

            # --- CODE: AST-valid Fast passing 1/2 tests, broken Verify repair ---
            code_state = {
                "number": 9,
                "kind": "code",
                "prompt": "实现 add。\ndef add(a, b):",
                "tests": ["assert add(2, 2) == 4", "assert add(2, 3) == 5"],
                "remaining": 5.0,
            }
            code_backend = FakeBackend(
                responses={
                    "[CODE]": "def add(a, b):\n    return a + b",
                }
            )
            code_session = QuestionSession(
                "c1",
                "code",
                code_backend,
                solver=CodeSolver(sandbox=pool),
                state=code_state,
                deadline_s=5.0,
            )
            fast_c = await code_session.solver.fast(code_session)
            code_session.record_candidate(fast_c)
            assert fast_c.valid is True
            assert fast_c.meta["tests_passed"] == 2

            # Force a broken repair call on a valid Fast candidate (without tests).
            no_test_state = {
                "number": 10,
                "kind": "code",
                "prompt": "实现 add。\ndef add(a, b):",
                "remaining": 5.0,
            }
            code_backend_broken = FakeBackend(
                responses={
                    "[CODE]": "def add(a, b):\n    return a + b",
                }
            )
            cs2 = QuestionSession(
                "c2",
                "code",
                code_backend_broken,
                solver=CodeSolver(sandbox=pool),
                state=no_test_state,
                deadline_s=5.0,
            )
            valid_fast = Candidate("def add(a, b):\n    return a + b", 0.72, True, "code_fast", time.monotonic(), {"tests_passed": 0})
            cs2.record_candidate(valid_fast)
            broken_repair = Candidate("def add(a, b) INVALID", 0.99, False, "code_verify_repair", time.monotonic())
            accepted = cs2.record_candidate(broken_repair, protect_valid=True)
            assert accepted is False
            assert cs2.best_candidate().answer == valid_fast.answer

    asyncio.run(run())


def test_arc_w7b_hooks_and_cast_choose_tile() -> None:
    async def run() -> None:
        hook_called = False

        async def fake_program_search(session: QuestionSession, pairs: list, test_inp: list) -> Candidate:
            nonlocal hook_called
            hook_called = True
            return Candidate("[[2, 2]]", 0.97, True, "w7b_program_search", time.monotonic())

        backend = FakeBackend(responses={"[GRID]": "20"})
        session = QuestionSession(
            "a1",
            "arc",
            backend,
            solver=ArcSolver(program_search_fn=fake_program_search),
            state=SAMPLE_STATES["arc"],
            deadline_s=5.0,
        )
        fast = await session.solver.fast(session)
        session.record_candidate(fast)
        verified = await session.solver.verify(session)
        session.record_candidate(verified, protect_valid=True)
        assert hook_called is True
        assert session.best_candidate().answer == "[[2, 2]]"
        assert session.best_candidate().source == "w7b_program_search"

    asyncio.run(run())

    # Cast tile selection ignores already revealed tiles.
    tile = CastSolver.choose_tile({"tiles": [5, 2, 4]})
    assert tile == 6
    assert 1 <= tile <= 9


def test_strict_zero_rag_no_fact_tables_or_datasets() -> None:
    forbidden_tokens = (
        "object_facts",
        "fact_table",
        "facts_train",
        "split_manifest",
        "leakage_index",
        "cards.json",
        "benchmark/banks",
        "calib",
        "locked_holdout",
    )
    for rel in ("harness/session.py", "harness/solvers.py"):
        path = ROOT / rel
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [a.name for a in node.names]
                assert "object20" not in mod and all("object20" not in n for n in names), (
                    f"Forbidden import in {rel}: {mod} {names}"
                )
        for tok in forbidden_tokens:
            assert tok not in src, f"Forbidden Zero-RAG token {tok!r} found in {rel}"


def test_priority_invariant_immediate_submit_cancels_lower() -> None:
    assert Priority.IMMEDIATE_SUBMIT < Priority.FAST < Priority.NECESSARY_VERIFY < Priority.OPTIONAL_SAMPLING


def test_w7c_code_broken_body_triggers_repair() -> None:
    async def run() -> None:
        with SandboxPool(1) as pool:
            broken = (
                "def second_highest(nums):\n"
                "    unique=set(nums)\n"
                "    vals=sorted(unique,key=lambda x:(x,-unique.count(x)),-1)\n"
                "    return vals[1] if len(vals)>1 else None"
            )
            fixed = (
                "def second_highest(nums):\n"
                "    vals=sorted(set(nums), reverse=True)\n"
                "    return vals[1] if len(vals)>1 else None"
            )
            state = {
                "number": 311,
                "kind": "code",
                "prompt": "返回第二大不同元素。\ndef second_highest(nums):",
                "tests": ["assert second_highest([1, 2, 3]) == 2", "assert second_highest([5]) == None"],
                "remaining": 5.0,
            }
            backend = FakeBackend(
                responses={
                    "[CODE]": broken,
                    "修复并只输出完整 Python 源码。": fixed,
                }
            )
            session = QuestionSession(
                "w7c_code",
                "code",
                backend,
                solver=CodeSolver(sandbox=pool),
                state=state,
                deadline_s=5.0,
            )
            fast_c = await session.solver.fast(session)
            assert fast_c is not None
            assert fast_c.valid is False
            assert fast_c.meta["raw_ast_valid"] is False
            assert fast_c.meta["submitted_ast_valid"] is False
            assert fast_c.meta["repair_triggered"] is True
            assert "vals=sorted" in fast_c.answer  # NOT silently truncated
            session.record_candidate(fast_c)

            repaired = await session.solver.verify(session)
            assert repaired is not None
            assert repaired.valid is True
            assert repaired.meta["raw_ast_valid"] is True
            assert repaired.meta["submitted_ast_valid"] is True
            assert repaired.meta["repair_triggered"] is True
            assert repaired.meta["tests_passed"] == 2

    asyncio.run(run())


def test_w7c_math_precision_loss_and_conflict_guard() -> None:
    async def run() -> None:
        with SandboxPool(1) as pool:
            # Regression for R5 08-10 / 25-10: Fast 52.5 vs CALC print(int(result)) -> 52.
            state_dec = {
                "number": 810,
                "kind": "math",
                "prompt": "计算给定数据的加权平均值。",
                "remaining": 5.0,
            }
            backend_loss = FakeBackend(
                responses={
                    "[MATH]": "52.5",
                    "[CALC]": "result = 105 / 2\nprint(int(result))",
                }
            )
            s_loss = QuestionSession(
                "w7c_m1",
                "math",
                backend_loss,
                solver=MathSolver(sandbox=pool),
                state=state_dec,
                deadline_s=5.0,
            )
            fast_m = await s_loss.solver.fast(s_loss)
            s_loss.record_candidate(fast_m)
            assert fast_m.valid is True and fast_m.answer == "52.5"
            v_loss = await s_loss.solver.verify(s_loss)
            assert v_loss is not None
            assert v_loss.answer == "52.5"  # suspicious precision loss MUST NOT overwrite 52.5
            assert v_loss.meta["verify_decision"] == "reject_precision_loss"
            s_loss.record_candidate(v_loss, protect_valid=True)
            assert s_loss.best_candidate().answer == "52.5"

            # Genuine valid Python calc conflict (no precision loss): accept verified calc over mental fast guess.
            backend_conflict = FakeBackend(
                responses={
                    "[MATH]": "9",
                    "[CALC]": "result = 6 * 7",
                }
            )
            s_conflict = QuestionSession(
                "w7c_m2",
                "math",
                backend_conflict,
                solver=MathSolver(sandbox=pool),
                state={"number": 3809, "kind": "math", "prompt": "计算 6 * 7。", "remaining": 5.0},
                deadline_s=5.0,
            )
            fast_c = await s_conflict.solver.fast(s_conflict)
            s_conflict.record_candidate(fast_c)
            v_conflict = await s_conflict.solver.verify(s_conflict)
            assert v_conflict is not None
            assert v_conflict.answer == "42"
            assert v_conflict.meta["verify_decision"] == "accept_verified_calc"
            s_conflict.record_candidate(v_conflict, protect_valid=True)
            assert s_conflict.best_candidate().answer == "42"

            # Numeric equality boosts confidence.
            backend_agree = FakeBackend(
                responses={
                    "[MATH]": "52.5",
                    "[CALC]": "result = 105 / 2",
                }
            )
            s_agree = QuestionSession(
                "w7c_m3",
                "math",
                backend_agree,
                solver=MathSolver(sandbox=pool),
                state=state_dec,
                deadline_s=5.0,
            )
            fast_a = await s_agree.solver.fast(s_agree)
            s_agree.record_candidate(fast_a)
            v_agree = await s_agree.solver.verify(s_agree)
            assert v_agree is not None
            assert v_agree.answer == "52.5"
            assert v_agree.confidence > fast_a.confidence
            assert v_agree.meta["verify_decision"] == "agree_boost"

    asyncio.run(run())


def test_w8_resolve_math_conflict_and_parity() -> None:
    from eval.eval_dev import PublicQuestion, Solver as EvalSolver
    from harness.math_guard import resolve_math_conflict
    from harness.solvers import build_solver_registry

    # 1. W8-V2 08-10: 52.5 vs math.degrees(52.5)=3008.0284 -> reject redundant degrees.
    ans, reason, conf = resolve_math_conflict(
        "求∠ABC 的度数（°）？",
        "52.5",
        "import math\nresult = math.degrees(52.5)",
        "3008.0284",
    )
    assert ans == "52.5" and reason == "reject_redundant_degrees" and conf == 0.85

    # 2. W8-V2 11-10: 30 vs math.degrees(30)=1718.8734 -> reject redundant degrees.
    ans, reason, conf = resolve_math_conflict(
        "What is the angle in degrees?",
        "30",
        "from math import degrees\nresult = degrees(30)",
        "1718.8734",
    )
    assert ans == "30" and reason == "reject_redundant_degrees" and conf == 0.85

    # 3. Valid math.degrees(math.asin(0.5))=30 MUST NOT be rejected.
    ans, reason, _ = resolve_math_conflict(
        "求 sin(θ)=0.5 的锐角是多少度？",
        "45",
        "import math\nresult = math.degrees(math.asin(0.5))",
        "30",
    )
    assert ans == "30" and reason == "accept_verified_calc"

    # 4. Precision loss guard: 52.5 vs int(result)=52 -> reject precision loss.
    ans, reason, _ = resolve_math_conflict(
        "计算给定数据的加权平均值。",
        "52.5",
        "result = int(105 / 2)",
        "52",
    )
    assert ans == "52.5" and reason == "reject_precision_loss"

    # 5. Optional review_value tie-breaking.
    ans, reason, _ = resolve_math_conflict(
        "计算 180 - 52 - 68。",
        "60",
        "result = 180 - 52 - 69",
        "59",
        review_value="60",
    )
    assert ans == "60" and reason == "review_supports_fast"

    ans, reason, _ = resolve_math_conflict(
        "计算 180 - 52 - 68。",
        "61",
        "result = 180 - 52 - 68",
        "60",
        review_value="60",
    )
    assert ans == "60" and reason == "review_supports_calc"

    # 6. Exact parity between MathSolver and eval_dev.py --use-w7c-guards.
    parity_cases = [
        ("求∠A是多少度？", "52.5", "import math\nresult = math.degrees(52.5)"),
        ("求 sin(θ)=0.5 的锐角是多少度？", "45", "import math\nresult = math.degrees(math.asin(0.5))"),
        ("计算给定数据的加权平均值。", "52.5", "result = int(105 / 2)"),
    ]

    async def run_parity() -> None:
        with SandboxPool(1) as pool:
            reg = build_solver_registry(sandbox=pool)
            assert reg["arc"].program_search_fn is not None
            assert reg["arc"].search_budget_s == 4.0
            for idx, (prompt, fast_val, calc_code) in enumerate(parity_cases):
                b1 = FakeBackend(responses={"[MATH]": fast_val, "[CALC]": calc_code})
                sess = QuestionSession(
                    f"p{idx}",
                    "math",
                    b1,
                    solver=reg["math"],
                    state={"number": idx, "kind": "math", "prompt": prompt, "remaining": 5.0},
                )
                fc = await sess.solver.fast(sess)
                sess.record_candidate(fc)
                vc = await sess.solver.verify(sess)
                assert vc is not None

                b2 = FakeBackend(responses={"[MATH]": fast_val, "[CALC]": calc_code})
                ev = EvalSolver(b2, pool, None, max_model_len=8192, use_w7c_guards=True)
                sub = await ev.solve(PublicQuestion(id=f"e{idx}", kind="math", prompt=prompt, image=None))
                assert vc.answer == sub.final
                assert vc.meta["verify_decision"] == sub.diagnostics["math_verify_decision"]

    asyncio.run(run_parity())


def test_w8_arc_default_budget_cap_and_no_d4_overwrite() -> None:
    from harness.solvers import build_solver_registry

    async def run() -> None:
        # 1. Default registry enables ARC search with 4.0s cap.
        reg = build_solver_registry()
        assert reg["arc"].program_search_fn is not None
        assert reg["arc"].d4_vote_fn is not None
        assert reg["arc"].search_budget_s == 4.0

        # 2. Hard budget cap cuts off slow search immediately without blocking.
        async def slow_search(session: QuestionSession, pairs: list, test_inp: list) -> Candidate:
            await asyncio.sleep(5.0)
            return Candidate("[[9, 9]]", 0.99, True, "slow", time.monotonic())

        d4_called = False

        async def fast_d4(session: QuestionSession, pairs: list, test_inp: list) -> Candidate:
            nonlocal d4_called
            d4_called = True
            return Candidate("[[2, 2]]", 0.80, True, "arc_d4_vote_2", time.monotonic())

        solver_cap = ArcSolver(program_search_fn=slow_search, d4_vote_fn=fast_d4, search_budget_s=0.15)
        s_cap = QuestionSession("arc_cap", "arc", FakeBackend(), solver=solver_cap, state=SAMPLE_STATES["arc"], deadline_s=10.0)
        t0 = time.monotonic()
        res_cap = await solver_cap.verify(s_cap)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.8
        assert res_cap is None

        # 3. Verified passing program MUST NOT be overwritten by D4 voting.
        d4_called = False

        async def ok_program(session: QuestionSession, pairs: list, test_inp: list) -> Candidate:
            return Candidate("[[2, 2]]", 0.96, True, "arc_program_search", time.monotonic())

        solver_ok = ArcSolver(program_search_fn=ok_program, d4_vote_fn=fast_d4, search_budget_s=4.0)
        s_ok = QuestionSession("arc_ok", "arc", FakeBackend(), solver=solver_ok, state=SAMPLE_STATES["arc"], deadline_s=10.0)
        res_ok = await solver_ok.verify(s_ok)
        assert res_ok is not None and res_ok.answer == "[[2, 2]]"
        assert d4_called is False

    asyncio.run(run())


def test_w8_poem_length_error_3way_rerank() -> None:
    from harness.solvers import PoemSolver

    class ScoringPoemBackend(FakeBackend):
        async def score_continuation(self, prompts: Any, continuations: Any, image: Any = None) -> SequenceScores:
            self.continuation_calls += 1
            seqs = []
            for cont in continuations:
                lp = -0.01 if cont == "雎鸠" else -2.5
                seqs.append(SequenceScore(token_ids=(1,), logprobs=(lp,), total_logprob=lp, length=1))
            return SequenceScores(sequences=tuple(seqs), elapsed_ms=1.0)

    poem_state = {
        "number": 301,
        "kind": "poem",
        "prompt": "关关＿＿，在河之洲。",
        "remaining": 5.0,
    }

    async def run() -> None:
        # 1. Valid-length Fast skips extra verify calls completely.
        b_valid = ScoringPoemBackend(responses={"[POEM]": "雎鸠"})
        s_valid = QuestionSession("p_ok", "poem", b_valid, solver=PoemSolver(), state=poem_state, deadline_s=5.0)
        f_ok = await s_valid.solver.fast(s_valid)
        s_valid.record_candidate(f_ok)
        assert f_ok is not None and f_ok.valid is True
        v_ok = await s_valid.solver.verify(s_valid)
        assert v_ok is None
        assert len(b_valid.requests) == 1
        assert b_valid.continuation_calls == 0

        # 2. Wrong-length Fast triggers 3-way rerank and selects exact-length highest-logprob candidate.
        b_fix = ScoringPoemBackend(
            responses={
                "[POEM]": "雎鸠啊",  # 3 chars != 2
                "严格只输出2个缺失汉字": "甲乙",  # valid length, low logprob
                "请仅填写缺失的2个汉字": "雎鸠",  # valid length, high logprob
                "直接依次写出空缺处的2个汉字": "太长了啊",  # invalid length, filtered out
            }
        )
        s_fix = QuestionSession("p_fix", "poem", b_fix, solver=PoemSolver(), state=poem_state, deadline_s=5.0)
        f_bad = await s_fix.solver.fast(s_fix)
        s_fix.record_candidate(f_bad)
        assert f_bad is not None and f_bad.valid is False
        v_fix = await s_fix.solver.verify(s_fix)
        assert v_fix is not None and v_fix.valid is True
        assert v_fix.source == "poem_verify_rerank"
        assert v_fix.meta["missing_chars"] == "雎鸠"
        assert v_fix.meta["candidates_valid"] == 2
        assert b_fix.continuation_calls == 1

    asyncio.run(run())


def test_session_budget_attrs_and_math_numeric_evidence() -> None:
    session = QuestionSession("q_budget", "math", FakeBackend(), deadline_s=5.0)
    assert session.max_inflight == 6
    assert session.max_speculative_rounds == 2
    assert session.submit_margin_ms == 300.0
    assert session.math_numeric_evidence == []

    session.math_numeric_evidence.append({"source": "calc", "value": "42"})
    session.record_candidate(Candidate("42", 0.8, True, "fast", time.monotonic()))
    # Survives normal ranking/exclusion operations.
    session.exclude_answers(["99"])
    assert len(session.math_numeric_evidence) == 1
    # Cleared only in purge().
    session.purge()
    assert session.math_numeric_evidence == []


def test_session_call_generate_many_registration_stale_and_fallback() -> None:
    from serving.backend import GenerationRequest

    async def run() -> None:
        # 1. Fallback path (FakeBackend has no generate_many).
        backend = FakeBackend(responses={"p1": "a1", "p2": "a2"})
        s = QuestionSession("gm1", "riddle", backend, deadline_s=5.0, max_inflight=2)
        assert await s.call_generate_many([]) == []
        reqs = [GenerationRequest("p1"), GenerationRequest("p2")]
        res = await s.call_generate_many(reqs)
        assert len(res) == 2
        assert res[0] is not None and res[0].text == "a1"
        assert res[1] is not None and res[1].text == "a2"
        assert s.active_request_ids() == ()

        # 2. Deadline exhausted returns [None] * len(requests) without dispatching.
        s_exp = QuestionSession("gm_exp", "riddle", backend, deadline_s=0.1, submit_margin_ms=300.0)
        calls_before = len(backend.requests)
        res_exp = await s_exp.call_generate_many([GenerationRequest("p1")])
        assert res_exp == [None]
        assert len(backend.requests) == calls_before

        # 3. Stale generation_id drops late results and registers IDs before dispatch.
        class BatchBackend(FakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.seen_registered: tuple[str, ...] = ()
                self.dispatched = asyncio.Event()
                self.last_max_inflight: int | None = None

            async def generate_many(self, requests: Any, *, deadline: float | None = None, max_inflight: int = 6) -> list[Any]:
                self.last_max_inflight = max_inflight
                self.seen_registered = s_batch.active_request_ids()
                self.dispatched.set()
                await asyncio.sleep(0.1)
                return [GenerationResult(r.request_id, "late", (1,), "stop", 1.0, 100.0) for r in requests]

        bb = BatchBackend()
        s_batch = QuestionSession("gm_batch", "riddle", bb, deadline_s=5.0, max_inflight=3)
        reqs_b = [GenerationRequest("x1"), GenerationRequest("x2")]
        task = asyncio.create_task(s_batch.call_generate_many(reqs_b))
        await asyncio.wait_for(bb.dispatched.wait(), timeout=1.0)
        assert set(r.request_id for r in reqs_b) == set(bb.seen_registered)
        assert bb.last_max_inflight == 3
        s_batch.purge()
        late = await task
        assert late == [None, None]
        assert s_batch.active_request_ids() == ()

    asyncio.run(run())
