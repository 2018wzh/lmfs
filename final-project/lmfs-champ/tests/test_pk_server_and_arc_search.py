"""Offline tests for D4 ArcProgramSearch and localhost loopback lmfs.v1 WebSocket E2E."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from websockets.asyncio.client import connect as ws_connect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contracts import prompt_protocol as pp
from harness.arc_search import (
    D4_OPS,
    ArcProgramSearch,
    apply_d4,
    invert_d4,
)
from harness.pk_server import service as pk_service
from harness.sandbox import SandboxPool
from harness.session import QuestionSession
from harness.solvers import ArcSolver, build_solver_registry
from serving.backend import ChoiceScores, GenerationResult


class ScriptedBackend:
    """Deterministic async backend supporting queued per-prefix responses, delays, and abort tracking."""

    def __init__(
        self,
        *,
        responses: dict[str, str] | None = None,
        queues: dict[str, list[str]] | None = None,
        delays: dict[str, float] | None = None,
        score_probs: list[float] | None = None,
        on_start: asyncio.Event | None = None,
    ) -> None:
        self.responses = responses or {}
        self.queues = {k: list(v) for k, v in (queues or {}).items()}
        self.delays = delays or {}
        self.score_probs = score_probs
        self.on_start = on_start

        self.seen_requests: list[tuple[str, str, Any]] = []
        self.aborted_ids: list[str] = []
        self.active_ids: set[str] = set()
        self.score_calls: list[tuple[str, Any]] = []

    def _next_response(self, prompt: str) -> tuple[str, float]:
        for key in sorted(set(self.queues) | set(self.responses), key=len, reverse=True):
            if key in prompt:
                delay = self.delays.get(key, 0.0)
                if key in self.queues and self.queues[key]:
                    return self.queues[key].pop(0), delay
                if key in self.responses:
                    return self.responses[key], delay
        return "默认", 0.0

    async def generate(self, request: Any) -> GenerationResult:
        rid = request.request_id
        self.active_ids.add(rid)
        self.seen_requests.append((rid, request.prompt, request.image))
        if self.on_start is not None:
            self.on_start.set()
        text, delay = self._next_response(request.prompt)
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
        self.score_calls.append((prompt, image))
        ids = tuple(token_ids)
        if self.score_probs is not None and len(self.score_probs) == len(ids):
            probs = tuple(float(p) for p in self.score_probs)
        else:
            probs = tuple([0.05] * (len(ids) - 1) + [1.0 - 0.05 * (len(ids) - 1)])
        logs = tuple(math.log(max(p, 1e-12)) for p in probs)
        order = sorted(range(len(ids)), key=probs.__getitem__, reverse=True)
        return ChoiceScores(
            token_ids=ids,
            logprobs=logs,
            probs=probs,
            top1=ids[order[0]],
            top2=ids[order[1]],
            margin=probs[order[0]] - probs[order[1]],
            entropy=-sum(p * math.log(max(p, 1e-12)) for p in probs if p > 0),
            elapsed_ms=1.0,
        )


def test_d4_all_8_roundtrip_square_and_rectangular() -> None:
    square = [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    ]
    rect = [
        [0, 1, 2, 3, 4],
        [5, 6, 7, 8, 9],
    ]
    assert len(D4_OPS) == 8
    distinct_square = set()
    for op in D4_OPS:
        t_sq = apply_d4(square, op)
        assert invert_d4(t_sq, op) == square, f"Square roundtrip failed for {op}"
        distinct_square.add(tuple(tuple(r) for r in t_sq))

        t_rect = apply_d4(rect, op)
        assert invert_d4(t_rect, op) == rect, f"Rect 2x5 roundtrip failed for {op}"
        if op in ("rot90", "rot270", "transpose", "anti_transpose"):
            assert len(t_rect) == 5 and len(t_rect[0]) == 2
        else:
            assert len(t_rect) == 2 and len(t_rect[0]) == 5
    # All 8 symmetries produce distinct outputs on asymmetric square grid.
    assert len(distinct_square) == 8


def test_arc_program_search_consensus_and_sandbox_safety() -> None:
    arc_prompt = (
        "--Example 0--\nINPUT:\n[[1, 0]]\nOUTPUT:\n[[2, 0]]\n"
        "--Example 1--\nINPUT:\n[[0, 1]]\nOUTPUT:\n[[0, 2]]\n"
        "--Test Input--\n[[1, 1]]"
    )
    pairs = [([[1, 0]], [[2, 0]]), ([[0, 1]], [[0, 2]])]
    test_inp = [[1, 1]]

    async def run() -> None:
        with SandboxPool(2) as pool:
            # 1. Valid passing program beats syntax-error & infinite-loop programs.
            b1 = ScriptedBackend(
                queues={
                    "[PROGRAM]": [
                        "def transform(g) SYNTAX ERROR",
                        "def transform(g):\n    while True: pass",
                        "def transform(g):\n    return [[2 if c == 1 else c for c in r] for r in g]",
                    ]
                }
            )
            engine = ArcProgramSearch(k=3, program_timeout_s=0.3)
            s1 = QuestionSession(
                "arc1",
                "arc",
                b1,
                solver=ArcSolver(sandbox=pool, program_search_fn=engine.search_programs),
                state={"prompt": arc_prompt},
                deadline_s=5.0,
            )
            cand = await engine.search_programs(s1, pairs, test_inp)
            assert cand is not None
            assert cand.valid is True
            assert cand.answer == "[[2, 2]]"
            assert cand.meta["cluster_votes"] == 1
            assert len(cand.meta["diagnostics"]) == 3

            # 2. Consensus clustering: 2 programs agree on [[2, 2]] vs 1 overfitting program outputting [[2, 3]].
            b2 = ScriptedBackend(
                queues={
                    "[PROGRAM]": [
                        "def transform(g):\n    return [[2, 3]] if g == [[1, 1]] else [[2 if c == 1 else c for c in r] for r in g]",
                        "def transform(g):\n    return [[2 if c == 1 else c for c in r] for r in g]",
                        "def transform(g):\n    return [[c * 2 for c in r] for r in g]",
                    ]
                }
            )
            s2 = QuestionSession(
                "arc2",
                "arc",
                b2,
                solver=ArcSolver(sandbox=pool, program_search_fn=engine.search_programs),
                state={"prompt": arc_prompt},
                deadline_s=5.0,
            )
            cand2 = await engine.search_programs(s2, pairs, test_inp)
            assert cand2 is not None
            assert cand2.answer == "[[2, 2]]"
            assert cand2.meta["cluster_votes"] == 2
            assert cand2.meta["cluster_total_passing"] == 3

    asyncio.run(run())


def test_arc_d4_progressive_early_stop() -> None:
    pairs = [([[1, 0]], [[2, 0]])]
    test_inp = [[1, 1]]

    async def run() -> None:
        # Each D4 query takes 0.12s; total deadline 0.62s with 300ms margin => ~0.32s safe budget -> stops after ~2 ops.
        b = ScriptedBackend(responses={"[GRID]": "22"}, delays={"[GRID]": 0.12})
        engine = ArcProgramSearch(k=1, d4_max_ops=8, min_budget_ms=50.0)
        session = QuestionSession("arc-d4", "arc", b, state={"prompt": ""}, deadline_s=0.62, submit_margin_ms=300.0)
        cand = await engine.vote_d4(session, pairs, test_inp)
        assert cand is not None
        assert cand.valid is True
        assert cand.answer == "[[2, 2]]"
        assert 1 <= len(cand.meta["ops_attempted"]) < 8
        assert 1 <= cand.meta["valid_votes"] <= len(cand.meta["ops_attempted"])

    asyncio.run(run())


def test_pk_server_loopback_e2e_mini_match() -> None:
    async def run() -> None:
        slow_riddle_started = asyncio.Event()
        backend = ScriptedBackend(
            responses={
                "[GRID]": "22",
                "[PROGRAM]": "def transform(g):\n    return [[2 if c == 1 else c for c in r] for r in g]",
                "[CODE]": "def add(a, b):\n    return a + b",
                "[GUESS]": "铅笔",
                "[ASK]": "能写字吗？",
                "[RIDDLE]": "慢答案",
            },
            delays={"[RIDDLE]": 5.0},
            score_probs=[0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.10, 0.55],
            on_start=slow_riddle_started,
        )
        args = argparse.Namespace(
            host="127.0.0.1",
            port=0,
            judge_ip=None,
            judge_port=8080,
            model="test-model",
            backend_url="http://127.0.0.1:8001/v1/",
            wait=False,
            help_if_free=False,
            submit_margin_ms=300.0,
        )
        ready = asyncio.get_running_loop().create_future()
        with SandboxPool(2) as pool:
            solvers = build_solver_registry(sandbox=pool, enable_arc_search=True)
            server_task = asyncio.create_task(pk_service(args, ready=ready, backend=backend, sandbox=pool, solvers=solvers))
            port = await asyncio.wait_for(ready, timeout=5.0)
            base_http = f"http://127.0.0.1:{port}"
            ws_url = f"ws://127.0.0.1:{port}/play"

            try:
                # 1. /health before match => 200 ready
                async with httpx.AsyncClient(trust_env=False) as client:
                    r = await client.get(f"{base_http}/health")
                    assert r.status_code == 200
                    assert r.text == "ready"
                    assert r.headers.get("X-LMFS-Agent") == "1"

                # 2. Connect via lmfs.v1 WebSocket
                async with ws_connect(ws_url, subprotocols=["lmfs.v1"]) as ws:
                    assert ws.subprotocol == "lmfs.v1"

                    # /health during active match => 409 busy
                    async with httpx.AsyncClient(trust_env=False) as client:
                        r = await client.get(f"{base_http}/health")
                        assert r.status_code == 409
                        assert r.text == "busy"
                        assert r.headers.get("X-LMFS-Agent") == "1"

                    async def recv_msg(timeout: float = 3.0) -> dict[str, Any]:
                        return json.loads(await asyncio.wait_for(ws.recv(), timeout=timeout))

                    base_state = {
                        "team": "A",
                        "online": ["A", "B"],
                        "paused": False,
                        "score": {"A": 0, "B": 0},
                        "events": [],
                        "tiles": [],
                        "picked": [],
                        "inherited": None,
                        "hint": "",
                        "image": "",
                        "remaining": 5.0,
                    }

                    # Q1: cast preview (with image) -> buzz (no image, verifies carry-over!) -> pick -> answer
                    cast_prompt = "判断角色。\n候选名单：甲、乙、丙、丁、戊、己、庚、辛、壬。"
                    await ws.send(json.dumps({**base_state, "rev": 1, "number": 1, "kind": "cast", "phase": "preview", "active": None, "prompt": cast_prompt, "image": "data:image/png;base64,ZmFrZQ=="}))
                    ack = await recv_msg()
                    assert ack == {"action": "received", "value": None, "rev": 1}

                    # Stale rev <= 1 must be ignored.
                    await ws.send(json.dumps({**base_state, "rev": 1, "number": 1, "kind": "cast", "phase": "answer", "active": "A", "prompt": cast_prompt}))
                    await asyncio.sleep(0.05)

                    # Buzz with empty image -> server must carry over preview image.
                    await ws.send(json.dumps({**base_state, "rev": 2, "number": 1, "kind": "cast", "phase": "buzz", "active": None, "prompt": cast_prompt, "image": ""}))
                    buzz_reply = await recv_msg()
                    assert buzz_reply["action"] == "buzz" and buzz_reply["rev"] == 2
                    assert backend.score_calls and backend.score_calls[0][1] == "data:image/png;base64,ZmFrZQ=="

                    # Answer phase without team in picked -> must return ("pick", tile)
                    await ws.send(json.dumps({**base_state, "rev": 3, "number": 1, "kind": "cast", "phase": "answer", "active": "A", "prompt": cast_prompt, "tiles": [1, 5], "picked": []}))
                    pick_reply = await recv_msg()
                    assert pick_reply["action"] == "pick" and pick_reply["rev"] == 3
                    assert isinstance(pick_reply["value"], int) and 1 <= pick_reply["value"] <= 9 and pick_reply["value"] not in (1, 5)

                    # Now picked includes "A" -> must return ("answer", name)
                    await ws.send(json.dumps({**base_state, "rev": 4, "number": 1, "kind": "cast", "phase": "answer", "active": "A", "prompt": cast_prompt, "tiles": [1, 2, 5], "picked": ["A"]}))
                    cast_ans = await recv_msg()
                    assert cast_ans["action"] == "answer" and cast_ans["value"] == "壬"

                    # Q2: math with non-empty hint -> forced A-D
                    backend.score_probs = [0.10, 0.70, 0.15, 0.05]
                    await ws.send(json.dumps({**base_state, "rev": 5, "number": 2, "kind": "math", "phase": "answer", "active": "A", "prompt": "6*7=?", "hint": "A.40 B.42 C.44 D.46"}))
                    math_ans = await recv_msg()
                    assert math_ans["action"] == "answer" and math_ans["value"] == "B"

                    # Q3: code verified by real SandboxPool
                    code_prompt = "实现 add。\ndef add(a, b):"
                    await ws.send(json.dumps({**base_state, "rev": 6, "number": 3, "kind": "code", "phase": "answer", "active": "A", "prompt": code_prompt, "tests": ["assert add(1, 2) == 3"]}))
                    code_ans = await recv_msg()
                    assert code_ans["action"] == "answer" and "def add(a, b):" in code_ans["value"]

                    # Q4: arc Fast + Program Search
                    arc_prompt = "--Example 0--\nINPUT:\n[[1, 0]]\nOUTPUT:\n[[2, 0]]\n--Test Input--\n[[1, 1]]"
                    await ws.send(json.dumps({**base_state, "rev": 7, "number": 4, "kind": "arc", "phase": "answer", "active": "A", "prompt": arc_prompt}))
                    arc_ans = await recv_msg()
                    assert arc_ans["action"] == "answer" and arc_ans["value"] == "[[2, 2]]"

                    # Q5: object ask & answer
                    await ws.send(json.dumps({**base_state, "rev": 8, "number": 5, "kind": "object", "phase": "answer", "active": "A", "prompt": "猜文具", "object_mode": "ask"}))
                    obj_ask = await recv_msg()
                    assert obj_ask["action"] == "ask" and obj_ask["value"] == "能写字吗？"

                    await ws.send(json.dumps({**base_state, "rev": 9, "number": 5, "kind": "object", "phase": "answer", "active": "A", "prompt": "猜文具", "object_mode": "guess"}))
                    obj_ans = await recv_msg()
                    assert obj_ans["action"] == "answer" and obj_ans["value"] == "铅笔"

                    # Q6: slow riddle preview -> opponent turn MUST fire backend.cancel(request_id)!
                    slow_riddle_started.clear()
                    before_aborts = len(backend.aborted_ids)
                    await ws.send(json.dumps({**base_state, "rev": 10, "number": 6, "kind": "riddle", "phase": "preview", "active": None, "prompt": "慢谜语"}))
                    ack6 = await recv_msg()
                    assert ack6 == {"action": "received", "value": None, "rev": 10}
                    await asyncio.wait_for(slow_riddle_started.wait(), timeout=2.0)

                    await ws.send(json.dumps({**base_state, "rev": 11, "number": 6, "kind": "riddle", "phase": "answer", "active": "B", "prompt": "慢谜语"}))
                    await asyncio.sleep(0.08)
                    assert len(backend.aborted_ids) > before_aborts

                    # Q7: start another slow riddle and abruptly disconnect -> cancel_all() cleans up.
                    slow_riddle_started.clear()
                    before_aborts2 = len(backend.aborted_ids)
                    await ws.send(json.dumps({**base_state, "rev": 12, "number": 7, "kind": "riddle", "phase": "preview", "active": None, "prompt": "断线谜语"}))
                    await recv_msg()
                    await asyncio.wait_for(slow_riddle_started.wait(), timeout=2.0)

                # Wait briefly for server finally block to finish disconnect cleanup.
                await asyncio.sleep(0.1)
                assert len(backend.aborted_ids) > before_aborts2
                assert not backend.active_ids

                # 3. /health after disconnect => 200 ready
                async with httpx.AsyncClient(trust_env=False) as client:
                    r = await client.get(f"{base_http}/health")
                    assert r.status_code == 200
                    assert r.text == "ready"
            finally:
                server_task.cancel()
                await asyncio.gather(server_task, return_exceptions=True)

    asyncio.run(run())


def test_gen2_solver_toggles_wired_cleanly() -> None:
    """Verify default arc_cpu_solver=True, plus Cast ensemble+[PICK], Code CodeT, Math multi-CALC, and ARC toggles."""

    # Verify default registry enables arc_cpu_solver=True while keeping other toggles False.
    default_reg = build_solver_registry()
    arc_engine = default_reg["arc"].program_search_fn.__self__
    assert arc_engine.enable_cpu_solver is True
    assert arc_engine.enable_feedback_repair is False
    assert default_reg["cast"].cast_use_pick is False
    assert default_reg["code"].code_codet is False
    assert default_reg["math"].math_multi_calc is False

    import inspect
    from harness.pk_server import MatchSessionHandler
    assert inspect.signature(MatchSessionHandler.__init__).parameters["arc_cpu_solver"].default is True

    async def run() -> None:
        # 1. CastSolver ensemble + [PICK]
        cast_prompt = "判断角色。\n候选名单：甲、乙、丙、丁、戊、己、庚、辛、壬。"
        b_cast = ScriptedBackend(score_probs=[0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.03, 0.90])
        solvers_cast = build_solver_registry(cast_ensemble=True, cast_use_pick=True, cast_temperature=1.0)
        s_cast = QuestionSession(
            "c1", "cast", b_cast, solver=solvers_cast["cast"],
            state={"prompt": cast_prompt, "tiles": [1, 5], "image": "data:image/png;base64,ZmFrZQ=="},
            deadline_s=5.0,
        )
        cand_cast = await solvers_cast["cast"].fast(s_cast)
        assert cand_cast is not None and cand_cast.valid
        assert cand_cast.source == "cast_ensemble_fast"
        assert "agreement_3way" in cand_cast.meta
        assert "margin" in cand_cast.meta
        tile = await solvers_cast["cast"].choose_tile_async(
            s_cast, {"prompt": cast_prompt, "tiles": [1, 5], "image": "data:image/png;base64,ZmFrZQ=="}
        )
        assert tile == 9  # highest score index 8 -> tile 9

        # 2. ArcProgramSearch CPU solver fast-path (no sandbox/LLM needed)
        arc_pairs = [([[1, 2], [3, 4]], [[2, 1], [4, 3]])]
        arc_test = [[5, 6], [7, 8]]
        engine_cpu = ArcProgramSearch(enable_cpu_solver=True, enable_feedback_repair=True)
        b_arc = ScriptedBackend()
        s_arc_cpu = QuestionSession(
            "a1", "arc", b_arc,
            solver=ArcSolver(sandbox=None, program_search_fn=engine_cpu.search_programs),
            state={"prompt": ""},
            deadline_s=5.0,
        )
        cand_cpu = await engine_cpu.search_programs(s_arc_cpu, arc_pairs, arc_test)
        assert cand_cpu is not None and cand_cpu.valid
        assert cand_cpu.source == "arc_cpu_solver"
        assert cand_cpu.answer == "[[6, 5], [8, 7]]"
        assert not b_arc.seen_requests  # zero LLM calls used

        # 3. ArcProgramSearch conditional feedback repair with real SandboxPool
        # Round 1 passes Example 0 (all 0->0) and misses Example 1 (shape matches, passed >= 1 -> triggers repair).
        hard_pairs = [([[0, 0], [0, 0]], [[0, 0], [0, 0]]), ([[1, 0], [0, 0]], [[3, 0], [0, 0]])]
        hard_test = [[1, 1], [0, 0]]
        with SandboxPool(2) as pool:
            b_repair = ScriptedBackend(
                queues={
                    "[PROGRAM]": [
                        # Round 1: returns 2 instead of 3 (passes Example 0, fails Example 1 -> triggers repair)
                        "def transform(g):\n    return [[2 if c == 1 else c for c in r] for r in g]",
                        "def transform(g):\n    return [[2 if c == 1 else c for c in r] for r in g]",
                        "def transform(g):\n    return [[2 if c == 1 else c for c in r] for r in g]",
                        "def transform(g):\n    return [[2 if c == 1 else c for c in r] for r in g]",
                        # Round 2 repair: returns 3!
                        "def transform(g):\n    return [[3 if c == 1 else c for c in r] for r in g]",
                        "def transform(g):\n    return [[3 if c == 1 else c for c in r] for r in g]",
                    ]
                }
            )
            engine_rep = ArcProgramSearch(enable_cpu_solver=False, enable_feedback_repair=True)
            s_arc_rep = QuestionSession(
                "a2", "arc", b_repair,
                solver=ArcSolver(sandbox=pool, program_search_fn=engine_rep.search_programs),
                state={"prompt": "--Example 0--\nINPUT:\n[[1,0],[0,0]]\nOUTPUT:\n[[3,0],[0,0]]\n--Test Input--\n[[1,1],[0,0]]"},
                deadline_s=5.0,
            )
            cand_rep = await engine_rep.search_programs(s_arc_rep, hard_pairs, hard_test)
            assert cand_rep is not None and cand_rep.valid
            assert cand_rep.source == "arc_program_search_repair"
            assert cand_rep.meta["repaired"] is True
            assert cand_rep.answer == "[[3, 3], [0, 0]]"

            # 4. CodeSolver CodeT
            b_code = ScriptedBackend(
                queues={
                    "[CODE]": [
                        "def add(a, b):\n    return a - b",  # C0 buggy
                        "def add(a, b):\n    return a + b",  # C1 fixed
                        "def add(a, b):\n    return b + a",  # C2 fixed
                        "def add(a, b):\n    return a + b",  # C3 fixed
                    ],
                    "[TEST]": [
                        "assert add(10, 5) == 15\nassert add(0, 0) == 0",
                        "assert add(-1, 2) == 1",
                    ],
                }
            )
            solvers_code = build_solver_registry(sandbox=pool, code_codet=True)
            s_code = QuestionSession(
                "cd1", "code", b_code, solver=solvers_code["code"],
                state={
                    "prompt": "实现 add。\ndef add(a, b):",
                    "tests": ["assert add(1, 2) == 3"],
                },
                deadline_s=5.0,
            )
            cand_code = await solvers_code["code"].verify(s_code)
            assert cand_code is not None and cand_code.valid
            assert cand_code.meta["codet"] is True
            assert cand_code.meta["replaced_c0"] is True
            assert "a + b" in cand_code.answer or "b + a" in cand_code.answer

            # 5. MathSolver multi-CALC
            b_math = ScriptedBackend(
                queues={
                    "[CALC]": [
                        "result = 6 * 7",
                        "x = 6\ny = 7\nresult = x * y",
                        "result = sum([6] * 7)",
                        "result = 40 + 2",
                    ]
                }
            )
            solvers_math = build_solver_registry(sandbox=pool, math_multi_calc=True)
            s_math = QuestionSession(
                "m1", "math", b_math, solver=solvers_math["math"],
                state={"prompt": "计算 6 * 7", "hint": ""},
                deadline_s=5.0,
            )
            cand_math = await solvers_math["math"].verify(s_math)
            assert cand_math is not None and cand_math.valid
            assert cand_math.answer == "42"
            assert cand_math.meta["conflict"] is False
            assert len(s_math.math_numeric_evidence) >= 3

    asyncio.run(run())
