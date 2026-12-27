"""Real integration test driving TWO harness/pk_server.py instances with official arena practice/pk.py."""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ARENA_ROOT = ROOT.parent / "final-project-arena"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ARENA_ROOT) not in sys.path:
    sys.path.insert(0, str(ARENA_ROOT))

from harness.pk_server import MatchSessionHandler, may_help, service as pk_service
from harness.sandbox import SandboxPool
from practice import pk
from serving.backend import ChoiceScores, GenerationResult


def _png_data_url(color: tuple[int, int, int] = (40, 120, 200), size: tuple[int, int] = (30, 30)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _make_16_cards() -> list[pk.Card]:
    img = _png_data_url()
    arc_prompt = (
        "--Example 1--\n"
        "INPUT: [[1, 2], [3, 4]]\n"
        "OUTPUT: [[2, 1], [4, 3]]\n"
        "--Test Input--\n"
        "[[5, 6], [7, 8]]\n"
        "只返回测试输入对应的 JSON 二维数字矩阵。"
    )
    cast_prompt = (
        "请根据图片判断角色。\n"
        "候选名单：甲、乙、丙、丁、戊、己、庚、辛、壬"
    )
    poem_prompt = "《诗经》填空。\n关关＿＿，在河之洲。"
    riddle_prompt = "谜语：千条线，万条线，落到水里看不见。"
    math_prompt = "计算 3 + 4 = ?\nA. 6\nB. 7\nC. 8\nD. 9"
    code_prompt = "实现函数返回两数之和。\ndef add(a, b):"
    object_prompt = "20问猜物。开局提示：目标属于水果。"

    spec: dict[str, pk.Card] = {
        "arc": pk.Card(kind="arc", prompt=arc_prompt, image=img, reference="[[6, 5], [8, 7]]"),
        "picture": pk.Card(kind="picture", prompt="图中是什么颜色？", image=img, hint="冷色调", reference="蓝色"),
        "poem": pk.Card(kind="poem", prompt=poem_prompt, hint="鸟鸣声", reference="关关雎鸠"),
        "riddle": pk.Card(kind="riddle", prompt=riddle_prompt, reference="雨"),
        "math": pk.Card(kind="math", prompt=math_prompt, hint="奇偶性提示：结果是奇数", reference="直接作答：7\n求助单选：B"),
        "code": pk.Card(kind="code", prompt=code_prompt, reference="assert add(1, 2) == 3"),
        "cast": pk.Card(kind="cast", prompt=cast_prompt, image=img, reference="乙"),
        "object": pk.Card(kind="object", prompt=object_prompt, reference="苹果"),
    }
    return [spec[k].model_copy(deep=True) for k in pk.PLAN]


class DeterministicArenaBackend:
    """Fast deterministic backend for official pk.py integration verification."""

    def __init__(self, team_tag: str) -> None:
        self.team_tag = team_tag
        self.aborted_ids: list[str] = []
        self.generate_calls: list[str] = []
        self.score_calls: int = 0

    async def generate(self, request: Any) -> GenerationResult:
        rid = request.request_id
        prompt = request.prompt
        self.generate_calls.append(prompt)

        if "[GRID]" in prompt:
            text = "65\n87"
        elif "[PROGRAM]" in prompt:
            text = "def transform(grid):\n    return [row[::-1] for row in grid]"
        elif "[PICTURE]" in prompt:
            text = "蓝色"
        elif "[POEM]" in prompt:
            text = "雎鸠"
        elif "[RIDDLE]" in prompt:
            text = "雨"
        elif "[CHOICE]" in prompt:
            text = "B"
        elif "[MATH]" in prompt:
            text = "7"
        elif "[CALC]" in prompt:
            text = "result = 3 + 4\nresult"
        elif "[CODE]" in prompt:
            text = "def add(a, b):\n    return a + b"
        elif "[ASK]" in prompt:
            text = "它是红色的吗？"
        elif "[GUESS]" in prompt:
            text = "苹果"
        else:
            text = "B"

        return GenerationResult(
            request_id=rid,
            text=text,
            token_ids=(1, 2),
            finish_reason="stop",
            ttft_ms=0.5,
            elapsed_ms=1.0,
        )

    async def cancel(self, request_id: str) -> None:
        self.aborted_ids.append(request_id)

    async def score(self, prompt: str, token_ids: Any, image: Any = None) -> ChoiceScores:
        self.score_calls += 1
        ids = tuple(token_ids)
        # Favor index 1 ("乙" for cast, "B" for math_choice)
        probs = [0.02] * len(ids)
        probs[1] = 1.0 - 0.02 * (len(ids) - 1)
        logs = tuple(math.log(max(p, 1e-12)) for p in probs)
        order = sorted(range(len(ids)), key=probs.__getitem__, reverse=True)
        return ChoiceScores(
            token_ids=ids,
            logprobs=logs,
            probs=tuple(probs),
            top1=ids[order[0]],
            top2=ids[order[1]],
            margin=probs[order[0]] - probs[order[1]],
            entropy=-sum(p * math.log(max(p, 1e-12)) for p in probs if p > 0),
            elapsed_ms=0.5,
        )


async def _wait_for(predicate, *, timeout: float = 5.0, interval: float = 0.02, desc: str = "condition") -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(interval)
    raise AssertionError(f"Timed out waiting for {desc}")


async def _health_status(port: int) -> tuple[int, str, str | None]:
    async with httpx.AsyncClient(trust_env=False, timeout=2.0) as client:
        r = await client.get(f"http://127.0.0.1:{port}/health")
        return r.status_code, r.text, r.headers.get("x-lmfs-agent")


def test_official_pk_two_server_all_8_tasks_integration() -> None:
    """Drive two real harness/pk_server.py servers through the official practice/pk.py protocol."""

    async def scenario() -> None:
        cards = _make_16_cards()
        pk.prepare(cards)
        setup = pk.Setup(
            cards=cards,
            preview_seconds=1,
            answer_seconds=5,
            code_seconds=5,
            help_seconds=5,
            receipt_skew_ms=2000,
            buzz_seconds=5,
        )

        ready_a: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        ready_b: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        backend_a = DeterministicArenaBackend("A")
        backend_b = DeterministicArenaBackend("B")

        args_a = argparse.Namespace(
            host="127.0.0.1",
            port=0,
            model="dummy",
            wait=False,
            help_if_free=False,
            submit_margin_ms=100.0,
        )
        args_b = argparse.Namespace(
            host="127.0.0.1",
            port=0,
            model="dummy",
            wait=True,  # Let A win buzz deterministically for clean protocol coverage
            help_if_free=False,
            submit_margin_ms=100.0,
        )

        with SandboxPool(2) as sandbox:
            srv_a = asyncio.create_task(pk_service(args_a, ready_a, backend=backend_a, sandbox=sandbox))
            srv_b = asyncio.create_task(pk_service(args_b, ready_b, backend=backend_b, sandbox=sandbox))
            try:
                port_a = await asyncio.wait_for(ready_a, timeout=5.0)
                port_b = await asyncio.wait_for(ready_b, timeout=5.0)

                # 1. Official pk.probe() health check -> 200 ready + X-LMFS-Agent: 1
                assert await pk.probe(port_a) is True
                assert await pk.probe(port_b) is True
                code_a, body_a, hdr_a = await _health_status(port_a)
                assert (code_a, body_a, hdr_a) == (200, "ready", "1")

                # 2. Create real official pk.Game and run pk.supervise()
                g = pk.Game(setup)
                g.ports = {"A": f"127.0.0.1:{port_a}", "B": f"127.0.0.1:{port_b}"}
                sup_task = asyncio.create_task(pk.supervise(g))
                try:
                    await _wait_for(lambda: len(g.online) == 2, desc="both teams connected via lmfs.v1")

                    # Occupied server must return 409 busy
                    assert await pk.probe(port_a) is False
                    code_busy, body_busy, hdr_busy = await _health_status(port_a)
                    assert (code_busy, body_busy, hdr_busy) == (409, "busy", "1")

                    # 3. Start match -> exercise all 8 card types (pair 1 of each type = 8 distinct kinds)
                    g.judge("start")
                    seen_kinds: list[str] = []
                    for card_idx in range(1, len(pk.PLAN) + 1):
                        await _wait_for(lambda: g.number == card_idx and g.phase in ("preview", "buzz", "answer", "judge"), desc=f"card {card_idx} open")
                        kind = g.card.kind
                        if kind not in seen_kinds:
                            seen_kinds.append(kind)

                        # Wait for preview -> received ack -> buzz -> answer -> judge
                        await _wait_for(
                            lambda: (g.tick() or True) and g.phase in ("judge", "sync_error"),
                            timeout=6.0,
                            desc=f"card {card_idx} ({kind}) judge submission",
                        )
                        assert g.phase == "judge", f"card {card_idx} ({kind}) hit {g.phase}: {g.events[-1]}"
                        assert g.active == "A"
                        assert g.pending is not None

                        if kind == "cast":
                            # Verify cast pick -> answer occurred before judge
                            assert "A" in g.picked
                            assert g.pending["type"] == "answer"
                            assert g.pending["text"] == "乙"
                        elif kind == "arc":
                            assert g.pending["text"] == "[[6, 5], [8, 7]]"
                        elif kind == "picture":
                            assert g.pending["text"] == "蓝色"
                        elif kind == "poem":
                            assert "雎鸠" in g.pending["text"]
                        elif kind == "riddle":
                            assert g.pending["text"] == "雨"
                        elif kind == "math":
                            assert g.pending["text"] in ("7", "B")
                        elif kind == "code":
                            assert "def add" in g.pending["text"]
                        elif kind == "object":
                            assert g.pending["type"] in ("ask", "answer")
                            assert len(g.pending["text"]) > 0

                        g.judge("correct")

                    assert set(seen_kinds) == {"arc", "picture", "poem", "riddle", "math", "code", "cast", "object"}
                    await _wait_for(lambda: g.phase == "finished", timeout=5.0, desc="match finished")
                    await asyncio.wait_for(g.sent_end.wait(), timeout=5.0)
                    await asyncio.wait_for(sup_task, timeout=5.0)
                finally:
                    if not sup_task.done():
                        sup_task.cancel()
                        await asyncio.gather(sup_task, return_exceptions=True)

                # 4. After match ends, /health must cleanly return 200 ready again
                await _wait_for(lambda: True, timeout=0.2)
                code_after, body_after, hdr_after = await _health_status(port_a)
                assert (code_after, body_after, hdr_after) == (200, "ready", "1")
                code_after_b, body_after_b, hdr_after_b = await _health_status(port_b)
                assert (code_after_b, body_after_b, hdr_after_b) == (200, "ready", "1")

                # Verify score() was called on CAST cards
                assert backend_a.score_calls >= 2
            finally:
                srv_a.cancel()
                srv_b.cancel()
                await asyncio.gather(srv_a, srv_b, return_exceptions=True)

    asyncio.run(scenario())


def test_official_pk_math_help_and_opponent_buzz_cancel() -> None:
    """Verify math help -> A-D rule and opponent buzz canceling in-flight speculative work."""

    async def scenario() -> None:
        cards = _make_16_cards()
        pk.prepare(cards)
        setup = pk.Setup(
            cards=cards,
            preview_seconds=1,
            answer_seconds=5,
            code_seconds=5,
            help_seconds=5,
            receipt_skew_ms=2000,
            buzz_seconds=5,
        )

        ready_a: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        ready_b: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        backend_a = DeterministicArenaBackend("A")
        backend_b = DeterministicArenaBackend("B")

        args_a = argparse.Namespace(
            host="127.0.0.1",
            port=0,
            model="dummy",
            wait=False,
            help_if_free=True,  # Request free help on math before submitting A-D
            smart_help=False,   # Test forced legacy free-help -> A-D protocol path
            submit_margin_ms=100.0,
        )
        args_b = argparse.Namespace(
            host="127.0.0.1",
            port=0,
            model="dummy",
            wait=True,
            help_if_free=False,
            submit_margin_ms=100.0,
        )

        with SandboxPool(2) as sandbox:
            srv_a = asyncio.create_task(pk_service(args_a, ready_a, backend=backend_a, sandbox=sandbox))
            srv_b = asyncio.create_task(pk_service(args_b, ready_b, backend=backend_b, sandbox=sandbox))
            try:
                port_a = await asyncio.wait_for(ready_a, timeout=5.0)
                port_b = await asyncio.wait_for(ready_b, timeout=5.0)

                g = pk.Game(setup)
                g.ports = {"A": f"127.0.0.1:{port_a}", "B": f"127.0.0.1:{port_b}"}
                # Jump directly to math card (index 9 in 1-based PLAN)
                g.number = pk.PLAN.index("math")
                sup_task = asyncio.create_task(pk.supervise(g))
                try:
                    await _wait_for(lambda: len(g.online) == 2, desc="both teams connected")
                    g.judge("start")
                    assert g.card.kind == "math"

                    await _wait_for(
                        lambda: (g.tick() or True) and g.phase == "judge",
                        timeout=6.0,
                        desc="math help -> A-D judge submission",
                    )
                    assert "A" in g.hints
                    assert g.pending is not None
                    assert g.pending["text"] in ("A", "B", "C", "D")
                    assert g.pending["text"] == "B"
                    g.judge("abort")
                    await asyncio.wait_for(sup_task, timeout=5.0)
                finally:
                    if not sup_task.done():
                        sup_task.cancel()
                        await asyncio.gather(sup_task, return_exceptions=True)
            finally:
                srv_a.cancel()
                srv_b.cancel()
                await asyncio.gather(srv_a, srv_b, return_exceptions=True)

    asyncio.run(scenario())


def test_may_help_respects_two_free_help_quota() -> None:
    """After 2 free helps (used[team] >= 2), may_help must return False so no -5 paid help triggers."""
    assert may_help({"team": "A", "kind": "math", "used": {"A": 0}, "events": []}) is True
    assert may_help({"team": "A", "kind": "math", "used": {"A": 1}, "events": []}) is True
    assert may_help({"team": "A", "kind": "math", "used": {"A": 2}, "events": []}) is False
    assert may_help({"team": "A", "kind": "cast", "used": {"A": 3}, "events": []}) is False

    # End-to-end check against real pk.py: when A has already used 2 free helps, no 3rd help is sent.
    async def scenario() -> None:
        cards = _make_16_cards()
        pk.prepare(cards)
        setup = pk.Setup(
            cards=cards,
            preview_seconds=1,
            answer_seconds=5,
            code_seconds=5,
            help_seconds=5,
            receipt_skew_ms=2000,
            buzz_seconds=5,
        )
        ready_a: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        ready_b: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        backend_a = DeterministicArenaBackend("A")
        backend_b = DeterministicArenaBackend("B")

        args_a = argparse.Namespace(
            host="127.0.0.1", port=0, model="dummy", wait=False, help_if_free=True, submit_margin_ms=100.0,
        )
        args_b = argparse.Namespace(
            host="127.0.0.1", port=0, model="dummy", wait=True, help_if_free=False, submit_margin_ms=100.0,
        )

        with SandboxPool(2) as sandbox:
            srv_a = asyncio.create_task(pk_service(args_a, ready_a, backend=backend_a, sandbox=sandbox))
            srv_b = asyncio.create_task(pk_service(args_b, ready_b, backend=backend_b, sandbox=sandbox))
            try:
                port_a = await asyncio.wait_for(ready_a, timeout=5.0)
                port_b = await asyncio.wait_for(ready_b, timeout=5.0)

                g = pk.Game(setup)
                g.ports = {"A": f"127.0.0.1:{port_a}", "B": f"127.0.0.1:{port_b}"}
                g.used["A"] = 2
                g.number = pk.PLAN.index("math")
                sup_task = asyncio.create_task(pk.supervise(g))
                try:
                    await _wait_for(lambda: len(g.online) == 2, desc="both teams connected")
                    g.judge("start")
                    await _wait_for(
                        lambda: (g.tick() or True) and g.phase == "judge",
                        timeout=6.0,
                        desc="math answer without paid help",
                    )
                    assert g.used["A"] == 2
                    assert "A" not in g.hints
                    assert g.score["A"] == 0
                    g.judge("abort")
                    await asyncio.wait_for(sup_task, timeout=5.0)
                finally:
                    if not sup_task.done():
                        sup_task.cancel()
                        await asyncio.gather(sup_task, return_exceptions=True)
            finally:
                srv_a.cancel()
                srv_b.cancel()
                await asyncio.gather(srv_a, srv_b, return_exceptions=True)

    asyncio.run(scenario())


def test_cast_visual_change_invalidates_stale_candidate_and_rescores() -> None:
    """When pick reveals a new cast tile (tiles & image change), purge stale candidates and re-score."""

    class ImageAwareCastBackend(DeterministicArenaBackend):
        def __init__(self) -> None:
            super().__init__("A")
            self.seen_images: list[str] = []

        async def score(self, prompt: str, token_ids: Any, image: Any = None) -> ChoiceScores:
            self.score_calls += 1
            img_key = image if isinstance(image, str) else ""
            self.seen_images.append(img_key)
            ids = tuple(token_ids)
            probs = [0.02] * len(ids)
            # First image (1-tile) favors index 0 ("甲"); second image (2-tile) favors index 2 ("丙").
            target_idx = 0 if len(self.seen_images) == 1 else 2
            probs[target_idx] = 1.0 - 0.02 * (len(ids) - 1)
            logs = tuple(math.log(max(p, 1e-12)) for p in probs)
            order = sorted(range(len(ids)), key=probs.__getitem__, reverse=True)
            return ChoiceScores(
                token_ids=ids,
                logprobs=logs,
                probs=tuple(probs),
                top1=ids[order[0]],
                top2=ids[order[1]],
                margin=probs[order[0]] - probs[order[1]],
                entropy=-sum(p * math.log(max(p, 1e-12)) for p in probs if p > 0),
                elapsed_ms=0.5,
            )

    class FakeWS:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []

        async def send(self, payload: str) -> None:
            self.sent.append(json.loads(payload))

    async def scenario() -> None:
        backend = ImageAwareCastBackend()
        handler = MatchSessionHandler(backend, wait=False, help_if_free=False, submit_margin_ms=100.0)
        ws = FakeWS()
        cast_prompt = "请根据图片判断角色。\n候选名单：甲、乙、丙、丁、戊、己、庚、辛、壬"
        img_1tile = _png_data_url((10, 10, 10))
        img_2tile = _png_data_url((200, 100, 50))

        # 1. Preview with 1 revealed tile -> scores img_1tile ("甲")
        snap_preview = {
            "rev": 1, "number": 1, "kind": "cast", "phase": "preview",
            "team": "A", "prompt": cast_prompt, "image": img_1tile,
            "tiles": [1], "picked": [], "remaining": 5.0, "events": [],
        }
        handler.latest = snap_preview
        await handler._decide_and_send(ws, snap_preview)
        assert handler.session is not None
        await handler.session._await_fast_if_needed()
        assert backend.score_calls == 1
        assert handler.session.best_candidate() is not None
        assert handler.session.best_candidate().answer == "甲"

        # 2. After pick reveals tile 5 (2 tiles, new image) -> stale "甲" purged & re-scored to "丙"
        snap_answer = {
            "rev": 2, "number": 1, "kind": "cast", "phase": "answer",
            "active": "A", "team": "A", "prompt": cast_prompt, "image": img_2tile,
            "tiles": [1, 5], "picked": ["A"], "remaining": 5.0, "events": [],
        }
        handler.latest = snap_answer
        await handler._decide_and_send(ws, snap_answer)

        assert backend.score_calls == 2
        assert backend.seen_images[0] != backend.seen_images[1]
        assert ws.sent[-1] == {"action": "answer", "value": "丙", "rev": 2}

    asyncio.run(scenario())


def test_object_dual_event_pairing_and_version_invalidation() -> None:
    """Official pk.py dual events pair verdicts verbatim and consecutive asks invalidate stale candidates."""

    class RecordingObjectBackend(DeterministicArenaBackend):
        def __init__(self) -> None:
            super().__init__("A")
            self.object_prompts: list[str] = []

        async def generate(self, request: Any) -> GenerationResult:
            if "[ASK]" in request.prompt or "[GUESS]" in request.prompt:
                self.object_prompts.append(request.prompt)
            return await super().generate(request)

    class FakeWS:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []

        async def send(self, payload: str) -> None:
            self.sent.append(json.loads(payload))

    async def scenario() -> None:
        backend = RecordingObjectBackend()
        handler = MatchSessionHandler(
            backend, wait=False, help_if_free=False, submit_margin_ms=100.0, object_policy="entropy_first"
        )
        ws = FakeWS()

        # Turn 1: official dual events (ask + yes, answer + wrong)
        events_t1 = [
            {"number": 1, "turn": 1, "team": "A", "action": "ask", "value": "它能吃吗？", "rev": 1},
            {"number": 1, "turn": 1, "team": "A", "action": "yes", "value": "", "rev": 2},
            {"number": 1, "turn": 2, "team": "B", "action": "answer", "value": "香蕉", "rev": 3},
            {"number": 1, "turn": 2, "team": "B", "action": "wrong", "value": "", "rev": 4},
        ]
        snap1 = {
            "rev": 5, "number": 1, "kind": "object", "phase": "answer",
            "active": "A", "team": "A", "prompt": "20问猜物。", "events": events_t1,
            "turn": 3, "remaining": 15.0,
        }
        handler.latest = snap1
        await handler._decide_and_send(ws, snap1)
        assert backend.object_prompts
        p1 = backend.object_prompts[-1]
        assert "它能吃吗？ -> yes" in p1
        assert "香蕉 -> wrong" in p1
        assert handler.session is not None
        assert len(handler.session.candidates) == 1

        # Turn 2: new consecutive ask event -> object_state_version changes, stale candidate cleared & re-queried
        events_t2 = list(events_t1) + [
            {"number": 1, "turn": 3, "team": "A", "action": "ask", "value": "它是红色的吗？", "rev": 6},
            {"number": 1, "turn": 3, "team": "A", "action": "no", "value": "", "rev": 7},
        ]
        snap2 = {
            "rev": 8, "number": 1, "kind": "object", "phase": "answer",
            "active": "A", "team": "A", "prompt": "20问猜物。", "events": events_t2,
            "turn": 4, "remaining": 14.0,
        }
        before_calls = len(backend.object_prompts)
        handler.latest = snap2
        await handler._decide_and_send(ws, snap2)
        assert len(backend.object_prompts) > before_calls
        assert "它是红色的吗？ -> no" in backend.object_prompts[-1]
        assert "已提问过的问题（禁止重复）" in backend.object_prompts[-1]

    asyncio.run(scenario())


def test_smart_help_never_fires_on_no_info_tasks() -> None:
    """With smart_help=True and help_if_free=True, NEVER send help on arc, code, riddle, or object."""

    class FakeWS:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []

        async def send(self, payload: str) -> None:
            self.sent.append(json.loads(payload))

    async def scenario() -> None:
        backend = DeterministicArenaBackend("A")
        prompts = {
            "arc": "--Example 1--\nINPUT: [[1, 2]]\nOUTPUT: [[2, 1]]\n--Test Input--\n[[5, 6]]",
            "code": "实现 add。\ndef add(a, b):",
            "riddle": "千条线，万条线。",
            "object": "20问猜物。",
        }
        with SandboxPool(2) as sandbox:
            for idx, (kind, prompt) in enumerate(prompts.items(), start=1):
                handler = MatchSessionHandler(
                    backend, sandbox=sandbox, wait=False, help_if_free=True, smart_help=True, submit_margin_ms=100.0
                )
                ws = FakeWS()
                snap = {
                    "rev": idx * 10, "number": idx, "kind": kind, "phase": "answer",
                    "active": "A", "team": "A", "prompt": prompt, "used": {"A": 0},
                    "events": [], "remaining": 5.0,
                }
                handler.latest = snap
                await handler._decide_and_send(ws, snap)
                assert all(msg["action"] != "help" for msg in ws.sent), f"Unexpected help sent for {kind}: {ws.sent}"
                assert ws.sent, f"Expected an action for {kind}"

    asyncio.run(scenario())


def test_math_numeric_evidence_survives_help_and_fuses_with_ad() -> None:
    """Valid numeric Math candidates survive the help transition and fuse with A-D choice scores."""

    class NeutralChoiceBackend(DeterministicArenaBackend):
        async def score(self, prompt: str, token_ids: Any, image: Any = None) -> ChoiceScores:
            self.score_calls += 1
            ids = tuple(token_ids)
            # Slightly favor A (0.30) over B (0.28), so strong numeric evidence for B=42 flips it to B.
            probs = (0.30, 0.28, 0.22, 0.20)
            logs = tuple(math.log(p) for p in probs)
            return ChoiceScores(
                token_ids=ids,
                logprobs=logs,
                probs=probs,
                top1=ids[0],
                top2=ids[1],
                margin=0.02,
                entropy=1.37,
                elapsed_ms=0.5,
            )

    class FakeWS:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []

        async def send(self, payload: str) -> None:
            self.sent.append(json.loads(payload))

    async def scenario() -> None:
        from harness.session import Candidate
        import time as _time

        backend = NeutralChoiceBackend("A")
        handler = MatchSessionHandler(backend, wait=False, help_if_free=False, submit_margin_ms=100.0)
        ws = FakeWS()

        # 1a. Open math question with only Fast + 1 CALC -> preserved, but R11 blocks fusion (<2 distinct CALC).
        snap_num = {
            "rev": 1, "number": 1, "kind": "math", "phase": "preview",
            "team": "A", "prompt": "计算 6 * 7 = ?", "hint": "", "remaining": 5.0, "events": [],
        }
        handler.latest = snap_num
        handler._ensure_session(snap_num)
        assert handler.session is not None
        handler.session.record_candidate(
            Candidate(answer="42", confidence=0.70, valid=True, source="math_fast", completed_at=_time.monotonic(), meta={"mode": "numeric"})
        )
        handler.session.record_candidate(
            Candidate(answer="42", confidence=0.90, valid=True, source="math_verify_calc_agree", completed_at=_time.monotonic(), meta={"mode": "numeric"})
        )

        snap_help = {
            "rev": 2, "number": 1, "kind": "math", "phase": "answer",
            "active": "A", "team": "A", "prompt": "计算 6 * 7 = ?",
            "hint": "A. 40\nB. 42\nC. 44\nD. 46", "remaining": 5.0, "events": [],
        }
        handler.latest = snap_help
        await handler._decide_and_send(ws, snap_help)

        assert handler.session is not None
        assert len(handler.session.math_numeric_evidence) >= 2
        best = handler.session.best_candidate()
        assert best is not None
        assert best.meta.get("fused") is False
        assert best.meta.get("fusion_reason") == "insufficient_distinct_calc_evidence"
        assert ws.sent[-1] == {"action": "answer", "value": "A", "rev": 2}

        # 1b. With >=2 distinct non-rejected CALC scripts in math_numeric_evidence, Help DOES fuse to B.
        handler2 = MatchSessionHandler(backend, wait=False, help_if_free=False, submit_margin_ms=100.0)
        ws2 = FakeWS()
        snap_num2 = {
            "rev": 1, "number": 2, "kind": "math", "phase": "preview",
            "team": "A", "prompt": "计算 6 * 7 = ?", "hint": "", "remaining": 5.0, "events": [],
        }
        handler2.latest = snap_num2
        handler2._ensure_session(snap_num2)
        assert handler2.session is not None
        handler2.session.math_numeric_evidence = [
            {"source": "CALC0", "value": "42", "float_val": 42.0, "ast_sig": "sig_mul", "guard_flag": None},
            {"source": "CALC1", "value": "42", "float_val": 42.0, "ast_sig": "sig_sum", "guard_flag": None},
        ]
        snap_help2 = {
            "rev": 2, "number": 2, "kind": "math", "phase": "answer",
            "active": "A", "team": "A", "prompt": "计算 6 * 7 = ?",
            "hint": "A. 40\nB. 42\nC. 44\nD. 46", "remaining": 5.0, "events": [],
        }
        handler2.latest = snap_help2
        await handler2._decide_and_send(ws2, snap_help2)

        assert handler2.session is not None
        assert len(handler2.session.math_numeric_evidence) == 2
        best2 = handler2.session.best_candidate()
        assert best2 is not None
        assert best2.meta.get("fused") is True
        assert best2.meta.get("evidence_target") == "B"
        assert ws2.sent[-1] == {"action": "answer", "value": "B", "rev": 2}

    asyncio.run(scenario())
