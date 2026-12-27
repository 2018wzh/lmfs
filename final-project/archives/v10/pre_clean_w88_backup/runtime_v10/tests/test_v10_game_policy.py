import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from harness import pk_server
from harness import v10_game_policy as g
from harness.session import Candidate
from serving.backend import GenerationRequest, VLLMBackend, dispatch_allowed


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv("V10_DEFAULT", "1")
    monkeypatch.setenv("V10_GAME_POLICY", "1")


@pytest.mark.parametrize("key", ["V10_DEFAULT", "V10_GAME_POLICY"])
def test_both_gates(key, monkeypatch):
    assert pk_server.MatchSessionHandler(None).game
    monkeypatch.setenv(key, "0")
    assert pk_server.MatchSessionHandler(None).game is None


@pytest.mark.parametrize(
    "ms,likelihood",
    [
        (12, (0.995 * 0.98, 0.85 * 0.02, 0.55 * 0.01)),
        (13, (0.995 * 0.02, 0.85 * 0.98, 0.55 * 0.99)),
        (None, (0.005, 0.15, 0.45)),
    ],
)
def test_fingerprint(ms, likelihood):
    o = g.Opponent()
    o.observe({"phase": "buzz"}, 10)
    if ms:
        for delay in (ms, 100):
            o.observe({"phase": "answer", "turn": 1, "active": "B"}, 10 + delay / 1000)
    assert o.weights == (1 / 3,) * 3
    o.resolve(
        {
            "number": 3,
            "team": "A",
            "events": [
                {"action": "correct", "team": "B"} if ms else {"action": "no_buzz"}
            ],
        }
    )
    assert o.weights == pytest.approx([x / sum(likelihood) for x in likelihood])
    w = o.weights[0]
    a, q = o.estimates(1)
    assert a == pytest.approx(
        sum(x * y for x, y in zip(o.weights, (0.995, 0.85, 0.55)))
    )
    assert q == pytest.approx(
        (4 * (w * 45 / 56 + (1 - w) * 0.85) + bool(ms)) / (4 + bool(ms))
    )


def test_blue_first_censored_but_rebound_counts():
    o = g.Opponent()
    o.observe({"phase": "buzz"}, 0)
    o.observe({"phase": "answer", "active": "A", "turn": 1}, 0.001)
    o.resolve(
        {
            "number": 1,
            "team": "A",
            "events": [{"action": x, "team": "B"} for x in ("timeout", "wrong")],
        }
    )
    assert o.weights == (1 / 3,) * 3
    assert (o.attempts, o.hits) == (1, 0)


def test_ev_endgame():
    o = g.Opponent()
    assert o.buzz(13, 0.33, -30)
    assert not o.buzz(13, 0.33, 30)
    assert all(o.buzz(i, 0, 30) for i in (14, 15))


def test_dp_bands():
    assert g.reserve_cost(0, 2) == pytest.approx(4.54539742)
    assert g.reserve_cost(0, 1) == pytest.approx(4.9126671)
    for i in range(14):
        paid = [x for x in range(101) if g.gain(i, x / 100, False) > 5]
        assert paid == list({4: range(33, 75), 6: range(34, 74)}.get(i // 2, ()))
        assert all(g.gain(i, x / 100, True) <= 5 for x in range(101))
    s = frame(
        1,
        "answer",
        number=14,
        kind="cast",
        active="A",
        picked=["A"],
        inherited="A",
        turn=2,
    )
    assert g.request_help(s, 0.5)
    assert not g.request_help(dict(s, used={"A": 2}), 0.5)
    assert not g.request_help(dict(s, picked=[]), 0.5)
    assert not g.request_help(dict(s, events=[{"action": "help", "team": "A"}]), 0.5)
    assert not g.request_help(dict(s, kind="math", number=9), 0.5)


def test_exact_stopping_rule():
    assert [g.utility(x, 0) for x in (-1, 0, 1)] == [0, 0.5, 1]
    for i in (14, 15):
        for lead in (-30, -25, -10, 0, 10, 25, 30):
            for turn in range(1, 9):
                for confidence in range(10, 36):
                    assert not g.guess(i, confidence / 100, lead, turn)
            for turn in range(1, 21):
                assert g.guess(i, 0.65, lead, turn)
            for turn in (19, 20):
                assert g.guess(i, 0, lead, turn)
        assert g.guess(i, 0.42, -30, 10)
        assert not g.guess(i, 0.14, -30, 18)
        assert g.guess(i, 0.15, -30, 18)
        assert not g.guess(i, 0.62, 25, 9)
        assert g.guess(i, 0.63, 25, 9)
        assert not g.guess(i, 0.50, 0, 10)
        assert g.guess(i, 0.51, 0, 10)
    assert not g.guess(14, 0.43, -24, 1)
    assert g.guess(14, 0.43, -25, 1)
    assert g.guess(15, 0.43, -1, 1)


def frame(rev, phase, **kw):
    return {
        "rev": rev,
        "phase": phase,
        "number": 1,
        "kind": "arc",
        "prompt": "PRIVATE",
        "team": "A",
        "online": ["A", "B"],
        "remaining": 5,
        "events": [],
        "turn": 1,
        "active": None,
    } | kw


class Socket:
    def __init__(self, script):
        self.script = script
        self.sent = []

    async def send(self, msg):
        m = json.loads(msg)
        self.sent.append((m["rev"], m["action"], m["value"]))

    async def __aiter__(self):
        async for s in self.script():
            yield json.dumps(s)


class Solver:
    async def fast(self, session):
        result = await session.call_generate(GenerationRequest("fast"))
        return Candidate(result.text, 0.95, True, "fast", time.monotonic())

    async def verify(self, session):
        await session.call_generate(GenerationRequest("verify"))


def test_ack_cache_zero_opponent_and_own_verify():
    backend = SimpleNamespace(
        generate=AsyncMock(return_value=SimpleNamespace(text="model")),
        score=AsyncMock(),
        score_continuation=AsyncMock(),
        generate_many=AsyncMock(),
    )
    h = pk_server.MatchSessionHandler(backend, solvers={"arc": Solver()})

    async def script():
        yield frame(1, "preview")
        assert ws.sent == [(1, "received", None)]
        await h._decision_task
        assert backend.generate.await_count == 1
        yield frame(2, "buzz")
        assert ws.sent[-1] == (2, "buzz", None)
        for rev in (3, 4, 5):
            yield frame(rev, "answer", active="B")
            await asyncio.sleep(0)
            assert h._decision_task is None
            assert backend.generate.await_count == 1
            for fn in (
                backend.generate_many,
                backend.score,
                backend.score_continuation,
            ):
                fn.assert_not_called()
        yield frame(6, "answer", active="A", turn=2)
        await h._decision_task
        assert ws.sent[-1] == (6, "answer", "model")
        assert [c.args[0].prompt for c in backend.generate.await_args_list] == [
            "fast",
            "verify",
        ]
        yield frame(7, "result", events=[{"action": "wrong", "team": "B"}])
        assert h.game.attempts == 0
        yield frame(8, "preview", number=2)
        assert h.game.attempts == 1
        yield frame(9, "finished", number=2)

    ws = Socket(script)
    asyncio.run(h.play(ws))

    async def reset():
        yield frame(1, "finished")

    asyncio.run(h.play(Socket(reset)))
    assert h.game.weights == (1 / 3,) * 3 and h.game.attempts == 0


@pytest.mark.parametrize("expiry", [False, True])
def test_cancel_and_drain(expiry, monkeypatch):
    monkeypatch.setenv("V8_FLEX_BUDGET", "0")
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def blocked(req):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    backend = SimpleNamespace(
        generate=AsyncMock(side_effect=blocked), cancel=AsyncMock()
    )
    h = pk_server.MatchSessionHandler(
        backend, solvers={"arc": Solver()}, submit_margin_ms=0
    )

    async def script():
        yield frame(1, "preview", remaining=0.35 if expiry else 5)
        await asyncio.wait_for(started.wait(), 1)
        if expiry:
            await asyncio.wait_for(h._decision_task, 1)
            assert stopped.is_set() and time.monotonic() < h._until
        yield frame(2, "answer", active="B")
        assert stopped.is_set() and not h.session.active_request_ids()
        backend.cancel.assert_awaited_once()
        assert backend.generate.await_count == 1

    asyncio.run(h.play(Socket(script)))


def test_stale_buzz_and_paid_help():
    backend = SimpleNamespace(
        generate=AsyncMock(return_value=SimpleNamespace(text="model"))
    )

    class Math(Solver):
        async def fast(self, session):
            await super().fast(session)
            return Candidate("1", 0.5, True, "math_fast", time.monotonic())

    h = pk_server.MatchSessionHandler(backend, solvers={"math": Math()})

    async def script():
        yield frame(1, "preview", number=15, kind="object")
        yield frame(3, "buzz", number=15, kind="object")
        assert ws.sent == [(1, "received", None)]
        yield frame(4, "answer", active="A", number=9, kind="math", used={"A": 2})
        await h._decision_task
        assert ws.sent[-1] == (4, "help", None)

    ws = Socket(script)
    asyncio.run(h.play(ws))


@pytest.mark.parametrize("mode", ["guess", "ask", "invalid"])
def test_object_public_only(mode):
    prediction = {"guess": "模型名称|0.65", "ask": "模型名称|0.04", "invalid": "bad"}
    replies = [prediction[mode], "模型问题？"]
    backend = SimpleNamespace(
        generate=AsyncMock(side_effect=[SimpleNamespace(text=x) for x in replies])
    )
    h = pk_server.MatchSessionHandler(backend)

    async def script():
        kw = {"number": 15, "kind": "object"}
        yield frame(1, "preview", **kw)
        yield frame(2, "buzz", **kw)
        yield frame(3, "answer", active="B", **kw)
        assert ws.sent[-1] == (2, "buzz", None)
        backend.generate.assert_not_called()
        events = [
            {"action": "ask", "value": "公开？", "team": "B", "turn": 1},
            {"action": "yes", "team": "B", "turn": 1},
            {"action": "ask", "value": "PRIVATE"},
        ]
        yield frame(4, "answer", active="A", turn=2, events=events, **kw)
        await h._decision_task
        assert backend.generate.await_count == 1 + (mode == "ask")
        for call in backend.generate.await_args_list:
            assert (
                "公开？" in call.args[0].prompt and "PRIVATE" not in call.args[0].prompt
            )
        assert (
            ws.sent[2:]
            == {
                "guess": [(4, "answer", "模型名称")],
                "ask": [(4, "ask", "模型问题？")],
                "invalid": [],
            }[mode]
        )

    ws = Socket(script)
    asyncio.run(h.play(ws))


def test_backend_blocks_stale_dispatch():
    async def run():
        async with VLLMBackend("mock") as backend:
            token = dispatch_allowed.set(lambda: False)
            try:
                with pytest.raises(asyncio.CancelledError):
                    await backend.generate(GenerationRequest("x"))
                with pytest.raises(asyncio.CancelledError):
                    await backend._json("/score", {})
                assert backend.request_count == 0
            finally:
                dispatch_allowed.reset(token)

    asyncio.run(run())


def test_opponent_interrupt_closes_http_stream():
    import httpx

    async def run():
        started = asyncio.Event()
        closed = asyncio.Event()

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                started.set()
                await asyncio.Event().wait()
                yield b""

            async def aclose(self):
                closed.set()

        async def respond(request):
            return httpx.Response(200, stream=Stream())

        async with VLLMBackend(
            "mock", transport=httpx.MockTransport(respond)
        ) as backend:
            handler = pk_server.MatchSessionHandler(backend, solvers={"arc": Solver()})

            async def script():
                yield frame(1, "preview")
                await asyncio.wait_for(started.wait(), 1)
                yield frame(2, "answer", active="B")
                assert closed.is_set()
                assert not backend._streams and not backend._active
                yield frame(3, "answer", active="B")
                await asyncio.sleep(0)
                assert backend.request_count == 1

            await handler.play(Socket(script))

    asyncio.run(run())
