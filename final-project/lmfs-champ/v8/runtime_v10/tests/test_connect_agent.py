import asyncio
import json

import pytest

try:
    from websockets.asyncio.server import serve
except ImportError:
    from websockets import serve

import connect_agent as client


async def exercise(judge, *, protocols=None, sleep=asyncio.sleep):
    async with serve(judge, "127.0.0.1", 0, subprotocols=protocols) as server:
        port = server.sockets[0].getsockname()[1]
        args = client.parse_args(["--judge-ip", "127.0.0.1", "--judge-port", str(port)])
        await asyncio.wait_for(client.run(args, object(), None, sleep=sleep), 5)


def test_missing_protocol():
    frames = []

    async def judge(ws):
        async for frame in ws:
            frames.append(frame)

    with pytest.raises(RuntimeError, match="裁判未启用主动接入"):
        asyncio.run(exercise(judge))
    assert not frames


class StopTest(Exception):
    pass


def test_real_v8_play_and_rotate(capsys, monkeypatch):
    handshakes, replies, paths = [], [], []

    async def judge(ws):
        paths.append((ws.subprotocol, getattr(ws, "request", ws).path))
        handshakes.append(json.loads(await ws.recv()))
        if len(handshakes) == 2:
            await ws.close(1011)
            return
        await ws.send(json.dumps({"code": "ABC123"}))
        await ws.send(json.dumps(dict(phase="preview", rev=1, number=1, paused=True)))
        replies.append(json.loads(await ws.recv()))
        await ws.send(
            json.dumps(
                dict(
                    phase="buzz",
                    rev=2,
                    number=1,
                    kind="math",
                    prompt="1+1",
                    remaining=1,
                    team="A",
                    online=["A", "B"],
                )
            )
        )
        # Without an eligible candidate the clean agent must not force a buzz.
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(ws.recv(), 0.25)
        await ws.send(json.dumps(dict(phase="preview", rev=3, number=2, paused=True)))
        replies.append(json.loads(await ws.recv()))
        await ws.close(1000)

    async def stop(delay):
        assert delay == 1
        raise StopTest

    with pytest.raises(StopTest):
        asyncio.run(exercise(judge, protocols=["lmfs.v1"], sleep=stop))
    assert paths == [("lmfs.v1", "/api/agent-connect")] * 2
    assert all(set(h) == {"resume"} and len(h["resume"]) == 43 for h in handshakes)
    assert handshakes[0] != handshakes[1]
    assert replies == [
        dict(action="received", rev=1, value=None),
        dict(action="received", rev=3, value=None),
    ]
    out = capsys.readouterr().out
    assert "竞技场连接码 ABC123 （仅交给本局裁判）" in out
    assert "本局连接结束，正在领取新连接码" in out
    assert handshakes[0]["resume"] not in out


def test_resume_backoff(monkeypatch):
    keys, delays = [], []
    from types import SimpleNamespace

    monkeypatch.setattr(client, "time", SimpleNamespace(monotonic=lambda: 11 if len(keys) == 7 else 0))

    async def judge(ws):
        keys.append(json.loads(await ws.recv())["resume"])
        await ws.send(json.dumps({"code": "retry"}))
        await ws.close(1011)

    async def record(delay):
        delays.append(delay)
        if len(delays) == 7:
            raise StopTest

    with pytest.raises(StopTest):
        asyncio.run(exercise(judge, protocols=["lmfs.v1"], sleep=record))
    assert delays == [1, 2, 4, 8, 10, 10, 1]
    assert len(keys) == 7 and len(set(keys)) == 1


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--judge-ip", "::1"],
        ["--judge-ip", "localhost"],
        ["--judge-ip", "127.0.0.1", "--judge-port", "0"],
        ["--judge-ip", "127.0.0.1", "--judge-port", "65536"],
    ],
)
def test_invalid_cli(flags):
    with pytest.raises(SystemExit):
        client.parse_args(flags)


def test_clean_policy(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from harness.solvers import ObjectSolver
    from harness.pk_server import MatchSessionHandler

    handler = MatchSessionHandler(object())
    handler._send = AsyncMock()
    for kind in ("math", "cast"):
        asyncio.run(handler._submit(None, dict(kind=kind, rev=1), None, None, "test"))
    handler._send.assert_not_called()
    for raw, mode in (("测试问题？", "ask"), ("测试名称", "guess"), ("", None)):
        session = SimpleNamespace(
            state={},
            excluded_answers=set(),
            is_excluded=lambda _: False,
            call_generate=AsyncMock(return_value=SimpleNamespace(text=raw)),
        )
        result = asyncio.run(ObjectSolver().fast(session))
        session.call_generate.assert_awaited_once()
        if mode:
            assert result.answer == raw and result.meta["mode"] == mode
        else:
            assert result is None
