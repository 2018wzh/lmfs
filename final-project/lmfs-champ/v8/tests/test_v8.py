import asyncio
import json
import os
import sys
import time
from fractions import Fraction
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from harness import checks_v8 as checks, hybrid_decision as hd, native_gate, native_turn
from harness.v8 import on
from harness.arc_dsl_v8 import solve_arc_cpu, invariant_choice
from harness.arc_search import ArcProgramSearch, duplicate_program
from harness.session import QuestionSession, Candidate
from harness.solvers import PictureSolver, RiddleSolver, CastSolver
from harness.object_policy import ObjectPolicy, binary_question
from harness.pk_server import MatchSessionHandler
from serving.backend import GenerationRequest, VLLMBackend, subject_scope


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    for key in tuple(os.environ):
        if key.startswith(("V8_", "V82_")):
            monkeypatch.delenv(key)


def session(kind="math", backend=None, **kw):
    return QuestionSession(
        "synthetic",
        kind,
        backend,
        state=dict(kind=kind, prompt="", team="A", **kw),
        deadline_s=10,
    )


def test_control(monkeypatch):
    assert on("MATH_V2")
    monkeypatch.setenv("V8_DEFAULT", "0")
    assert not on("MATH_V2")
    monkeypatch.setenv("V8_MATH_V2", "1")
    assert on("MATH_V2") and not on("CODE_V2")


@pytest.mark.parametrize(
    "q,a,ok",
    [
        ("2x+3=11", 4, True),
        ("0x+1=1", 0, False),
        ("1km=多少m", 1000, True),
        ("1kg=多少m", 1000, False),
        ("共有8个，卖出3个，还剩多少个？", 5, True),
        ("2x+3=11", 5, False),
    ],
)
def test_backcheck(q, a, ok):
    assert checks.backcheck(q, a) == ok


def test_fractions():
    assert (
        checks.representative("0.3333333333333333", Fraction(1, 3)) == "0." + "3" * 30
    )
    assert checks.representative("0.333333", Fraction(1, 3)) == "0.333333"
    assert checks.signature("a=2;result=a+1") == checks.signature("b=2.0;result=b+1")
    assert checks.signature("result=min(a)") != checks.signature("result=max(a)")


def test_native():
    s = session()
    s.state["prompt"] = "3x+2=11"
    base = dict(conflict=True, chosen="5", clusters=[dict(value="5"), dict(value="4")])
    with patch.object(
        native_gate, "solve", AsyncMock(return_value=NS(state="closed", answer="3"))
    ):
        assert asyncio.run(native_gate.math(s, base, "5"))["chosen"] == "3"
        assert (
            asyncio.run(native_gate.math(s, dict(base, facts_verified=True), "5"))[
                "chosen"
            ]
            == "5"
        )
    assert (
        native_turn.parse(
            None, NS(token_ids=[native_turn.OPEN, 1, native_turn.CLOSE, 2])
        )[0]
        is None
    )
    assert native_turn.parse(None, NS(token_ids=[1, 2]))[0] is None


@pytest.mark.parametrize(
    "q,a",
    [
        ("猜一个成语", "猫"),
        ("猜人名", "233"),
        ("答案共两句", "一"),
        ("第二个字是山", "火水"),
        ("只填数字", "三"),
        ("「山水山」中有几个「山」", "1"),
    ],
)
def test_constraints(q, a):
    assert not checks.valid_short(q, a)


def test_code():
    assert checks.code_error("def f(x):\n if x:return x", "", "f") == "fallthrough"
    assert (
        checks.code_error("def f(x):return sorted(x)", "禁止使用sorted", "f")
        == "forbidden"
    )
    assert not checks.code_error("def f(x):return x", "禁止使用sorted", "f")
    assert not checks.check_assert("assert f(-1)==1", "正整数")
    assert not checks.check_assert("assert f([[1],[]])==1", "矩阵")
    assert not checks.check_assert("assert f([2,1])==[1,1]", "重新排列")
    assert not checks.check_assert("assert f(1)=={1:3,2:3}", "一一映射")
    assert (
        checks.metamorphic("assert f([1,2])==3", "顺序无关") == "assert f([2, 1]) == 3"
    )
    assert (
        checks.metamorphic("assert f('aba')==1", "双射重命名不变")
        == "assert f('bab') == 1"
    )
    assert not checks.metamorphic("assert f([1,2])==3", "")


@pytest.mark.parametrize(
    "x,y",
    [
        ([[1, 1, 1], [1, 0, 1], [1, 1, 1]], [[1, 1, 1], [1, 2, 1], [1, 1, 1]]),
        ([[1, 0, 2, 0], [0, 3, 0, 0]], [[0, 0, 1, 2], [0, 0, 0, 3]]),
        ([[1, 0, 2, 0], [0, 3, 0, 0]], [[0, 1, 0, 2], [0, 0, 0, 3]]),
        ([[1, 0], [0, 0]], [[1, 1], [0, 0]]),
        ([[1, 2]], [[1, 1, 2, 2], [1, 1, 2, 2]]),
        ([[1, 2]], [[1, 2, 1, 2]]),
        ([[0, 0], [0, 1]], [[1]]),
        ([[1, 1, 0], [0, 0, 2]], [[1, 1, 0], [0, 0, 0]]),
        ([[1, 0, 3, 0, 2], [0, 1, 3, 0, 2]], [[4, 4], [0, 0]]),
    ],
)
def test_dsl(x, y):
    start = time.monotonic()
    r = solve_arc_cpu([(x, y)], x)
    assert r and r["output"] == y
    assert time.monotonic() - start < 0.18


def test_dsl_verified():
    x = [[1, 2, 0]]
    assert not solve_arc_cpu([(x, [[1]]), (x, [[2]])], x, budget_ms=20)
    a, b = "[[1,1]]", "[[1,2]]"
    assert invariant_choice([(x, [[1, 1]])], x, {a: 2, b: 2}) == a
    seen = set()
    assert not duplicate_program("x=1", seen)
    assert duplicate_program("x = 1", seen)
    r = asyncio.run(
        ArcProgramSearch(enable_cpu_solver=True).search_programs(
            session("arc"), [(x, [[1, 2]])], x
        )
    )
    assert json.loads(r.answer) == [[1, 2]]


def test_marker():
    x = [[1, 1, 0, 2]]
    z = [[1, 1, 0, 0]]
    assert solve_arc_cpu([(x, [[3, 3, 0, 2]]), (z, z)], [[2, 0, 1, 1]])["output"] == [
        [2, 0, 3, 3]
    ]


def test_budget():
    for tier, (_, cap) in hd.TIERS.items():
        assert hd.budget(tier, 100, 100, 8192) == cap
        assert hd.budget(tier, 1, 100, 4) == 4
        assert hd.budget(tier, 0.55, 100, 100, queue=0.1) == 0
    assert hd.budget("Deep", 2, 100, 8192, 0.25, 0.25, 0.25, 0.25) == 100


def test_picture():
    backend = NS(generate=AsyncMock(return_value=NS(text="东风")))
    s = session("picture", backend, hint="首字为东")
    assert asyncio.run(PictureSolver().fast(s)).valid
    assert backend.generate.await_args.args[0].regex.startswith("东")
    s.state["hint"] = ""
    solver = PictureSolver()
    s.call_score = AsyncMock(
        side_effect=[NS(probs=[0.1, 0.1, 0.75, 0.05]), NS(probs=[0.75, 0.1, 0.1, 0.05])]
    )
    with patch.object(
        native_gate,
        "solve",
        AsyncMock(
            return_value=NS(
                state="closed", answer="春风", continuation="id", after_view=False
            )
        ),
    ):
        assert (
            asyncio.run(
                solver._compare(s, Candidate("南风", 0.7, True, "fast", 1))
            ).answer
            == "春风"
        )


@pytest.mark.parametrize("flag", ["0", "1"])
def test_cast_stitch_mean(monkeypatch, flag):
    from harness.cast_ensemble import combine_cast_orders

    monkeypatch.setenv("V8_CAST_STITCH_MEAN", flag)
    monkeypatch.setenv("V8_CAST_STITCH_ORIG", "1")
    s = session("cast", tiles=[1, 2], phase="answer")
    names = ["a", "b"]
    def orders(values):
        return combine_cast_orders(names, [{"a": p, "b": 1 - p} for p in values])

    base = orders([.7, .6, .3])
    extra = orders([.1, .1, .6])
    with patch("harness.solvers.review_view", AsyncMock(return_value=(b"view", ""))), patch(
        "harness.solvers.score_cast_ensemble", AsyncMock(return_value=extra)
    ):
        result, info = asyncio.run(CastSolver()._confirm(s, time.monotonic(), "", None, names, base))
    if flag == "1":
        assert info["decision"] == "stitch_mean"
        assert result.best_name == "b" and result.valid_orders == 6
        assert result.probs["a"] == pytest.approx(.4)
    else:
        assert result is base


def test_cast():
    s = session("cast", tiles=[1, 2], phase="answer")
    base = NS(
        valid_orders=3, disagreement=True, best_name="a", probs={"a": 0.45}, margin=0.1
    )
    with patch(
        "harness.solvers.review_view", AsyncMock(return_value=(b"public", ""))
    ), patch(
        "harness.solvers.score_cast_ensemble", AsyncMock(return_value=None)
    ) as score:
        assert (
            asyncio.run(CastSolver()._confirm(s, time.monotonic(), "", None, [], base))[
                0
            ]
            is base
        )
        assert (
            score.await_args.kwargs["reverse_orders"] is False
            and score.await_args.args[2] == b"public"
        )


def test_lora(monkeypatch):
    monkeypatch.setenv("V8_LORA_MAP", '{"math":"m","picture":null,"arc":"a"}')

    async def run():
        async with VLLMBackend("B") as b:

            async def probe(kind):
                with subject_scope(kind):
                    await asyncio.sleep(0)
                    return b._body("test", None)[1]["model"]

            assert await asyncio.gather(*map(probe, ["math", "picture", "arc"])) == [
                "m",
                "B",
                "a",
            ]
            assert b.routed_model() == "B"

            async def generate(req):
                await asyncio.sleep(0)
                return NS(text=b.routed_model())

            b.generate = generate
            tasks = [
                session(k, b).call_generate(GenerationRequest("x"))
                for k in ("math", "picture")
            ]
            assert [r.text for r in await asyncio.gather(*tasks)] == ["m", "B"]

    asyncio.run(run())


def test_object():
    async def gen(*a):
        return "猫、狗、马"

    async def score(*a):
        return NS(probs=[0.7, 0.1, 0.1, 0.1])

    def play(turn, events):
        return asyncio.run(
            ObjectPolicy().decide(
                dict(
                    phase="answer", active="A", turn=turn, remaining=10, events=events
                ),
                gen,
                score_fn=score,
            )
        )

    r = play(3, [dict(team="B", action="answer", turn=2, value="熊", reply="wrong")])
    assert r.diagnostics["aggressive"] and r.action == "ask" and binary_question(r.text)
    assert "OTHER" in r.diagnostics["posterior"] and sum(
        r.diagnostics["posterior"].values()
    ) == pytest.approx(1)
    assert play(17, []).action == "answer"
    assert (
        play(
            5, [dict(team="B", action="ask", turn=4, value="它是动物吗？", reply="yes")]
        ).action
        == "answer"
    )
    assert not binary_question("它是人或动物吗？")
    assert not play(
        5, [dict(team="B", action="ask", turn=4, value="?", reply="inappropriate")]
    ).diagnostics["free_ride"]


def test_shadow():
    async def run():
        started = asyncio.Event()

        async def fast(s):
            started.set()
            await s.call_generate(GenerationRequest("x"))

        async def generate(req):
            await asyncio.sleep(30)

        s = session(backend=NS(generate=generate, cancel=AsyncMock()), rev=1)
        s.solver = NS(fast=fast)
        s.opponent_active = True
        task = asyncio.create_task(hd.shadow(s))
        await asyncio.wait_for(started.wait(), 1)
        hd.preempt()
        with pytest.raises(asyncio.CancelledError):
            await task
        s.backend.cancel.assert_awaited_once()
        assert not s.candidates

    asyncio.run(run())


def test_buzz_help():
    s = session(used={"A": 2})
    s.set_deadline(1.48)
    assert hd.buzz(s) and hd.help_worth(s, False)
    s.record_candidate(Candidate("2", 0.96, True, "fast", 1))
    assert not hd.help_worth(s, False)
    s.exclude_answers(["2.0"])
    assert not s.best_candidate()
    assert hd.degraded(NS(_active=[1, 2]))
    assert hd.joint(0.8, 0.5, 10) > hd.joint(0.3, 0.5, 10)


def test_once():
    async def run():
        ws = NS(send=AsyncMock())
        h = MatchSessionHandler(NS())
        h.latest = dict(rev=2, phase="buzz")
        for rev in (1, 2, 2):
            await h._send(ws, rev, "buzz")
        ws.send.assert_awaited_once()

    asyncio.run(run())


def test_poem_prefix():
    from harness.verse_recall import choose

    s = session("poem")
    s.state["prompt"] = "____青红蓝绿"
    requests = []

    async def batch(reqs, **kwargs):
        requests.extend(reqs)
        return [
            NS(text="甲乙丙丁", finish_reason="stop") if r.regex else None for r in reqs
        ]

    s.call_generate_many = batch
    r = asyncio.run(choose(s, None, "title"))
    assert r.answer == "甲乙丙丁青红蓝绿"
    assert sum("完整篇名" in r.prompt for r in requests) == 1
    assert any("结尾" in r.prompt for r in requests)
    assert any(r.regex == "[一-鿿]{4}" for r in requests)


def test_riddle(monkeypatch):
    monkeypatch.setenv("V82_ON", "1")
    monkeypatch.setenv("V7_RIDDLE_ALT", "1")
    s = session("riddle", NS(generate=AsyncMock(return_value=NS(text="甲"))))
    s.record_candidate(Candidate("甲", 0.7, True, "riddle_fast", 1))
    with patch.object(native_gate, "revise", AsyncMock()) as spy:
        assert asyncio.run(RiddleSolver().verify(s)).answer == "甲"
        spy.assert_not_awaited()


def test_synthesis_two_steps():
    x = [[0, 0, 0, 0], [0, 1, 2, 0], [0, 3, 4, 0], [0, 0, 0, 0]]
    y = [[3, 1], [4, 2]]
    r = solve_arc_cpu([(x, y)], x)
    assert r and r["output"] == y and "crop" in r["rule"]


def test_math_integration():
    from harness.math_fusion import run_math_multi_calc

    async def gen(specs):
        return [
            "result=0.3333333333333333",
            "result=1/3",
            "x=1;result=x/3",
            "y=1.0;result=y/3",
        ]

    async def calc(code, timeout):
        return {"value": 1 / 3}

    r = asyncio.run(run_math_multi_calc("求值", None, "", False, gen, calc))
    assert r["clusters"][0]["distinct_asts"] == 2
    assert r["chosen"] == "0." + "3" * 30


def test_registered(monkeypatch):
    from serving.backend import lora_args

    monkeypatch.setenv("V8_LORA_MAP", '{"code":"C","arc":null}')
    with pytest.raises(ValueError):
        lora_args()
    monkeypatch.setenv("V8_LORA_MODULES", '{"C":"/tmp/adapter"}')
    assert lora_args()[-1] == "C=/tmp/adapter"
    monkeypatch.setenv("V8_LORA_ROUTE", "0")
    assert not lora_args()


def test_opponent():
    opponent = hd.Opponent()
    for _ in range(2):
        opponent.update(
            dict(
                team="A", kind="math", number=1, events=[dict(team="B", action="wrong")]
            )
        )
    assert opponent.estimate("math", 0.5) == 0.4


def test_stale_shadow():
    async def run():
        s = session(rev=1)

        async def fast(child):
            s.state["rev"] = 2
            return Candidate("late", 1, True, "fast", 1)

        s.solver = NS(fast=fast)
        s.opponent_active = True
        await hd.shadow(s)
        assert not s.candidates

    asyncio.run(run())


def test_native_payload(monkeypatch):
    import httpx

    async def run():
        async def handle(request):
            body = json.loads(request.content)
            assert body["logit_bias"] == {str(native_turn.OPEN): -100}
            assert body["model"] == "pic"
            return httpx.Response(200, text="data: [DONE]\n")

        async with VLLMBackend("B", transport=httpx.MockTransport(handle)) as backend:
            s = session("picture", backend)
            await s.call_generate(
                GenerationRequest(
                    "<|im_start|>user\nx\n<think>\n", native=True, ban_open=True
                )
            )

    monkeypatch.setenv("V8_LORA_MAP", '{"picture":"pic"}')
    asyncio.run(run())


def test_routed_cancel(monkeypatch):
    import httpx

    monkeypatch.setenv("V8_LORA_MAP", '{"math":"m","code":"c"}')

    async def run():
        started = asyncio.Event()

        async def handle(request):
            if json.loads(request.content)["model"] == "m":
                started.set()
                await asyncio.sleep(20)
            return httpx.Response(
                200,
                text='data: {"choices":[{"text":"ok","finish_reason":"stop"}]}\n\ndata: [DONE]\n',
            )

        async with VLLMBackend("B", transport=httpx.MockTransport(handle)) as b:
            a = session("math", b)
            c = session("code", b)
            task = asyncio.create_task(a.call_generate(GenerationRequest("same")))
            await asyncio.wait_for(started.wait(), 1)
            other = asyncio.create_task(c.call_generate(GenerationRequest("same")))
            await a.cancel_all()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert (await other).text == "ok" and not b._active and not b._streams

    asyncio.run(run())


def test_arc_nonsquare_divider():
    x = [[1, 0, 0, 3, 0, 2, 0], [0, 1, 0, 3, 0, 2, 2]]
    y = [[4, 4, 0], [0, 0, 4]]
    assert solve_arc_cpu([(x, y)], x)["output"] == y


def test_deadline_and_rights():
    async def run():
        ws = NS(send=AsyncMock())
        h = MatchSessionHandler(NS())
        state = dict(
            rev=1,
            phase="buzz",
            team="A",
            number=1,
            prompt="q",
            kind="math",
            remaining=0.21,
            events=[],
        )
        h.latest = state
        await h._decide_and_send(ws, state)
        ws.send.assert_awaited_once()
        assert json.loads(ws.send.await_args.args[0])["action"] == "buzz"
        h.latest = dict(state, rev=2, phase="answer", active="B")
        await h._send(ws, 2, "answer", "x")
        h.latest = dict(state, rev=3, phase="answer", active="A")
        h._until = time.monotonic() - 1
        await h._send(ws, 3, "answer", "x")
        ws.send.assert_awaited_once()

    asyncio.run(run())


def test_overload_cancels_shadow():
    async def run():
        backend = NS(_active={})
        s = session(backend=backend)
        s.opponent_active = True

        async def fast(child):
            backend._active = {1, 2}
            await asyncio.sleep(20)

        s.solver = NS(fast=fast)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.create_task(hd.shadow(s)), 1)
        assert not s.candidates

    asyncio.run(run())

@pytest.mark.parametrize("kind,solver", [("riddle", RiddleSolver), ("picture", PictureSolver)])
def test_short_hint_keeps_fast(kind, solver):
    s = session(kind, NS(generate=AsyncMock(return_value=NS(text=" 答案：甲乙\n"))))
    s.state["prompt"] = "猜一个字"
    assert not checks.valid_short(s.state["prompt"], "甲乙")
    cand = asyncio.run(solver().fast(s))
    assert cand.valid and cand.answer == "甲乙"


@pytest.mark.parametrize("votes,expected", [([], "0.5"), ([1, 1], "0.5"), ([2, 1], "5")])
def test_native_deadlock(votes, expected):
    base = dict(chosen="5", conflict=bool(votes), clusters=[dict(distinct_asts=n) for n in votes])
    with patch.object(native_gate, "solve", AsyncMock(return_value=NS(state="closed", answer="1/2"))):
        result = asyncio.run(native_gate.math(session(), base, "5"))
    assert result["chosen"] == expected


def test_w25_fallthrough_submission(monkeypatch):
    from harness.solvers import CodeSolver, code_submission
    monkeypatch.setenv("V8_CODE_V2", "1")
    body = "def f(n):\n    if n == 0:\n        return 0"
    session = NS(state={"prompt": "compute\ndef f(n):"},
                 call_generate=AsyncMock(return_value=NS(text=body, finish_reason="length")))
    first = asyncio.run(CodeSolver().fast(session))
    assert not first.valid and first.meta["ast_error"] == "fallthrough"
    assert code_submission(first) == body
    assert not code_submission(Candidate("import os", 0., False, "bad", 0., first.meta))


def test_w25_slow_budget(monkeypatch):
    monkeypatch.setenv("V8_FLEX_BUDGET", "1")
    session = NS(safe_remaining_ms=lambda: 5400)
    assert hd.verification_budget(session, 4., 6.5) == 4.
    hd.observe(session, NS(elapsed_ms=2600))
    assert hd.verification_budget(session, 4., 6.5) == pytest.approx(5.25)


def test_w25_incomplete_calc(monkeypatch):
    from harness import solvers
    monkeypatch.setenv("V8_MATH_V2", "1")
    monkeypatch.setenv("V82_ON", "0")
    monkeypatch.setenv("V71_FLEX", "0")
    fast = Candidate("7", .65, True, "math_fast", 0., {"mode": "numeric"})
    s = NS(state={"prompt": "compute"}, numeric_first=fast, generation_id="a",
           is_current=lambda _: True, is_excluded=lambda _: False,
           safe_remaining_ms=lambda: 7000, call_generate_many=AsyncMock(
               return_value=[NS(text="print(8)"), None]))
    async def fusion(prompt, image, value, valid, generate, evaluate, **kwargs):
        await generate([{"prompt": "a"}, {"prompt": "b"}])
        return dict(source="single_calc:accept_verified_calc", chosen="8",
                    confidence=.95, valid=True)
    monkeypatch.setattr(solvers, "run_math_multi_calc", fusion)
    solver = solvers.MathSolver(object(), math_multi_calc=True)
    assert asyncio.run(solver.verify(s)) is None


@pytest.mark.parametrize("peak", [2, 3, 4])
def test_w25_reserve_first_answer(peak):
    from serving.backend import _SharedGate, _Ticket
    gate = _SharedGate(peak)
    gate.active.update(_Ticket(False, True) for _ in range(peak - 1))
    speculative = _Ticket(False, True)
    first = _Ticket(True, False)
    gate.waiting.append(speculative)
    assert gate._next() is None
    gate.waiting.append(first)
    assert gate._next() is first


@pytest.mark.parametrize("kind", ["arc", "math", "code"])
def test_w25_batch_under_pressure(kind):
    backend = NS(generate_many=AsyncMock(return_value=[None] * 4))
    s = session(kind, backend)
    s.slow_generation = True
    requests = [GenerationRequest("test", max_tokens=64) for _ in range(4)]
    assert asyncio.run(s.call_generate_many(requests)) == [None] * 4
    assert backend.generate_many.await_args.kwargs["max_inflight"] == 2


@pytest.mark.parametrize("slow,expected", [(False, 4.), (True, 6.8)])
def test_w25_arc_window(monkeypatch, slow, expected):
    from harness import solvers
    from harness.arc_search import ARC_DEADLINE
    s = session("arc")
    s.slow_generation = slow
    monkeypatch.setattr(solvers, "_parse_arc_examples", lambda _: ([], [[0]]))
    async def hook(*args):
        assert expected - .4 < ARC_DEADLINE.get() - time.monotonic() <= expected
        return Candidate("[[0]]", .9, True, "verified", time.monotonic())
    solver = solvers.ArcSolver(program_search_fn=hook)
    assert asyncio.run(solver.verify(s)).valid


def test_w25_tiny_calc_is_skipped():
    s = session("math")
    s.record_candidate(Candidate("2", .7, True, "math_fast", 0.))
    assert hd.limit(s, GenerationRequest("calc", max_tokens=160), .36) is None


def test_w25_queue_does_not_clip_first_code():
    s = session("code", NS(_gate=NS(waiting=[1])))
    assert hd.limit(s, GenerationRequest("code", max_tokens=384)).max_tokens == 384
