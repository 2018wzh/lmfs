import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from harness import v9, solvers, arc_search, poem_anchor, visual_recheck


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    monkeypatch.setenv("V9_DEFAULT", "1")


@pytest.mark.parametrize("flag", "CAST_PAIRWISE RIDDLE_COT PIC_LEN_CHECK POEM_REV_ANCHOR CODE_DOCTEST MATH_CALC_RETRY ARC_STAGGER".split())
def test_switch(monkeypatch, flag):
    assert v9.enabled(flag)
    monkeypatch.setenv("V9_"+flag, "0")
    assert not v9.enabled(flag)
    monkeypatch.setenv("V9_"+flag, "1")
    monkeypatch.setenv("V9_DEFAULT", "0")
    assert not v9.enabled(flag)


@pytest.mark.parametrize("prompt,size", [("两字人名",2),("四个汉字",4),("2字或3字",None),("第一字",None),("猜4字成语",4)])
def test_size(prompt, size):
    assert v9.length(prompt) == size


def test_length_repair():
    assert v9.repair("答案是春风（解释）",2) == "春风"
    assert not v9.repair("春风吹",2)


@pytest.mark.parametrize("body", [">>> f(3)\n6", "Example: f(3) -> 6", "Input: 3 Output: 6", "Example:\nInput: 3\nOutput: 6"])
def test_examples(body):
    state = dict(prompt="def f(x):\n"+body, tests=[])
    assert solvers._extract_public_code_tests(state) == ["assert f(3) == 6"]
    state["tests"] = ["assert f(1) == 2"]
    assert solvers._extract_public_code_tests(state) == state["tests"]


@pytest.mark.parametrize("example", [">>> f(open('a'))\n2", "Input: 3 Output: exit()", ">>> g(1)\n3", ">>> f(1,2)\n3"])
def test_reject(example):
    assert not v9.examples("def f(x):\n"+example)


def test_poem():
    source = "____，天地玄黄。"
    assert "示例" in v9.reverse_request(source,"示例").prompt
    assert not v9.reverse_request("天地玄黄____","示例")
    assert poem_anchor.align(source,"山川草木天地玄黄") == "山川草木"
    assert not poem_anchor.align(source,"山川草木天地玄红")


def test_dedup(monkeypatch):
    monkeypatch.setenv("V8_DEFAULT","0")
    seen=set()
    assert not arc_search.duplicate_program("x=1",seen)
    assert arc_search.duplicate_program("x = 1 # ignored",seen)
    assert not arc_search.duplicate_program("x=2",seen)


@pytest.mark.parametrize("text,reason,want",[("x = 2","stop",False),("x","length",False),("x = (2","stop",True),("x = 1","length",True)])
def test_cut(text,reason,want):
    assert v9.incomplete(NS(text=text,finish_reason=reason)) == want


@pytest.mark.parametrize("unit,value,ok",[("米",4,True),("度",4,False),("米",3,False)])
def test_retry(unit,value,ok):
    replies=[NS(text=f"result = {expr}\nprint(result) # {u}",finish_reason="stop")
             for expr,u in [("2+2","米"),("8/2",unit)]]
    s=NS(state={"prompt":"多少米"},safe_remaining_ms=lambda:5000,call_generate_many=AsyncMock(return_value=replies))
    evaluate=AsyncMock(side_effect=[{"value":4},{"value":value}])
    result=asyncio.run(v9.retry(s,[NS(text="x = (",finish_reason="length")],v9.time.monotonic()+4,evaluate))
    assert bool(result)==ok


@pytest.mark.parametrize("margin,split,last,want",[(.1,False,.8,"b"),(.4,True,.8,"b"),(.4,False,.8,None),(.1,False,.55,None),(.1,False,.1,None)])
def test_pair(monkeypatch,margin,split,last,want):
    monkeypatch.setattr(visual_recheck,"review_view",AsyncMock(return_value=(b"zoom","")))
    s=NS(state={"image":b"im","tiles":[1,2]},generation_id=1,is_current=lambda g:True,
         opponent_active=False,safe_remaining_ms=lambda:2000,is_excluded=lambda n:False,
         call_score=AsyncMock(side_effect=[NS(probs=[.1,.9]),NS(probs=[last,1-last])]))
    res=NS(margin=margin,disagreement=split,best_name="a",probs={"a":.6,"b":.4})
    assert asyncio.run(v9.pair(s,res,["a","b"]))==want


def test_riddle():
    best=NS(valid=True,source="riddle_fast",answer="甲",confidence=.6)
    s=NS(state={"prompt":"谜面"},excluded_answers=set(),best_candidate=lambda:best,
         is_excluded=lambda n:False,safe_remaining_ms=lambda:2000,
         call_generate=AsyncMock(return_value=NS(text="乙")),
         call_score=AsyncMock(side_effect=[NS(probs=[.1,.9]),NS(probs=[.9,.1])]))
    result=asyncio.run(solvers.RiddleSolver().verify(s))
    assert result.answer=="乙"
    assert s.call_generate.call_args.args[0].max_tokens==25


def test_arc_stagger_and_dedup():
    from unittest.mock import Mock
    requests = []
    async def generate(req):
        requests.append((v9.time.monotonic(), req.max_tokens))
        return NS(text="def transform(grid):\n    return grid")
    sandbox = NS(run_arc_program=Mock(return_value=dict(status="done", passed=0)))
    s = NS(state={"prompt":"grid"}, solver=NS(sandbox=sandbox), generation_id=0,
           is_current=lambda gen:True, safe_remaining_ms=lambda:2000, call_generate=generate)
    search = arc_search.ArcProgramSearch()
    assert asyncio.run(search.search_programs(s, [([[1]],[[2]])], [[3]])) is None
    assert [cap for _,cap in requests] == [128,256,256]
    assert requests[1][0] - requests[0][0] >= .09
    sandbox.run_arc_program.assert_called_once()


@pytest.mark.parametrize("passed,challenger", [(1,1),(0,0),(0,1)])
def test_code_replacement(monkeypatch,passed,challenger):
    monkeypatch.setenv("V8_DEFAULT","0")
    best = NS(valid=bool(passed), answer="def f(x): return x", meta={"tests_passed":passed})
    session = NS(state={"prompt":">>> f(2)\n4\ndef f(x):"},best_candidate=lambda:best,
                 call_generate=AsyncMock(return_value=NS(text="def f(x):\n    return 2*x")))
    sandbox = NS(verify_code=lambda *args:dict(status="done",passed=challenger,total=1))
    candidate = asyncio.run(solvers.CodeSolver(sandbox).verify(session))
    assert bool(candidate) == (not passed and bool(challenger))
    assert session.call_generate.await_count == int(not passed)


def test_retry_reserve():
    session=NS(state={"prompt":"多少米"},safe_remaining_ms=lambda:500,call_generate_many=AsyncMock())
    assert asyncio.run(v9.retry(session,[NS(text="x = (",finish_reason="length")],
                                v9.time.monotonic()+5,AsyncMock())) is None
    session.call_generate_many.assert_not_awaited()

