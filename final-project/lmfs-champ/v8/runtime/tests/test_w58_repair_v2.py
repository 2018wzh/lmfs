import asyncio
from types import SimpleNamespace

import pytest

from harness import code_codet, math_fusion


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for key in ("DEFAULT", "MATH_SELF_REPAIR", "CODE_SELF_DEBUG"):
        monkeypatch.setenv("V9_" + key, "1")


@pytest.mark.parametrize("votes,judge,trigger,accept", [
    ([2, 2, 3, None], 3, False, False),
    ([2, 2, 2, 3], 3, False, False),
    ([2, None], 3, False, False),
    ([2, 3], 3, True, True),
    ([2, 3, 4], 4, True, True),
    ([2, 2, 3, 3], 3, True, True),
    ([2, 2, 3, 3, 4], 4, True, False),
    ([2, 3], 7, True, False),
    ([2, 3], None, True, False),
    ([None], 7, True, True),
    ([], 7, True, True),
])
def test_math_votes(monkeypatch, votes, judge, trigger, accept):
    monkeypatch.setenv("V9_MATH_HIGH_BUDGET", "1")
    calls = []

    async def generate(specs):
        calls.append(specs)
        return [f"result={v}+{i}-{i}" if v is not None else "result=1/0"
                for i, v in enumerate(votes if len(calls) == 1 else [judge])]

    async def calc(code, timeout):
        namespace = {}
        exec(code, {"__builtins__": {}}, namespace)
        return {"value": namespace["result"]}

    result = asyncio.run(math_fusion.run_math_multi_calc(
        "solve", None, "", False, generate, calc, budget_s=10))
    assert len(calls) == 1 + trigger
    assert (result["source"] == "math_self_repair") == accept
    if accept:
        assert float(result["chosen"]) == judge
    if votes.count(2) >= 2 and not trigger:
        assert float(result["chosen"]) == 2


@pytest.mark.parametrize("left,first,second,rounds,winner", [
    (4.5, "1100", "1111", 2, 2),
    (4.49, "1100", "1111", 1, 1),
    (9, "1111", "", 1, 1),
    (9, "1100", "1011", 2, 1),
    (9, "1100", "1100", 2, 1),
    (9, "1100", "111X", 2, 1),
    (9, "1100", "1110", 2, 2),
    (9, "0111", "", 1, 0),
])
def test_debug_rounds(monkeypatch, left, first, second, rounds, winner):
    now = [0.]
    monkeypatch.setattr(code_codet, "time", SimpleNamespace(monotonic=lambda: now[0]))
    lines = [f"assert f({i}) == {i}" for i in range(1, 5)]
    prompts = []

    async def generate(specs):
        if specs[0]["tag"] == "SELF_DEBUG":
            prompts.append(specs[0]["prompt"])
        return [f"def f(x):\n    return {len(prompts)}"
                if s["tag"].startswith("C") or s["tag"] == "SELF_DEBUG" else ""
                for s in specs]

    async def verify(codes, tests, **kwargs):
        if len(prompts) == 1:
            now[0] = 30 - left
        mask = ("1000", first, second)[len(prompts)]
        return [{"results": [{"passed": bit == "1",
                              "error": {"0": "AssertionError", "X": "ValueError"}.get(bit, "")}
                             for bit in mask]} for _ in codes]

    result = asyncio.run(code_codet.run_codet(
        "def f(x):", lines, generate, verify, budget_s=30))
    assert len(prompts) == rounds
    assert f"return {winner}" in result.code
    assert result.repaired == bool(winner)
    if rounds == 2:
        assert "return 1" in prompts[1]
        assert lines[2] in prompts[1] and lines[1] not in prompts[1]
