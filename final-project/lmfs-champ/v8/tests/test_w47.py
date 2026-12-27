import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from harness.math_fusion import run_math_multi_calc


def run(monkeypatch, values, extra, *, master="1", flag="1", budget=4):
    monkeypatch.setenv("V9_DEFAULT", master)
    monkeypatch.setenv("V9_MATH_VERIFIED_TTA", flag)
    calls = []
    answers = {}

    async def generate(specs):
        calls.append(specs)
        batch = values if len(calls) == 1 else extra
        if batch is None:
            raise asyncio.TimeoutError
        codes = []
        for spec, value in zip(specs, batch):
            i = int(spec["tag"][-1]) if value != "duplicate" else 0
            if value == "duplicate":
                value = values[0]
            code = f"result = {value} + {i} - {i}"
            answers[code] = value
            codes.append(code)
        return codes

    async def sandbox(code, timeout):
        return {"value": answers[code]}

    result = asyncio.run(run_math_multi_calc("Find x", None, "1", True, generate,
                                            sandbox, budget_s=budget))
    return result, calls


@pytest.mark.parametrize("values,options", [
    ([1, 2], {"master": "0"}), ([1, 2], {"flag": "0"}),
    ([1, 2], {"budget": 1.75}), ([1], {}), ([1, 1], {}),
    ([1, 1, 2], {}), ([1, 1, 1, 2], {}),
])
def test_skip(monkeypatch, values, options):
    _, calls = run(monkeypatch, values, [2, 2], **options)
    assert len(calls) == 1


@pytest.mark.parametrize("values,extra", [
    ([1, 2], [2, 3]), ([1, 1, 2, 2], [2, 3]),
    ([1, 2, 3, 4], [2, 2]), ([1, 2, 3, 3], [2, 2]),
])
def test_plurality(monkeypatch, values, extra):
    result, calls = run(monkeypatch, values, extra)
    assert len(calls) == 2
    assert [s["temperature"] for s in calls[1]] == [0.35, 0.55]
    assert calls[1][0]["prompt"] != calls[1][1]["prompt"]
    assert result["chosen"] == "2"
    assert result["source"] == "verified_calc_plurality"


@pytest.mark.parametrize("extra", [[1, 2], [3, 4], ["duplicate", 3], None, []])
def test_no_decision_preserves_original(monkeypatch, extra):
    baseline, _ = run(monkeypatch, [1, 2], [], flag="0")
    result, calls = run(monkeypatch, [1, 2], extra)
    assert len(calls) == 2
    assert result == baseline
