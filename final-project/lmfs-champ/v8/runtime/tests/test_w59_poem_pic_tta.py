import asyncio
import io
from types import SimpleNamespace

import pytest
from PIL import Image
from contracts import prompt_protocol as pp
from harness import v9_consistency as c
from harness.solvers import PoemSolver, PictureSolver


class Session:
    generation_id = 1
    excluded_answers = set()

    def __init__(self, *batches, prompt="____，甲乙丙丁。", image=None):
        self.state = dict(prompt=prompt, image=image)
        self.batches = iter(batches)
        self.calls = []

    def safe_remaining_ms(self):
        return 3000

    def is_excluded(self, answer):
        return False

    async def call_generate_many(self, requests, **kwargs):
        self.calls.append(requests)
        batch = next(self.batches)
        assert len(requests) == len(batch)
        return [SimpleNamespace(text=t) if t else None for t in batch]


@pytest.mark.parametrize("flag,ms", [("PIC_TTA", 2500), ("POEM_REV_VERIFY", 3000)])
def test_opt_in(monkeypatch, flag, ms):
    session = SimpleNamespace(safe_remaining_ms=lambda: ms)
    monkeypatch.setenv("V9_DEFAULT", "1")
    monkeypatch.delenv("V9_"+flag, raising=False)
    assert not c.active(session, flag, ms)
    monkeypatch.setenv("V9_"+flag, "1")
    assert c.active(session, flag, ms)
    assert not c.active(session, flag, ms+1)
    monkeypatch.setenv("V9_DEFAULT", "0")
    assert not c.active(session, flag, ms)


@pytest.mark.parametrize("raw,target", [
    ("甲乙，____。", ""), ("____，甲乙。____，乙丙。", ""),
    ("＿＿＿＿，甲乙。", "甲乙"), ("“甲乙”的上一句？", "甲乙"),
    ("“甲乙”的前一句？", "甲乙"), ("“甲乙”的下一句？", ""),
])
def test_direction(raw, target):
    assert c.reverse_target(raw, pp.extract_poem_skeleton(raw)) == target


@pytest.mark.parametrize("checks,win", [
    (["甲乙丙丁", "甲乙丙丁"], False), (["甲乙丙丁", "乙乙丙丁"], False),
    (["甲甲甲甲", "甲乙丙丁"], True), (["甲甲甲甲", "甲乙丙戊"], True),
    (["甲甲甲甲", "甲乙戊己"], False), (["甲乙丙己", "甲乙丙戊"], False),
    ([None, "甲乙丙丁"], False), (None, False),
])
def test_round_trip(monkeypatch, checks, win):
    monkeypatch.setenv("V9_DEFAULT", "1")
    monkeypatch.setenv("V9_POEM_REV_VERIFY", "1")
    a, b = "春夏秋冬", "东西南北"
    s = Session([a, b if checks else a, a+"。", None], checks)
    result = asyncio.run(PoemSolver.fast(None, s))
    assert result.answer.startswith(b if win else a)
    assert len(s.calls) == (2 if checks else 1)
    assert [r.temperature for r in s.calls[0]] == [0, .4, .7, .7]
    if checks:
        assert all(r.temperature == 0 and "甲乙丙丁" not in r.prompt for r in s.calls[1])


@pytest.mark.parametrize("texts,answer", [
    (["甲", "乙", "丙"], "甲"), (["甲", "乙。", "“乙”"], "乙"),
    (["甲", None, "乙"], "甲"), (["甲", "甲", "乙"], "甲"),
])
def test_views(monkeypatch, texts, answer):
    monkeypatch.setenv("V9_DEFAULT", "1")
    monkeypatch.setenv("V9_PIC_TTA", "1")
    buf = io.BytesIO()
    Image.new("RGB", (100, 100)).save(buf, "PNG")
    s = Session(texts, prompt="猜图", image=buf.getvalue())
    result = asyncio.run(PictureSolver(sandbox=None).fast(s))
    assert result.answer == answer
    batch, = s.calls
    assert len({r.request_id for r in batch}) == 3
    assert all(r.temperature == 0 for r in batch)
    assert [Image.open(io.BytesIO(r.image)).width for r in batch] == [100, 92, 100]
