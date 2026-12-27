import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from harness.object_policy import ObjectPolicy, opponent_pressure


@pytest.mark.parametrize("guesses,expected", [
    ([], False), ([1], True), ([5], True), ([6], True), ([7], False),
    ([7, 9], True), ([7, 11], True), ([7, 13], False),
])
def test_tempo(guesses, expected):
    turns = [dict(team="B", turn=t, action="answer" if t in guesses else "ask")
             for t in range(1 if 6 not in guesses else 2, max(guesses or [9])+1, 2)]
    turns.append(dict(team="A", turn=2, action="answer"))
    assert opponent_pressure(turns, "A") == expected


@pytest.mark.parametrize("comp,adaptive,prob,defend", [
    ("0","1",1,False), ("1","0",.4,True), ("1","1",.4,False), ("1","1",1,True),
])
def test_tempo_switch(monkeypatch, comp, adaptive, prob, defend):
    monkeypatch.setenv("V8_OBJECT_COMP",comp)
    monkeypatch.setenv("V8_OBJECT_ADAPTIVE",adaptive)
    async def gen(*args):
        return "cat"
    async def score(*args):
        return SimpleNamespace(probs=[prob, 1-prob])
    events = [dict(team=t, turn=i, action="ask", text=str(i), verdict="yes" if i<3 else "no")
              for i,t in enumerate("ABABAB",1)]
    d=asyncio.run(ObjectPolicy("adaptive_ef").decide(
        dict(active="A",turn=7,events=events),gen,score_fn=score))
    assert ("posterior" in d.diagnostics) == defend


@pytest.mark.parametrize("turn,guess,pressure", [(5,False,False),(7,True,True)])
def test_opening_and_counterguess(monkeypatch, turn, guess, pressure):
    monkeypatch.setenv("V8_OBJECT_COMP","1")
    monkeypatch.setenv("V8_OBJECT_ADAPTIVE","1")
    async def gen(*args):
        return "cat"
    events = [dict(team="B", turn=6, action="answer", text="dog", verdict="wrong")] if guess else []
    d = asyncio.run(ObjectPolicy("adaptive_ef").decide(
        dict(active="A",turn=turn,events=events), gen))
    assert d.diagnostics["opponent_pressure"] is pressure
    assert d.action == ("answer" if guess else "ask")
