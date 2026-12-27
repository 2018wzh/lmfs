"""Reproduce the archived P305T riddle policy on CPU. No network or model calls.

Run python -B probe_riddle.py with the ZIP runtime on PYTHONPATH. Assertions
describe the archived behavior, including failures. Only aggregates leave here.
"""
import asyncio
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from harness.pk_server import MatchSessionHandler
from harness.solvers import RiddleSolver


class Synthetic:
    tokenizer = object()  # Exercise the usual reranking gate.

    def __init__(self, outputs):
        self.outputs = outputs
        self.requests = []
        self.reranks = 0

    async def generate(self, request):
        self.requests.append(request)
        return SimpleNamespace(text=self.outputs[len(self.requests) - 1])

    async def score_continuation(self, *args):
        self.reranks += 1
        return None


class Replay:
    """Feed snapshots to the packaged WebSocket loop after preview work settles."""

    def __init__(self, handler, events):
        self.handler = handler
        self.events = events
        self.sent = []

    async def send(self, data):
        self.sent.append(json.loads(data))

    async def __aiter__(self):
        state = dict(number=1, kind="riddle", prompt="synthetic", team="A",
                     online=["A", "B"], events=[], remaining=5)
        phases = [dict(phase="preview"), dict(phase="buzz")]
        if self.events:
            phases.append(dict(phase="answer", active="B", turn=1))
        phases.append(dict(phase="answer", active="A", turn=2 if self.events else 1,
                           remaining=10, events=self.events))
        for rev, phase in enumerate(phases, 1):
            yield json.dumps(dict(state, rev=rev) | phase)
            if self.handler._decision_task:
                await self.handler._decision_task
            session = self.handler.session
            for name in ("fast", "verify"):
                if name in session._tasks:
                    await session._tasks[name][1]
            assert session.last_verify_error is None
        self.exclusions = len(session.excluded_answers)
        self.source = session.best_candidate().source


async def trace(outputs, events=()):
    backend = Synthetic(outputs)
    handler = MatchSessionHandler(backend, smart_help=True, help_if_free=True,
                                  solvers={"riddle": RiddleSolver()})
    ws = Replay(handler, events)
    await handler.play(ws)
    assert [m["action"] for m in ws.sent] == ["received", "buzz", "answer"]
    assert len(backend.requests) == len(outputs) and backend.reranks == 0
    assert all(r.max_tokens == 32 and r.temperature == 0 for r in backend.requests)
    assert backend.requests[1].prompt == backend.requests[0].prompt + "\n直接回答，不解释。"
    return dict(generations=len(outputs), reranks=backend.reranks, excluded=ws.exclusions,
                source=ws.source, changed_from_first=ws.sent[-1]["value"] != outputs[0],
                repeated_opponent=bool(events) and ws.sent[-1]["value"] == events[0]["value"])


def training_counts():
    """Reproduce extras_check.py scoring on the existing training teacher rows."""
    root = Path(__file__).resolve().parents[1]
    train = (root.parent / "v5" / "train.jsonl").read_bytes()
    assert hashlib.sha256(train).hexdigest() == "d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301"

    def norm(value):
        return re.sub(r"[\s。，、：:！!？?.,*]", "", value or "").strip()

    gold = {r["id"]: norm(r["target"]) for r in map(json.loads, train.splitlines())
            if r["kind"] == "riddle"}
    rows = list(map(json.loads, (root / "riddle_twin.jsonl").read_bytes().splitlines()))
    assert len(rows) == len(gold) == 426 and {r["id"] for r in rows} == gold.keys()
    counts = Counter()
    for row in rows:
        target = gold[row["id"]]
        direct, alt = norm(row.get("direct")), norm(row.get("third"))
        counts[("both" if alt == target else "direct_only") if direct == target
               else ("alt_only" if alt == target else "neither")] += 1
        counts["same_unmatched"] += int(direct == alt != target)
        counts["nonempty_alt_gains"] += int(bool(alt) and alt == target != direct)
        counts["nonempty_alt_losses"] += int(bool(alt) and direct == target != alt)
    assert counts == dict(both=266, direct_only=60, alt_only=31, neither=69,
                          same_unmatched=20, nonempty_alt_gains=31, nonempty_alt_losses=51)
    return counts


async def main():
    first, second = "synthetic-1", "synthetic-2"
    other = dict(team="B", number=1, turn=1)
    submitted = dict(other, action="answer", value=second)
    split = [submitted, dict(other, action="wrong")]
    # Inline verdict is a control, not the practice server's event shape.
    inline = [dict(submitted, correct=False)]
    conflict = await trace([first, second])
    paired = await trace([first, second], split)
    control = await trace([first, second, second], inline)
    empty = await trace([first, "", second])
    assert conflict["changed_from_first"] and conflict["source"] == "riddle_verify_retry"
    assert paired["excluded"] == 0 and paired["repeated_opponent"]
    assert control["excluded"] == 1 and not control["repeated_opponent"]
    assert empty["changed_from_first"] and empty["generations"] == 3
    print(json.dumps(dict(conflict=conflict, split_verdict=paired, inline_control=control,
                          empty_retry=empty, training_teacher=training_counts())))


if __name__ == "__main__":
    asyncio.run(main())
