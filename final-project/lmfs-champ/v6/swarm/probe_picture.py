"""Reproduce P305T picture behavior on synthetic messages only.

Run python -B probe_picture.py with the extracted runtime on PYTHONPATH.
Assertions describe the shipped baseline, including its failure cases.
"""
import asyncio
import json
from types import SimpleNamespace

from harness.pk_server import MatchSessionHandler
from harness.solvers import PictureSolver, _picture_matches


class Backend:
    def __init__(self, replies):
        self.replies = replies
        self.calls = 0
        self.prompts = []

    async def generate(self, request):
        self.calls += 1
        self.prompts.append(request.prompt)
        return SimpleNamespace(text=self.replies[self.calls - 1])


class Socket:
    def __init__(self):
        self.sent = []

    async def send(self, message):
        self.sent.append(json.loads(message))


def event(action, team, value=None):
    return dict(action=action, number=1, turn=1, team=team, value=value)


async def probe(replies, *, preview=False, hint="", inherited=False, wrong="", used=0):
    backend = Backend(replies)
    ws = Socket()
    handler = MatchSessionHandler(
        backend, solvers={"picture": PictureSolver()}, help_if_free=True, smart_help=True
    )
    state = dict(number=1, kind="picture", prompt="合成", image="synthetic",
                 team="B", events=[], used={"B": used}, remaining=5)
    try:
        if preview:
            handler.latest = dict(state, phase="preview", rev=1)
            await handler._decide_and_send(ws, handler.latest)
            await handler.session._await_fast_if_needed()
        events = []
        if hint:
            events.append(event("help", "A" if inherited else "B", hint))
        if wrong:
            events.extend([event("answer", "A", wrong), event("wrong", "A")])
        handler.latest = dict(
            state, phase="answer", active="B", rev=2, remaining=10, events=events,
            turn=2 if wrong else 1, hint=hint, inherited="B" if inherited else None,
            used={"A": int(inherited), "B": used + int(bool(hint) and not inherited)},
        )
        await handler._decide_and_send(ws, handler.latest)
        assert len(ws.sent) <= 1 and all(m["rev"] == 2 for m in ws.sent)
        if hint:
            assert backend.prompts and hint in backend.prompts[-1]
        message = ws.sent[0] if ws.sent else {}
        return backend.calls, message.get("action"), message.get("value")
    finally:
        await handler._close_current_session()


async def main():
    first, alternate, conflict = "青山", "青鸟", "红叶"
    hint = "首字为青"
    assert _picture_matches({"hint": hint}, first)
    assert not _picture_matches({"hint": hint}, conflict)
    bare = await probe([conflict], hint="青", inherited=True, wrong=first)
    assert bare == (1, "answer", conflict)
    rejected = sum(not _picture_matches({"hint": form}, first)
                   for form in ("首字为：青", "第一个字是：青"))
    assert rejected == 2

    normal = await probe([first], preview=True)
    fresh = await probe([first])
    exhausted = await probe([first], used=2)
    assert normal == exhausted == (1, "answer", first)
    assert fresh == (0, "help", None)

    repeated = await probe([first], preview=True, wrong=first)
    inherited = await probe([first], hint=hint, inherited=True, wrong=first)
    assert repeated == inherited == (1, "answer", first)
    no_action = repaired_controls = 0
    for from_opponent in (False, True):
        kwargs = dict(hint=hint, inherited=from_opponent, wrong=first if from_opponent else "")
        failed = await probe([conflict, conflict], **kwargs)
        repaired = await probe([conflict, alternate], **kwargs)
        assert failed == (2, None, None)
        assert repaired == (2, "answer", alternate)
        no_action += int(failed[1] is None)
        repaired_controls += int(repaired[2] == alternate)

    print(json.dumps(dict(
        scope="synthetic_picture_p305t", preview_calls=normal[0],
        no_preview_calls_before_help=fresh[0], exhausted_calls=exhausted[0],
        bare_hint_conflict_submitted=int(bare[2] == conflict),
        combined_marker_valid_rejected=rejected,
        opponent_wrong_resubmitted=sum(x[2] == first for x in (repeated, inherited)),
        two_conflicts_no_action=no_action, repaired_controls=repaired_controls,
    ), separators=(",", ":")))


if __name__ == "__main__":
    asyncio.run(main())
