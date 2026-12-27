"""CPU replay of training summaries and synthetic P305T match decisions.

Run python -B probe_cast.py with the archived runtime on PYTHONPATH.
No evaluation cards, model calls or file writes. The teacher has two orders only.
"""
import asyncio
import io
import json
import math
import os
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from contracts import prompt_protocol as pp
from harness import cast_ensemble as ce, pk_server


def teacher_replay():
    root = Path(__file__).resolve().parents[1] / "contrast_aot"
    metadata = json.loads((root / "metadata.json").read_text("utf8"))
    assert len(metadata) == 110 and all(r["split"] == "train" for r in metadata)
    truth = {r["id"]: r["candidates"].index(r["name"]) for r in metadata}
    assert len(truth) == len(metadata)

    def rows(source):
        for r in map(json.loads, (root / (source + ".jsonl")).read_text("utf8").splitlines()):
            assert r["id"] in truth and not r.get("error")
            yield r

    # Reindex the two stored teacher orders by identity, before comparing policies.
    letters = "ABCDEFGHI"
    orders = ("123456789", "974812635")

    def logits(r):
        if set(r["lp"]) != set(letters):
            return None
        order = orders[r["shift"]]
        return [r["lp"][letters[order.index(i)]] for i in orders[0]]

    scores = {(r["id"], r["tiles"], r["shift"]): logits(r)
              for src in ("rollouts", "second_view") for r in rows(src)}
    crop = {(r["id"], r["tiles"], r["shift"]): logits(r)
            for r in rows("cropped") if r["layout"] == "+append"}
    assert len(scores) == 4400 and len(crop) == 440

    def combine(pair, blank=None, *, log_space=False):
        vectors = []
        for j, source in enumerate(pair):
            v = source if log_space else ce._softmax(source, ce.DEFAULT_CAST_TEMPERATURE)
            if blank:
                prior = blank[j] if log_space else ce._softmax(blank[j], ce.DEFAULT_CAST_TEMPERATURE)
                if log_space:
                    v = [p - 0.25 * b for p, b in zip(v, prior)]
                else:
                    v = ce._softmax([math.log(max(p, 1e-12)) - 0.25 * math.log(max(b, 1e-12))
                                     for p, b in zip(v, prior)])
            vectors.append(v)
        return [sum(group) / len(vectors) for group in zip(*vectors)]

    def best(v):
        return max(range(9), key=v.__getitem__)

    def add(bucket, orig, alt, target, view):
        delta = int(alt == target) - int(orig == target)
        bucket.update(n=1, before=int(orig == target), after=int(alt == target),
                      gained=int(delta > 0), lost=int(delta < 0), changed=int(orig != alt))
        bucket["net_view_" + str(view)] += delta

    raw, prob, center, zoom, duel = (Counter() for _ in range(5))
    for item in metadata:
        key, first = item["id"], item["first"]
        blank = [scores[key, "", i] for i in (0, 1)]
        for view, start in enumerate((first, (first - 1 + 4) % 9 + 1)):
            for tile in range(1, 10):
                if tile == start:
                    continue
                pair_id = f"{start}{tile}"
                pair = [scores[key, pair_id, i] for i in (0, 1)]
                if None in pair + blank:
                    continue
                add(raw, best(combine(pair, log_space=True)), best(combine(pair, blank, log_space=True)),
                    truth[key], view)
                base, adjusted = combine(pair), combine(pair, blank)
                a, b = sorted(range(9), key=base.__getitem__, reverse=True)[:2]
                add(prob, a, best(adjusted), truth[key], view)
                if tile == (2 if start == 5 else 5):
                    add(center, a, best(adjusted), truth[key], view)
                    u, v = (best(crop[key, pair_id, i]) for i in (0, 1))
                    switch = best(pair[0]) != best(pair[1]) and u == v == b
                    add(zoom, a, b if switch else a, truth[key], view)
    for r in rows("duels"):
        a, b = r["top"]
        switch = all(v["winner"] == b for v in r["votes"])
        duel.update(n=1, both_second=int(switch),
                    gated=int(switch and all(v["margin"] >= 0.80 for v in r["votes"])),
                    gained_no_gate=int(switch and truth[r["id"]] == b),
                    lost_no_gate=int(switch and truth[r["id"]] == a))
    assert (raw["n"], raw["gained"], raw["lost"]) == (1759, 34, 18)
    assert (prob["before"], prob["after"], prob["gained"], prob["lost"]) == (466, 468, 29, 27)
    assert (center["n"], center["before"], center["after"]) == (219, 61, 63)
    assert (zoom["gained"], zoom["lost"]) == (4, 3)
    assert duel == dict(n=219, both_second=27, gated=0, gained_no_gate=6, lost_no_gate=6)
    return dict(train_images=len(metadata), orders=2, prior_log_space=raw, prior_probability=prob,
                center_prior_probability=center, center_disagreement_horizontal_both_second=zoom,
                forced_pair=duel)


class Synthetic:
    names = list("甲乙丙丁戊己庚辛壬")

    def __init__(self):
        self.probs = [0.9] + [0.1 / 8] * 8
        self.calls = self.fail = 0
        self.actions = []

    async def score(self, prompt, ids, image):
        self.calls += 1
        if self.calls % 3 < self.fail:
            raise ValueError("synthetic missing score")
        return SimpleNamespace(probs=[self.probs[self.names.index(x)] for x in pp.parse_cast_candidates(prompt)])

    async def send(self, payload):
        self.actions.append(json.loads(payload))


async def match(mode):
    stub = Synthetic()
    h = pk_server.MatchSessionHandler(stub, help_if_free=True, smart_help=True, cast_ensemble=True,
                                      cast_temperature=ce.DEFAULT_CAST_TEMPERATURE)
    state = dict(number=13, phase="answer", rev=3, team="B", active="B", events=[], remaining=10,
                 kind="cast", picked=["B"], used={"B": 0}, tiles=[1, 5], image="mock",
                 prompt="候选名单：" + "、".join(stub.names))

    async def step(**changes):
        h.latest = dict(state, **changes)
        await h._decide_and_send(stub, h.latest)

    result = {}
    if mode == "excluded":
        stub.probs = [0.7, 0.27] + [0.03 / 7] * 7
        prior = dict(team="A", number=13, turn=1)
        state.update(tiles=[1, 5, 2], picked=["A", "B"],
                     events=[dict(prior, action="answer", value=stub.names[0]), dict(prior, action="wrong")])
        result["conditional_top1"] = round(stub.probs[1] / (1 - stub.probs[0]), 4)
    elif mode == "partial":
        stub.fail = 1
    elif mode == "pick":
        state.update(tiles=[5], picked=[])
    elif mode == "buzz":
        stub.probs = [0.35, 0.34] + [0.31 / 7] * 7
        state.update(tiles=[5], picked=[])
        await step(phase="preview", rev=1)
        await h.session._await_fast_if_needed()
        delay = AsyncMock()
        with patch.object(pk_server, "asyncio", SimpleNamespace(sleep=delay)):
            await step(phase="buzz", rev=2)
        delay.assert_awaited_once_with(0.8)
        result["requested_delay_s"] = delay.await_args.args[0]
    if mode != "buzz":
        await step()
    if mode == "pick":
        assert stub.actions[0]["value"] == 2 and stub.calls == 0
        result["picked_tile"] = 2
    else:
        c = h.session.best_candidate()
        assert c and c.valid
        result.update(confidence=round(c.confidence, 4), votes=c.meta["agreement_3way"],
                      valid_orders=len(c.meta["per_shift_top1"]))
    if mode == "partial":
        stub.fail = 3
        await step(rev=4, tiles=[1, 5, 2], remaining=19, hint="added", image="changed", used={"B": 1},
                   events=[dict(number=13, turn=1, team="B", action="help")])
        result["fallback_available"] = h.session.best_candidate() is not None
        assert not result["fallback_available"] and stub.calls == 9
    await h._close_current_session()
    result.update(score_calls=stub.calls, actions=[r["action"] for r in stub.actions])
    return result


async def main():
    with redirect_stdout(io.StringIO()):
        results = {k: await match(k) for k in ("complete", "partial", "excluded", "buzz", "pick")}
    assert [r["actions"] for r in results.values()] == [["answer"], ["help"], ["help"], ["buzz"], ["pick"]]
    assert results["partial"]["votes"] == results["partial"]["valid_orders"] == 2
    assert results["excluded"]["confidence"] == 0.27
    print(json.dumps(dict(synthetic=results, teacher_train_only=teacher_replay()), separators=(",", ":")))


if __name__ == "__main__":
    with patch.dict(os.environ, V6_BALANCED_CAST="1", V6_CAST_DEBIAS="0"):
        asyncio.run(main())
