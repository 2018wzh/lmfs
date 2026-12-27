"""Run with the released runtime on PYTHONPATH. All generation replies are synthetic."""

import asyncio
import json
import os
from collections import Counter
from unittest.mock import patch

from contracts import prompt_protocol as pp
from harness.poem_anchor import align, hints, recall_prompt
from harness.session import QuestionSession
from harness.solvers import PoemSolver, _clean_output
from harness.verse_title import full_prompt, infer_title
from serving.backend import GenerationResult


class SyntheticBackend:
    tokenizer = None

    def __init__(self, prompt, *, fast="", forward="", repair="", anchor="", title=""):
        self.calls = Counter()
        self.direct = pp.build_poem_prompt(prompt)
        self.fast, self.forward, self.repair = fast, forward, repair
        name = "甲·乙·丙"
        self.replies = {full_prompt(name): ("recite_title", title)}
        for cue in hints(prompt):
            self.replies[recall_prompt(cue)] = ("anchor", anchor)
            self.replies[infer_title(cue)] = ("infer_title", name if title else "")

    async def generate(self, request):
        if request.prompt == self.direct:
            kind, text = ("forward", self.forward) if self.calls["fast"] else ("fast", self.fast)
        elif request.prompt.startswith(self.direct):
            kind, text = "repair", self.repair
        else:
            kind, text = self.replies[request.prompt]
        self.calls[kind] += 1
        self.calls["regex"] += int(request.regex is not None)
        return GenerationResult(request.request_id, text, (), "stop", None, 0.0)


async def probe(prompt, **replies):
    backend = SyntheticBackend(prompt, **replies)
    solver = PoemSolver()
    session = QuestionSession("synthetic", "poem", backend, solver=solver,
                              state={"prompt": prompt}, deadline_s=10)
    fast = await solver.fast(session)
    session.record_candidate(fast)
    verified = await solver.verify(session)
    return fast, verified, backend.calls


def exact_fills(prompt, recalled):
    """Use the release aligner per window to retain distinct exact matches."""
    body = "".join(pp.extract_poem_skeleton(prompt).body_lines)
    width = len(pp.strip_non_cjk(body)) + sum(c in pp.UNDERSCORE_CHARS for c in body)
    text = pp.strip_non_cjk(recalled)
    return {fill for i in range(len(text) - width + 1)
            if (fill := align(prompt, text[i:i + width])) is not None}


async def main():
    visible, fill, other, third, fourth = "青红蓝绿", "东西南北", "甲乙丙丁", "春夏秋冬", "金木水火"
    prefix, suffix = "____" + visible, visible + "____"

    fast, verified, calls = await probe(suffix, fast=other, anchor=visible + fill, title=visible + fill)
    assert fast.valid and fast.meta["missing_chars"] != fill and verified is None
    assert calls == Counter(fast=1)
    stats = {"suffix_calls": calls["fast"]}

    recovered = repairs = 0
    for prompt, echo in ((prefix, fill + visible), (suffix, visible + fill)):
        fast, verified, calls = await probe(prompt, fast=echo, forward=echo, repair=echo)
        assert not fast.valid and verified is None
        assert calls["forward"] == 1 and calls["repair"] == 3 and calls["regex"] == 0
        assert align(prompt, echo) == fill
        recovered += 1
        repairs += calls["repair"]
    stats.update(echo_alignment_recoveries=recovered, unconstrained_repairs=repairs)

    left = other + visible + fill + visible
    right = fill + visible + third + visible
    _, verified, calls = await probe(prefix, anchor=left, title=right)
    assert calls["anchor"] == calls["recite_title"] == 1 and verified is None
    assert align(prefix, left) is None and align(prefix, right) is None
    a, b = exact_fills(prefix, left), exact_fills(prefix, right)
    assert len(a) == len(b) == 2 and a & b == {fill}
    assert len(a & exact_fills(prefix, left)) == 2
    assert not a & exact_fills(prefix, third + visible + fourth + visible)
    assert align(prefix, (fill + visible) * 2) == fill
    assert align(prefix, fill + fourth) is None and align("____", fill) is None
    stats.update(ambiguous_counts=[len(a), len(b)], intersection_count=len(a & b))

    long_prompt = prefix + fill + other + third + fourth
    fast, verified, calls = await probe(long_prompt, fast=other, anchor=fill + long_prompt[4:])
    assert fast.valid and verified.meta["missing_chars"] == fill
    assert set(verified.meta["origins"][fill]) == {"anchor0", "anchor1"}
    assert not verified.meta["scores"] and calls["recite_title"] == 0
    assert len(hints(long_prompt)) == 4 and calls["anchor"] == 2
    stats.update(cue_count=len(hints(long_prompt)), same_route_votes=calls["anchor"])

    labeled = "答案：" + fill
    _, verified, calls = await probe(prefix, forward=labeled)
    assert calls["forward"] == 1 and verified is None and _clean_output(labeled) == fill
    stats.update(forward_label_rejected=True, ok=True)
    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    with patch.dict(os.environ, V6_VERSE_MODE="title", V6_POEM_WIDTH="3",
                    V6_POEM_EARLY="0", V6_POEM_REVERSE="1"):
        asyncio.run(main())
