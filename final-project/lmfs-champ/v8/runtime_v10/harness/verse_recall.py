"""Reversed clause completions and bidirectional scoring using only visible text."""

import asyncio
import math
import re
import time
from contracts import prompt_protocol as pp
from serving.backend import GenerationRequest
from harness import trace_log as audit
from harness.session import Candidate
from harness.poem_anchor import hints, interior_hint, matching_fills, fit_missing, recall_prompt
from harness.solvers import _clean_output


def widths(prompt):
    parts = re.split(
        "[^\\u3400-\\u9fff\\U00020000-\\U0002a6df＿_]+",
        "\n".join(pp.extract_poem_skeleton(prompt).body_lines),
    )
    return [n for part in parts if (n := sum((c in "＿_" for c in part)))]


def backward(prompt):
    old = "请按原序输出缺失汉字"
    if prompt.count(old) != 1:
        raise ValueError("unknown verse template")
    return prompt.replace(old, "请从最后一个缺句向前逐句补全，句内保持正序，连写缺失汉字")


def flip(text, sizes):
    if len(text) != sum(sizes):
        raise ValueError("wrong character count")
    at = 0
    parts = []
    for n in sizes:
        parts.append(text[at : at + n])
        at += n
    return "".join(parts[::-1])


def score_inputs(prompt, chars):
    sk = pp.extract_poem_skeleton(prompt)
    body = "\n".join(sk.body_lines)
    cut = max((i for i, c in enumerate(body) if c in pp.UNDERSCORE_CHARS)) + 1
    full = pp.reconstruct_poem(prompt, chars)
    cond = [(backward(pp.build_poem_prompt(prompt)), flip(chars, widths(prompt)))]
    suffix = pp.strip_non_cjk(body[cut:])
    if len(suffix) >= 4:
        other = full[:cut] + "".join(("＿" if pp.strip_non_cjk(c) else c for c in body[cut:]))
        cond.append((pp.build_poem_prompt(other), suffix))
    return cond


async def choose(session, direct):
    prompt = session.state.get("prompt", "")
    sk = pp.extract_poem_skeleton(prompt)
    n = sk.missing_count
    if not n:
        return None
    if sk.has_suffix_blanks and direct and direct.valid and (not direct.meta.get("repaired")):
        audit.emit("poem_recall", outcome="valid_suffix", missing_count=n)
        return None
    gen = session.generation_id
    p = pp.build_poem_prompt(prompt)
    bp = backward(p)
    cap = min(512, max(24, 3 * n))
    specs = [(p, t, False) for t in (0.2, 0.42, 0.6)]
    trace = []
    cues = hints(prompt)[:2]
    alt = None
    if sk.has_prefix_blanks and len(cues) == 2 and (session.safe_remaining_ms() > 600):
        alt = interior_hint(prompt, cues)
        if alt:
            cues[1] = alt
    trace.append(dict(anchor_queries=len(cues), alternate=bool(alt)))
    specs = [(recall_prompt(fragment), 0.0, False) for fragment in cues]
    if sk.has_prefix_blanks and (not sk.has_suffix_blanks):
        anchor = pp.strip_non_cjk(prompt)[-12:]
        specs.extend(
            [
                (f"[POEM]《诗经》以「{anchor}」结尾，背出含该末句的本章，不加标点。", 0.0, False),
                (bp + f"\n严格输出{n}个汉字。", 0.0, True),
            ]
        )
    specs.append((p, 0.33, False))
    valid = {}
    echoes = {}
    ambiguous = {"anchor": [], "title": []}

    def add(chars, origin):
        if len(chars) != n:
            return
        full = pp.reconstruct_poem(prompt, chars)
        if session.is_excluded(full):
            trace.append(dict(source=origin, reason="excluded"))
            return
        valid.setdefault(chars, []).append(origin)

    if direct and direct.valid:
        chars = direct.meta["missing_chars"]
        if direct.meta.get("repaired"):
            echoes[chars] = "fast_echo"
        else:
            add(chars, "direct")
    reqs = [
        GenerationRequest(
            q,
            max_tokens=(min(160, cap + 48) if q.startswith("[POEM]《诗经》以「") else 320)
            if q != p and (not rev)
            else cap,
            temperature=t,
            regex=f"[一-鿿]{{{n}}}" if rev else None,
        )
        for q, t, rev in specs
    ]
    budget = min(4.1, session.safe_remaining_ms() / 1000 - 0.15)
    if budget <= 0:
        return None
    title_job = None
    from harness.verse_title import title_lane

    async def query_title():
        await title_lane(session, prompt, add, trace, ambiguous=ambiguous["title"])

    title_job = asyncio.create_task(query_title())
    try:
        responses = await session.call_generate_many(reqs, timeout_s=budget, max_inflight=3)
        if title_job is not None:
            try:
                await asyncio.wait_for(title_job, max(0.01, session.safe_remaining_ms() / 1000 - 0.12))
            except Exception as exc:
                trace.append(dict(title_failure=type(exc).__name__))
    finally:
        if title_job is not None:
            if not title_job.done():
                title_job.cancel()
            await asyncio.gather(title_job, return_exceptions=True)
    for i, (reply, (q, _, rev)) in enumerate(zip(responses, specs)):
        if not reply:
            trace.append(dict(branch=i, reason="no_reply"))
            continue
        chars = pp.strip_non_cjk(_clean_output(reply.text))
        if q != p and (not rev):
            fills = matching_fills(prompt, chars)
            trace.append(
                dict(
                    branch=i,
                    anchor=True,
                    count=len(chars),
                    reason=reply.finish_reason,
                    matches=len(fills),
                    aligned=len(fills) == 1,
                )
            )
            if len(fills) == 1:
                add(next(iter(fills)), "anchor" + str(i))
            elif fills:
                ambiguous["anchor"].append(fills)
            continue
        row = dict(branch=i, reverse=rev, count=len(chars), reason=reply.finish_reason)
        trace.append(row)
        if len(chars) == n:
            add(
                flip(chars, widths(prompt)[::-1]) if rev else chars,
                ("reverse" if rev else "forward") + str(i),
            )
        elif len(chars) > n:
            recovered = fit_missing(prompt, chars, n)
            row["aligned"] = bool(recovered)
            if recovered:
                echoes[recovered] = "echo" + str(i)
    if not session.is_current(gen):
        return None
    if not valid:
        for chars, origin in echoes.items():
            add(chars, origin)
    if not valid and all(ambiguous.values()):
        common = set.intersection(*ambiguous["anchor"], *ambiguous["title"])
        trace.append(dict(intersection_count=len(common)))
        if len(common) == 1:
            add(next(iter(common)), "intersection")
    if not valid:
        audit.emit("poem_recall", outcome="no_candidate", missing_count=n, attempts=trace)
        return None
    choices = list(valid)
    winner = choices[0]
    scores = {}
    if (
        len(choices) > 1
        and getattr(session.backend, "tokenizer", None) is not None
        and (session.safe_remaining_ms() > 100)
    ):
        slots = asyncio.Semaphore(3)

        async def score_one(q, text):
            async with slots:
                v = await session.call_score_continuation([q], [text])
                if v is None or len(v.sequences) != 1:
                    raise ValueError("bad continuation score count")
                return v.sequences[0].total_logprob / len(text)

        pairs = [score_inputs(prompt, s) for s in choices]
        for s, row in zip(choices, pairs):
            row[0] = (p, s)
        tasks = [asyncio.create_task(score_one(q, t)) for row in pairs for q, t in row]
        try:
            vals = await asyncio.wait_for(
                asyncio.gather(*tasks), max(0.01, min(2.5, session.safe_remaining_ms() / 1000 - 0.05))
            )
            if not all((math.isfinite(x) for x in vals)):
                raise ValueError("nonfinite score")
            z = iter(vals)
            for s, row in zip(choices, pairs):
                fwd = next(z)
                back = next(z) if len(row) > 1 else 0.0
                scores[s] = fwd + back
            winner = max(choices, key=scores.get)
        except (ValueError, KeyError, TimeoutError, RuntimeError, TypeError, AttributeError) as exc:
            trace.append(dict(fallback=type(exc).__name__))
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    decision = "score" if scores else "first_valid"
    lanes = [
        {s for s, origins in valid.items() if any((o.startswith(key) for o in origins))}
        for key in ("anchor", "title")
    ]
    if (
        len(lanes[0]) == 1
        and lanes[0] == lanes[1]
        and all((lanes[0] <= fills for group in ambiguous.values() for fills in group))
    ):
        winner = next(iter(lanes[0]))
        decision = "anchor_and_title"
    trace.append(dict(anchor_options=len(lanes[0]), title_options=len(lanes[1]), decision=decision))
    if not session.is_current(gen):
        return None
    return Candidate(
        answer=pp.reconstruct_poem(prompt, winner),
        confidence=0.87,
        valid=True,
        source="verse_title",
        completed_at=time.monotonic(),
        meta=dict(
            missing_chars=winner,
            missing_count=n,
            attempts=trace,
            origins=valid,
            scores=scores,
            verify_decision=decision,
            candidates=[pp.reconstruct_poem(prompt, c) for c in choices],
        ),
    )
