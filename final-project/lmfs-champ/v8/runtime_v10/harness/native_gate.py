"""Adaptive native responses; independent evidence and the live session retain final authority."""

from __future__ import annotations
from harness import v10
import re, time
from decimal import Decimal, InvalidOperation
from harness import math_guard, trace_log
from harness.native_turn import examine


def settings(session, kind, hard=False):
    can_see = kind in ("math", "picture") and bool(session.state.get("image"))
    view = can_see
    reserve = 0.4 if kind == "math" else 0.6
    remaining = session.safe_remaining_ms() / 1000 - reserve
    max_time = 3.9 if kind == "math" else 2.75
    seconds = min(remaining, max_time)
    upper = 384 if hard else 256
    if kind == "riddle":
        upper = min(upper, 144)
    cap = max(32, min(upper, 16 * int(max(0.1, seconds - (0.34 if view else 0.18)) * 100 / 16)))
    return (view, "pick", seconds, cap)


async def solve(session, kind, hard, why):
    view, policy, seconds, cap = settings(session, kind, hard)
    if (
        seconds < 0.62
        or session.state.get("hint")
        or session.opponent_active
        or session.is_purged
        or session.excluded_answers
    ):
        trace_log.emit("native_route", subject=kind, reason="state_or_deadline", requested=False)
        return None
    trace_log.emit(
        "native_route",
        subject=kind,
        reason=why,
        requested=True,
        view=view,
        policy="pick",
        limit=cap,
        seconds=round(seconds, 4),
    )
    return await examine(session, kind, view, time.monotonic() + seconds, cap, policy="pick")


def same(a, b):
    try:
        return Decimal(str(a)) == Decimal(str(b))
    except (InvalidOperation, TypeError, ValueError):
        return False


async def math(session, baseline, fast):
    reason = baseline.get("source", "")
    cs = baseline.get("clusters") or []
    if (
        baseline.get("facts_verified")
        or reason in ("fast_plus_multi_calc_agree", "multi_calc_consensus")
        or (not baseline.get("conflict"))
    ):
        trace_log.emit("native_route", subject="math", reason="verified", requested=False)
        return baseline
    gen = session.generation_id
    hard = not cs or len(cs) > 2 or max((c.get("distinct_asts", 0) for c in cs), default=0) < 2
    result = await solve(session, "math", hard, "unresolved" if hard else "conflicting_programs")
    if not result:
        return baseline
    if result.state != "closed" or not session.is_current(gen) or session.opponent_active:
        return baseline
    raw = result.answer or ""
    answer = math_guard.strict_numeric(v10.final_line(raw))
    if not answer or len(answer) > 32 or session.is_excluded(answer):
        trace_log.emit("native_decision", subject="math", decision="invalid")
        return baseline
    supported = [i for i, c in enumerate(cs) if same(answer, c.get("value"))]
    old = (
        baseline.get("chosen")
        if baseline.get("valid") and (not fast or baseline.get("confidence", 0) >= 0.7)
        else fast
    )

    def emit(decision):
        trace_log.emit(
            "native_decision",
            subject="math",
            decision=decision,
            support=supported,
            fast_agrees=same(answer, fast),
            request=result.continuation or result.preview,
            after_view=result.after_view,
        )

    if same(answer, old):
        emit("confirmed")
        return baseline
    emit("corrected")
    return dict(baseline, chosen=answer, source="native_corrected", confidence=0.97, valid=True)


async def revise(session, kind, best, alternate):
    gen = session.generation_id
    if alternate == best.answer and kind != "picture":
        return alternate
    result = await solve(session, kind, False, "ambiguous_short_answer")
    if (
        not result
        or result.state != "closed"
        or (not session.is_current(gen))
        or session.opponent_active
    ):
        return alternate
    s = (result.answer or "").strip().strip('「」“”《》"。')
    if (
        not re.fullmatch("[\\w·、， .+\\-]{1,28}", s)
        or session.is_excluded(s)
        or s.startswith(("答案", "谜底"))
    ):
        trace_log.emit("native_decision", subject=kind, decision="invalid")
        return alternate
    if s == best.answer:
        decision = "confirmed"
    elif s == alternate:
        decision = "supports_second"
    elif alternate == best.answer or not alternate:
        decision = "new_proposal"
    else:
        decision = "no_consensus"
    trace_log.emit(
        "native_decision",
        subject=kind,
        decision=decision,
        request=result.continuation or result.preview,
        after_view=result.after_view,
    )
    if kind == "picture":
        return s
    if decision == "confirmed":
        return best.answer
    if decision == "new_proposal":
        return s
    return alternate
