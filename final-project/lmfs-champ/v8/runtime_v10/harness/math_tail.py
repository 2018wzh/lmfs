"""Bound the CALC generation phase without dropping faster sibling results."""

from __future__ import annotations
import asyncio
import time
from harness import trace_log


async def collect(session, requests, deadline: float, diagnostics: dict):
    """Return GenerationResult or None in each original slot. No retries.

    The caller passes the absolute deadline established before math fusion.
    A singleton batch uses the same Trace seeds, CALC stage, shared gate and
    per-session request registration as the original four-way batch.
    """
    started = time.monotonic()
    generation = session.generation_id
    budget = max(0.0, min(4.0, deadline - started, session.safe_remaining_ms() / 1000))
    reserve = min(budget, 0.35, max(0.075, 0.1 * budget))
    cutoff = started + budget - reserve
    dispatch_end = cutoff - min(0.03, 0.12 * (budget - reserve))
    reqs = list(requests)
    results = [None] * len(reqs)
    slots = [
        dict(
            index=i,
            request_id=req.request_id,
            max_tokens=req.max_tokens,
            status="queued",
            finish=None,
            tokens=0,
        )
        for i, req in enumerate(reqs)
    ]
    own_ids = {s["request_id"] for s in slots}
    if len(own_ids) != len(slots):
        raise ValueError("Duplicate CALC request IDs")
    limit = asyncio.Semaphore(max(1, session.max_inflight))

    def current():
        return (
            session.is_current(generation)
            and (not session.opponent_active)
            and own_ids.isdisjoint(session.aborted_request_ids)
        )

    async def one(index, req):
        slot = slots[index]
        try:
            async with limit:
                remaining = min(
                    dispatch_end - time.monotonic(), session.safe_remaining_ms() / 1000 - reserve
                )
                if remaining <= 0 or not current():
                    slot["status"] = "skipped" if current() else "stale"
                    return
                slot["status"] = "inflight"
                batch = await session.call_generate_many([req], timeout_s=remaining, max_inflight=1)
                response = batch[0] if batch else None
                now = time.monotonic()
                if not current():
                    slot["status"] = "stale"
                elif now >= cutoff or session.safe_remaining_ms() <= 0:
                    slot["status"] = "late"
                elif response is None:
                    slot["status"] = "expired" if now >= dispatch_end else "no_result"
                elif getattr(response, "request_id", req.request_id) != req.request_id:
                    slot["status"] = "id_mismatch"
                else:
                    slot.update(
                        status="completed",
                        finish=getattr(response, "finish_reason", None),
                        tokens=len(getattr(response, "token_ids", ()) or ()),
                    )
                    results[index] = response
        except asyncio.CancelledError:
            slot["status"] = "cancelled"
            raise
        except Exception as exc:
            slot.update(status="error", error=type(exc).__name__)
        finally:
            slot["elapsed_ms"] = round((time.monotonic() - started) * 1000, 2)

    tasks = []
    reason = "complete"
    try:
        if not current() or dispatch_end - time.monotonic() < 0.025:
            reason = "stale" if not current() else "short_budget"
        else:
            tasks = [asyncio.create_task(one(i, r)) for i, r in enumerate(reqs)]
            pending = set(tasks)
            while pending:
                remaining = min(cutoff - time.monotonic(), session.safe_remaining_ms() / 1000 - reserve)
                if remaining <= 0 or not current():
                    reason = "stale" if not current() else "cutoff"
                    break
                _, pending = await asyncio.wait(
                    pending, timeout=min(0.05, remaining), return_when=asyncio.FIRST_COMPLETED
                )
    except asyncio.CancelledError:
        reason = "cancelled"
        raise
    finally:
        closing = time.monotonic()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if not current() or reason == "cancelled":
            if reason != "cancelled":
                reason = "stale" if own_ids.isdisjoint(session.aborted_request_ids) else "cancelled"
            results[:] = [None] * len(reqs)
        for slot in slots:
            if slot["status"] == "queued":
                slot["status"] = "skipped"
        now = time.monotonic()
        diagnostics.update(
            reason=reason,
            budget_ms=round(budget * 1000, 2),
            reserve_ms=round(reserve * 1000, 2),
            dispatch_ms=round((dispatch_end - started) * 1000, 2),
            elapsed_ms=round((now - started) * 1000, 2),
            cleanup_ms=round((now - closing) * 1000, 2),
            remaining_ms=round(
                max(0.0, min(started + budget - now, session.safe_remaining_ms() / 1000)) * 1000, 2
            ),
            retained=sum((r is not None for r in results)),
            slots=slots,
        )
        trace_log.emit("math_tail", **diagnostics)
    return results
