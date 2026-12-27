"""Write the contestant's own observable reasoning trace, independently of the judge.

A connection owns one stream. Tasks inherit their original context, so late events
keep the revision and generation they started with. The solver never reads the log.
"""

from __future__ import annotations
import asyncio
import contextvars
import functools
import hashlib
import json
import math
import os
import queue
import sys
import threading
import time
import uuid
from pathlib import Path

_log = contextvars.ContextVar("match_log", default=None)
_frame = contextvars.ContextVar("match_frame", default={})
_SCALARS = (
    "mode",
    "confidence",
    "policy",
    "rule",
    "passed",
    "total",
    "stage_completed",
    "valid_votes",
    "valid_orders",
    "missing_orders",
    "disagreement",
    "fallback_reason",
    "agreement_3way",
    "top2_stable",
    "jsd",
    "margin",
    "fusion_reason",
    "fused",
    "tests_total",
    "tests_passed",
    "valid_candidates",
    "candidates_count",
    "replaced_c0",
    "replace_reason",
    "repaired",
    "raw_ast_valid",
    "submitted_ast_valid",
    "verify_decision",
    "numeric_evidence_count",
    "retryable",
    "conflict",
    "missing_count",
    "think_overflow",
    "top_question_score",
    "repair_triggered",
    "facts_verified",
    "vote_shape",
    "pre_vote_decision",
    "pre_vote_confidence",
)


def digest(text):
    return hashlib.sha256(text.encode("utf8", "replace")).hexdigest()


def capsule(c):
    if c is None or (_log.get() is None and _local_events.get() is None):
        return None
    meta = c.meta or {}
    evidence = {k: meta[k] for k in _SCALARS if k in meta}
    for k in ("tests_used", "per_shift_top1", "label_scores", "attempts", "ops_attempted"):
        if k in meta:
            evidence[k] = meta[k]
    if isinstance(meta.get("cast_alt"), dict):
        evidence["cast_alt"] = {
            k: v
            for k, v in meta["cast_alt"].items()
            if isinstance(v, (bool, int, float, str)) or v is None
        }
    if "clusters" in meta:
        evidence["clusters"] = [
            {
                k: r[k]
                for k in (
                    "value",
                    "sources",
                    "has_fast",
                    "distinct_asts",
                    "size",
                    "score",
                    "gold_pass",
                    "silver_pass",
                    "bronze_pass",
                    "contains_c0",
                    "rep_source",
                    "members",
                    "pass_mask",
                )
                if k in r
            }
            for r in meta["clusters"]
            if isinstance(r, dict)
        ]
    diag = meta.get("diagnostics", {})
    if isinstance(diag, dict):
        evidence.update(
            {
                k: diag[k]
                for k in (
                    "turn",
                    "remaining",
                    "yes_count",
                    "adaptive_aggressive",
                    "last_own_guess_turn",
                    "fallback_used",
                    "attempts",
                    "guess_trigger",
                    "protected_source",
                    "duplicate_asts",
                    "dropped_counts",
                )
                if k in diag
            }
        )
    if isinstance(meta.get("origins"), dict):
        scores = meta.get("scores", {})
        evidence["options"] = [
            {"answer_hash": digest(txt), "sources": v, "score": scores.get(txt)}
            for txt, v in meta["origins"].items()
        ]
    return dict(
        answer=c.answer, source=c.source, valid=c.valid, confidence=c.confidence, evidence=evidence
    )


class Recorder:
    def __init__(self, folder, limit=4096):
        self.key = uuid.uuid4().hex
        self.folder = Path(folder)
        self.path = self.folder / ("trace-" + self.key + ".jsonl")
        self.start = time.monotonic_ns()
        self.fifo = queue.Queue(maxsize=limit)
        self.end = threading.Event()
        self.failed = threading.Event()
        self.check_lock = threading.Condition()
        self.pending = 0
        self.unfinished = 0
        self.dropped = 0
        self.worker = threading.Thread(target=self._drain, daemon=True, name="match-evidence")
        self.worker.start()

    def put(self, event, frame, data):
        if self.end.is_set() or self.failed.is_set():
            self.dropped += 1
            return
        try:
            self.fifo.put_nowait((time.monotonic_ns(), event, frame, data))
        except queue.Full:
            self.dropped += 1

    def _drain(self):
        try:
            self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf8", buffering=1) as out:
                n = 0
                while True:
                    try:
                        stamp, event, frame, data = self.fifo.get(timeout=0.05)
                    except queue.Empty:
                        if self.end.is_set() and self.fifo.empty():
                            break
                        continue
                    row = dict(
                        seq=n,
                        at_ms=round((stamp - self.start) / 1e6, 3),
                        event=event,
                        **frame,
                        data=data,
                    )
                    try:
                        line = json.dumps(
                            row, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                        )
                    except (ValueError, TypeError, OverflowError):
                        self.dropped += 1
                        line = json.dumps(dict(seq=n, event="serialization_failure", failed_event=event))
                    print(line, file=out)
                    n += 1
                print(
                    json.dumps(
                        dict(
                            event="sealed",
                            seq=n,
                            dropped=self.dropped,
                            unfinished_checks=self.unfinished,
                            complete=self.dropped == 0 and not self.unfinished,
                            connection=self.key,
                        )
                    ),
                    file=out,
                )
                out.flush()
                os.fsync(out.fileno())
        except Exception as exc:
            self.failed.set()
            print("TRACE_WRITE_FAILED", self.key, type(exc).__name__, file=sys.stderr, flush=True)

    def _finish(self, phase, reason, timeout):
        # A cancelled to_thread call may still have a running sandbox worker.
        with self.check_lock:
            self.check_lock.wait_for(lambda: self.pending == 0, timeout=timeout)
            self.unfinished = self.pending
            if phase is not None:
                self.put("closed", {}, dict(last_phase=phase, reason=reason))
            self.end.set()
        self.worker.join(3)

    async def close(self, phase=None, reason=None, timeout=3):
        await asyncio.to_thread(self._finish, phase, reason, timeout)
        if self.worker.is_alive() or self.failed.is_set() or self.dropped or self.unfinished:
            print("TRACE_INCOMPLETE", self.key, self.dropped, file=sys.stderr, flush=True)
            return False
        return True


_local_events = contextvars.ContextVar("eval_events", default=None)


def begin_local():
    # The Dev evaluator owns the list, never the solver or search procedure.
    sink = {"events": [], "dropped": 0, "start": time.monotonic()}
    return sink, _local_events.set(sink)


def finish_local(sink, key):
    _local_events.reset(key)
    return dict(events=list(sink["events"]), dropped=sink["dropped"])


def emit(event, **data):
    local = _local_events.get()
    if local is not None:
        if len(local["events"]) >= 192:
            local["dropped"] += 1
        else:
            local["events"].append(
                dict(event=event, ms=round(1000 * (time.monotonic() - local["start"]), 2), fields=data)
            )
    sink = _log.get()
    if sink is not None:
        sink.put(event, _frame.get(), data)


def bind(state, gen=None):
    if _log.get() is None:
        return
    _frame.set(
        {k: state.get(k) for k in ("rev", "number", "kind", "turn", "phase", "team", "active")}
        | {"generation": gen}
    )


def cleanup(session, event, **fields):
    if _log.get() is None:
        return
    prev = _frame.get()
    subject = {
        k: session.state.get(k) for k in ("rev", "number", "kind", "turn", "phase", "team", "active")
    }
    subject["generation"] = session.generation_id
    _log.get().put(
        event, subject, dict(trigger_rev=prev.get("rev"), trigger_number=prev.get("number"), **fields)
    )


def snapshot(state):
    if _log.get() is None:
        return
    history = [
        {k: e.get(k) for k in ("action", "team", "turn", "rev")}
        for e in state.get("events") or ()
        if isinstance(e, dict)
    ]
    emit(
        "snapshot",
        budget_s=state.get("remaining"),
        hint=bool(state.get("hint")),
        inherited=state.get("inherited"),
        tiles=list(state.get("tiles") or ()),
        used=(state.get("used") or {}).get(state.get("team")),
        paused=bool(state.get("paused")),
        history=history,
    )


def record_play(fn):
    @functools.wraps(fn)
    async def wrap(self, ws):
        folder = os.getenv("LMFS_TRACE_DIR")
        if not folder:
            return await fn(self, ws)
        trace = Recorder(folder)
        key = _log.set(trace)
        rev = _frame.set({})
        reason = "disconnected"
        try:
            emit(
                "connected",
                connection=trace.key,
                wall_time_ns=time.time_ns(),
                schema=1,
                weight="base_mb",
                policy="P2",
            )
            result = await fn(self, ws)
            if self.latest.get("phase") in ("finished", "aborted"):
                reason = self.latest["phase"]
            return result
        except BaseException as exc:
            reason = type(exc).__name__
            raise
        finally:
            _frame.reset(rev)
            _log.reset(key)
            await trace.close(self.latest.get("phase") or "no_snapshot", reason)

    return wrap


def observe(fn):
    """Only record public return values, not prompts, images, hidden states or server secrets."""

    @functools.wraps(fn)
    async def wrap(self, *args, **kwargs):
        if _log.get() is None:
            return await fn(self, *args, **kwargs)
        op = fn.__name__
        req = args[0] if args else kwargs.get("request")
        rid = getattr(req, "request_id", None) or uuid.uuid4().hex
        prompt = getattr(req, "prompt", req)
        prefix = prompt.partition("\n")[0] if isinstance(prompt, str) else ""
        tag = (
            prefix
            if prefix.startswith("[")
            and prefix.endswith("]")
            and len(prefix) < 22
            and prefix[1:-1].replace("_", "").isalpha()
            and prefix.isascii()
            else None
        )
        emit(
            "model_begin",
            op=op,
            request=rid,
            tag=tag,
            limit=getattr(req, "max_tokens", None),
            student_native=bool(getattr(req, "native", False)),
            seed=getattr(req, "seed", None),
            prompt_sha=digest(prompt) if isinstance(prompt, str) else None,
            temperature=getattr(req, "temperature", None),
            constrained=bool(getattr(req, "regex", None)),
        )
        try:
            result = await fn(self, *args, **kwargs)
        except BaseException as exc:
            emit(
                "model_end",
                op=op,
                request=rid,
                status="cancelled" if isinstance(exc, asyncio.CancelledError) else "error",
                exception=type(exc).__name__,
            )
            raise
        extra = {}
        if op == "generate":
            extra = dict(
                visible_text=result.text,
                finish=result.finish_reason,
                tokens=len(result.token_ids),
                ttft_ms=result.ttft_ms,
            )
        elif op == "score":
            extra = dict(ids=list(result.token_ids), probabilities=list(result.probs), top=result.top1)
        else:
            extra = dict(
                scores=[
                    v.total_logprob if math.isfinite(v.total_logprob) else None for v in result.sequences
                ]
            )
        emit("model_end", op=op, request=rid, status="ok", elapsed_ms=result.elapsed_ms, **extra)
        return result

    return wrap


class Checks:
    """Runs on the existing sandbox threads. No contents of tasks or expected tests are copied."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        handler = getattr(self.inner, name)
        if name not in (
            "verify_code",
            "verify_code_matrix",
            "run_arc_program",
            "eval_arc_program_detailed",
            "eval_math_calc",
        ):
            return handler

        def capture(*args, **kwargs):
            try:
                result = handler(*args, **kwargs)
            except Exception as exc:
                emit("check", op=name, status="error", exception=type(exc).__name__)
                raise
            if _log.get() is not None:
                try:
                    rows = result if isinstance(result, list) else [result]
                    sources = args[0] if name == "verify_code_matrix" else [args[0]]
                    for i, r in enumerate(rows):
                        if not isinstance(r, dict):
                            continue
                        out = {
                            k: r[k]
                            for k in ("passed", "total", "status", "elapsed_ms", "error_type")
                            if k in r
                        }
                        out["passes"] = [bool(case.get("passed")) for case in r.get("cases", [])]
                        if name == "eval_math_calc":
                            out["value"] = r.get("result")
                        emit("check", op=name, index=i, code_hash=digest(sources[i]), **out)
                except Exception as exc:
                    emit("check_capture_failed", op=name, exception=type(exc).__name__)
            return result

        def call(*args, **kwargs):
            sink = _log.get()
            if sink is None:
                return handler(*args, **kwargs)
            with sink.check_lock:
                sink.pending += 1
            try:
                return capture(*args, **kwargs)
            finally:
                with sink.check_lock:
                    sink.pending -= 1
                    sink.check_lock.notify_all()

        return call
