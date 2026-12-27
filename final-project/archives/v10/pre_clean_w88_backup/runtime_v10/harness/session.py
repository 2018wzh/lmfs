"""Event-driven per-question session matching the lmfs.v1 arena lifecycle."""
from __future__ import annotations

import asyncio
from contextlib import nullcontext
from decimal import Decimal, InvalidOperation
import re
from collections.abc import Sequence
import enum
import math
import time
import uuid
from harness import hybrid_decision as hybrid
from harness.v8 import on
from serving.backend import subject_scope
from harness import trace_log as audit
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable


class Priority(enum.IntEnum):
    """Scheduling priority invariant: immediate_submit > fast > necessary_verify > optional_sampling."""

    IMMEDIATE_SUBMIT = 0
    FAST = 1
    NECESSARY_VERIFY = 2
    OPTIONAL_SAMPLING = 3


def normalize_answer_key(text: str) -> str:
    return text.strip().casefold()


@dataclass(frozen=True)
class Candidate:
    answer: str
    confidence: float
    valid: bool
    source: str
    completed_at: float
    meta: dict[str, Any] = field(default_factory=dict)


class QuestionSession:
    """Manages one question's deadlines, stale-result guards, cancellations, and anytime candidates."""

    def __init__(
        self,
        question_id: str,
        kind: str,
        backend: Any,
        *,
        solver: Any = None,
        state: dict[str, Any] | None = None,
        deadline_s: float | None = None,
        submit_margin_ms: float = 300.0,
        max_inflight: int = 6,
        max_speculative_rounds: int = 2,
        generation_id: str | None = None,
        buzz_threshold: float = 0.55,
        on_buzz: Callable[[QuestionSession, Candidate | None], bool] | None = None,
        on_submit: Callable[[Candidate | None], Awaitable[None]] | None = None,
    ) -> None:
        self.question_id = question_id
        self.kind = kind
        self.v8_speed=70.
        self.v8_prefill=.2
        self.changed=asyncio.Event()
        self.backend = backend
        self.solver = solver
        self.state: dict[str, Any] = dict(state) if state else {}
        self.submit_margin_ms = float(submit_margin_ms)
        self.max_inflight = max(1, int(max_inflight))
        self.max_speculative_rounds = max(0, int(max_speculative_rounds))
        self.deadline_at: float | None = None
        if deadline_s is not None:
            self.set_deadline(deadline_s)
        self.generation_id: str = generation_id or uuid.uuid4().hex
        self.buzz_threshold = float(buzz_threshold)
        self._on_buzz = on_buzz
        self._on_submit = on_submit

        self.candidates: list[Candidate] = []
        self.numeric_first: Candidate | None = None
        self._verified = None
        self._input_key = None
        self.last_verify_error = None
        self.excluded_answers: set[str] = set()
        self.wrong_answers: list[str] = []
        self._excluded_keys = set()
        self.cast_backup: Candidate | None = None
        self.aborted_request_ids: list[str] = []
        self.math_numeric_evidence: list[dict[str, Any]] = []
        self.own_answer_turn = False
        self.opponent_active: bool = False
        self._purged: bool = False

        # Active backend request registry: request_id -> asyncio.Task | None (registered BEFORE dispatch).
        self._active_requests: dict[str, asyncio.Task[Any] | None] = {}
        # Named session tasks: name -> (priority, asyncio.Task)
        self._tasks: dict[str, tuple[Priority, asyncio.Task[Any]]] = {}

    @property
    def is_purged(self) -> bool:
        return self._purged

    def set_deadline(self, remaining_s: float | None) -> None:
        if remaining_s is None:
            self.deadline_at = None
        else:
            self.deadline_at = time.monotonic() + max(0.0, float(remaining_s))

    def remaining_ms(self) -> float:
        if self.deadline_at is None:
            return float("inf")
        return (self.deadline_at - time.monotonic()) * 1000.0

    def safe_remaining_ms(self) -> float:
        return self.remaining_ms() - self.submit_margin_ms

    def is_current(self, generation_id: str) -> bool:
        return (not self._purged) and generation_id == self.generation_id

    # ------------------------------------------------------------------
    # Request & task registry with true backend abort
    # ------------------------------------------------------------------

    def register_request(self, request_id: str, task: asyncio.Task[Any] | None = None) -> None:
        self._active_requests[request_id] = task or asyncio.current_task()

    def unregister_request(self, request_id: str) -> None:
        self._active_requests.pop(request_id, None)

    def active_request_ids(self) -> tuple[str, ...]:
        return tuple(self._active_requests.keys())

    def schedule_task(
        self,
        name: str,
        coro: Awaitable[Any],
        *,
        priority: Priority = Priority.NECESSARY_VERIFY,
    ) -> asyncio.Task[Any]:
        if priority == Priority.IMMEDIATE_SUBMIT:
            self._cancel_lower_priority(priority)
        existing = self._tasks.pop(name, None)
        if existing is not None and not existing[1].done():
            existing[1].cancel()
        task = asyncio.create_task(coro)
        self._tasks[name] = (priority, task)
        task.add_done_callback(lambda t, n=name: self._cleanup_task(n, t))
        return task

    def _cleanup_task(self, name: str, task: asyncio.Task[Any]) -> None:
        entry = self._tasks.get(name)
        if entry is not None and entry[1] is task:
            self._tasks.pop(name, None)

    def _cancel_lower_priority(self, threshold: Priority) -> None:
        current = asyncio.current_task()
        for name, (prio, task) in list(self._tasks.items()):
            if prio > threshold and task is not current and not task.done():
                task.cancel()

    async def cancel_all(self, *, keep_priority_lte: Priority | None = None) -> list[str]:
        """Cancel asyncio tasks AND invoke backend.cancel(request_id) to stop server-side generation."""
        current = asyncio.current_task()
        request_ids = list(self._active_requests.keys())
        tasks_to_await: list[asyncio.Task[Any]] = []

        for name, (prio, task) in list(self._tasks.items()):
            if keep_priority_lte is not None and prio <= keep_priority_lte:
                continue
            self._tasks.pop(name, None)
            if task is not current and not task.done():
                task.cancel()
                tasks_to_await.append(task)

        # Invoke backend abort hook for every registered request ID (not just Task.cancel()).
        aborted: list[str] = []
        cancel_fn = getattr(self.backend, "cancel", None)
        for rid in request_ids:
            if rid in self.aborted_request_ids:
                continue
            aborted.append(rid)
            self.aborted_request_ids.append(rid)
            if cancel_fn is not None:
                try:
                    await cancel_fn(rid)
                except Exception:
                    pass
            task = self._active_requests.pop(rid, None)
            if task is not None and task is not current and not task.done():
                task.cancel()
                tasks_to_await.append(task)

        if tasks_to_await:
            await asyncio.gather(*tasks_to_await, return_exceptions=True)

        if request_ids or tasks_to_await:
            audit.cleanup(self,"cancel",aborted=aborted,tasks=len(tasks_to_await))
        return aborted

    def purge(self) -> None:
        """Rotate generation_id and clear all per-question state (strict zero cross-question leakage)."""
        audit.cleanup(self,"purged",question=self.question_id,
                   candidates=len(self.candidates),cancelled=len(self.aborted_request_ids))
        self._purged = True
        self.own_answer_turn = False
        self.generation_id = uuid.uuid4().hex
        self.numeric_first = self._verified = None
        self.candidates.clear()
        self.excluded_answers.clear()
        self.wrong_answers.clear()
        self._excluded_keys.clear()
        self.cast_backup = None
        self.math_numeric_evidence.clear()
        self.state.clear()
        self._active_requests.clear()
        self._tasks.clear()
        self.opponent_active = False

    # ------------------------------------------------------------------
    # Stale-guarded backend wrappers
    # ------------------------------------------------------------------

    def _request_scope(self):
        if getattr(self.backend, "_gate", None) is None:
            return nullcontext()
        deadline = (None if self.deadline_at is None else
                    self.deadline_at - self.submit_margin_ms / 1000)
        first = (self.state.get("phase") == "answer" and self.state.get("team") is not None
                 and self.state.get("active") == self.state.get("team")
                 and not any(c.valid and not self.is_excluded(c.answer) for c in self.candidates))
        if on("FLEX_BUDGET") and not self.state.get("phase") and not self.candidates:
            first = True  # Dev evaluator has no arena phase.
        return self.backend.request_scope(deadline, first=first)

    async def call_generate(self, request: Any) -> Any | None:
        """Register request_id BEFORE dispatch, abort on stale generation_id."""
        if self.opponent_active:
            return None
        gen_id = self.generation_id
        request=hybrid.limit(self,request)
        if request is None:return None
        rid = request.request_id
        if not self.is_current(gen_id):
            return None
        self.register_request(rid)
        try:
            with subject_scope(self.kind), self._request_scope():
                result = await self.backend.generate(request)
            if on("FLEX_BUDGET"):hybrid.observe(self,result)
            if not self.is_current(gen_id):
                return None
            return result
        except asyncio.CancelledError:
            # wait_for can expire before cancel_all sees the request. Abort
            # it here while the id is still registered, exactly once.
            if rid not in self.aborted_request_ids:
                self.aborted_request_ids.append(rid)
                cancel = getattr(self.backend, "cancel", None)
                if cancel is not None:
                    try:
                        await cancel(rid)
                    except Exception:
                        pass
            raise
        finally:
            self.unregister_request(rid)

    async def call_generate_many(
        self,
        requests: Sequence[Any],
        *,
        timeout_s: float | None = None,
        max_inflight: int | None = None,
    ) -> list[Any | None]:
        """Register all request_ids BEFORE dispatch, enforce safe deadline, abort on stale generation_id."""
        if self.opponent_active:
            return [None] * len(requests)
        req_list = [hybrid.limit(self,r,timeout_s) for r in requests]
        if any(r is None for r in req_list):return [None]*len(req_list)
        if not req_list:
            return []
        gen_id = self.generation_id
        if not self.is_current(gen_id):
            return [None] * len(req_list)
        rem = self.safe_remaining_ms() / 1000.0
        if timeout_s is not None:
            rem = min(rem, max(0.0, float(timeout_s)))
        if rem <= 0:
            return [None] * len(req_list)

        limit = max(1, int(max_inflight if max_inflight is not None else self.max_inflight))
        if self.kind in ("code", "math", "arc") and hybrid.pressured(self):
            limit = min(limit, 2)
        if on("ARENA_P0") and getattr(self,"shadow",False):limit=1
        deadline = None if math.isinf(rem) else time.monotonic() + rem
        rids = [req.request_id for req in req_list]
        for rid in rids:
            self.register_request(rid)
        try:
            gen_many = getattr(self.backend, "generate_many", None)
            if gen_many is not None:
                with subject_scope(self.kind), self._request_scope():
                    results = await gen_many(req_list, deadline=deadline, max_inflight=limit)
            else:
                sem = asyncio.Semaphore(limit)
                results = [None] * len(req_list)

                async def _run_one(idx: int, req: Any) -> None:
                    if deadline is not None and deadline - time.monotonic() <= 0:
                        return
                    try:
                        async with sem:
                            if deadline is not None:
                                r = deadline - time.monotonic()
                                if r <= 0:
                                    return
                                results[idx] = await asyncio.wait_for(self.backend.generate(req), timeout=r)
                            else:
                                results[idx] = await self.backend.generate(req)
                    except asyncio.CancelledError:
                        cancel_fn = getattr(self.backend, "cancel", None)
                        if cancel_fn is not None:
                            try:
                                await cancel_fn(req.request_id)
                            except Exception:
                                pass
                        raise
                    except (asyncio.TimeoutError, Exception):
                        cancel_fn = getattr(self.backend, "cancel", None)
                        if cancel_fn is not None:
                            try:
                                await cancel_fn(req.request_id)
                            except Exception:
                                pass
                        results[idx] = None

                with subject_scope(self.kind):
                    tasks = [asyncio.create_task(_run_one(i, req)) for i, req in enumerate(req_list)]
                try:
                    await asyncio.gather(*tasks)
                except asyncio.CancelledError:
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise

            if not self.is_current(gen_id):
                return [None] * len(req_list)
            if on("FLEX_BUDGET"):
                for r in results:hybrid.observe(self,r)
            return list(results)
        finally:
            for rid in rids:
                self.unregister_request(rid)

    async def call_score(self, prompt: str, token_ids: Any, image: Any = None) -> Any | None:
        """Non-streaming score guarded against late writes into a newer question."""
        gen_id = self.generation_id
        if not self.is_current(gen_id):
            return None
        with subject_scope(self.kind), self._request_scope():
            result = await self.backend.score(prompt, token_ids, image)
        if not self.is_current(gen_id):
            return None
        return result

    async def call_score_continuation(
        self,
        prompts: Any,
        continuations: Any,
        image: Any = None,
    ) -> Any | None:
        gen_id = self.generation_id
        if not self.is_current(gen_id):
            return None
        with subject_scope(self.kind), self._request_scope():
            result = await self.backend.score_continuation(prompts, continuations, image)
        if not self.is_current(gen_id):
            return None
        return result

    # ------------------------------------------------------------------
    # Candidate ranking & strict protection
    # ------------------------------------------------------------------

    def _answer_key(self, answer):
        key = normalize_answer_key(answer)
        if self.kind == "math" and not self.state.get("hint"):
            try:
                n = Decimal(key.replace("−", "-").replace(",", ""))
                if n.is_finite():
                    return n
            except InvalidOperation:
                pass
        if self.kind == "arc":
            return "".join(key.split())
        if self.kind in ("poem", "picture", "riddle", "object"):
            return re.sub(r"[\s，。、！？!?.,]+", "", key)
        return key

    def is_excluded(self, answer: str) -> bool:
        return (normalize_answer_key(answer) in self.excluded_answers or
                (bool(self._excluded_keys) and self._answer_key(answer) in self._excluded_keys))

    def record_candidate(
        self,
        candidate: Candidate | None,
        *,
        generation_id: str | None = None,
        protect_valid: bool = False,
    ) -> bool:
        if candidate is None:
            return False
        gid = self.generation_id if generation_id is None else generation_id
        if not self.is_current(gid):
            audit.emit("candidate_discarded",source=candidate.source,reason="old_generation")
            return False
        if protect_valid and not candidate.valid:
            if any(c.valid and not self.is_excluded(c.answer) for c in self.candidates):
                audit.emit("candidate_discarded",source=candidate.source,reason="invalid_replacement")
                return False
        if candidate.source == "math_fast" and candidate.valid and self.numeric_first is None:
            self.numeric_first = candidate
        self.candidates.append(candidate)
        self.changed.set()
        audit.emit("candidate",entry=audit.capsule(candidate),excluded=self.is_excluded(candidate.answer))
        return True

    def exclude_answers(self, wrong_answers: list[str] | tuple[str, ...] | set[str]) -> list[Candidate]:
        """Exclude wrong answers and return the updated ranking."""
        for ans in wrong_answers:
            if isinstance(ans, str) and ans.strip():
                if not self.is_excluded(ans):
                    self.wrong_answers.append(ans.strip())
                self.excluded_answers.add(normalize_answer_key(ans))
                self._excluded_keys.add(self._answer_key(ans))
        # Ask solver to re-rank or rebuild candidate list from stored scores if supported.
        if self.solver is not None and hasattr(self.solver, "rerank_with_exclusions"):
            updated = self.solver.rerank_with_exclusions(self)
            if updated is not None:
                self.candidates.extend(updated)
                for c in updated:
                    audit.emit("rerank",entry=audit.capsule(c))
        return self.ranked_candidates()

    def ranked_candidates(self) -> list[Candidate]:
        non_excluded = [c for c in self.candidates if c.answer.strip() and not self.is_excluded(c.answer)]
        # Valid strictly outranks invalid; then confidence; then recency (later verified wins ties).
        non_excluded.sort(
            key=lambda c: (1 if c.valid else 0, float(c.confidence), c.completed_at),
            reverse=True,
        )
        return non_excluded

    def best_candidate(self) -> Candidate | None:
        ranked = self.ranked_candidates()
        if ranked:
            return ranked[0]
        return None

    # ------------------------------------------------------------------
    # lmfs.v1 event handlers
    # ------------------------------------------------------------------

    async def _answer_turn(self, data):
        self.opponent_active = False
        if "remaining" in data and data["remaining"] is not None:
            self.set_deadline(data["remaining"])
        if data:
            self.state.update(data)

        await self.ensure_fast()

        # Allow any in-flight or remaining bounded Verify inside deadline - submit_margin_ms.
        verify_entry = self._tasks.get("verify")
        if verify_entry is not None and not verify_entry[1].done():
            budget_s = self.safe_remaining_ms() / 1000.0
            if budget_s > 0:
                try:
                    await asyncio.wait_for(asyncio.shield(verify_entry[1]), timeout=budget_s)
                except asyncio.TimeoutError:
                    await self.cancel_all()
                except asyncio.CancelledError:
                    await self.cancel_all()
                    raise
            else:
                await self.cancel_all()
        elif (
            self.solver is not None
            and self.safe_remaining_ms() > 0
            and (not hasattr(self.solver, "can_verify") or self.solver.can_verify(self, self.best_candidate()))
            and not self.verified()
            and not self._purged
        ):
            gen_id = self.generation_id
            try:
                await asyncio.wait_for(
                    self._run_verify(gen_id),
                    timeout=max(0.01, self.safe_remaining_ms() / 1000.0),
                )
            except asyncio.TimeoutError:
                await self.cancel_all()
            except asyncio.CancelledError:
                await self.cancel_all()
                raise

        return await self.submit_best()

    async def start_preview(self, state: dict[str, Any] | None = None) -> None:
        if self._purged:
            return
        if state:
            self.state.update(state)
            if "remaining" in state and state["remaining"] is not None:
                self.set_deadline(state["remaining"])
        self.opponent_active = False
        if self.solver is None:
            return
        gen_id = self.generation_id

        if "fast" in self._tasks or self.safe_remaining_ms() <= 0:
            return
        from harness import v10
        defer = v10.deepen(self.kind)
        if self.best_candidate() is not None:
            if not defer and not self.verified() and "verify" not in self._tasks:
                self.schedule_task("verify", self._run_verify(gen_id))
            return

        async def _preview_pipeline() -> None:
            try:
                limit = self.safe_remaining_ms()/1000
                fast_cand = await asyncio.wait_for(self.solver.fast(self), min(4.3, limit) if defer else limit)
            except Exception:
                return
            if not self.is_current(gen_id):
                return
            self.record_candidate(fast_cand, generation_id=gen_id)
            if defer:
                return
            # Budget-gated Verify path: never start if opponent took turn or margin exhausted.
            if self.opponent_active or not self.is_current(gen_id):
                return
            if self.safe_remaining_ms() <= 0:
                return
            can_verify = getattr(self.solver, "can_verify", None)
            if can_verify is None or can_verify(self, fast_cand):
                self.schedule_task(
                    "verify",
                    self._run_verify(gen_id),
                    priority=Priority.NECESSARY_VERIFY,
                )

        self.schedule_task("fast", _preview_pipeline(), priority=Priority.FAST)

    def verification_key(self):
        return (self._input_key, frozenset(self.excluded_answers),
                tuple((c.answer, c.source, c.valid, c.confidence) for c in self.candidates))

    def verified(self):
        return self._verified == self.verification_key()

    async def _run_verify(self, gen_id: str) -> Candidate | None:
        if not self.is_current(gen_id) or self.solver is None:
            return None
        try:
            if self.verified() or self.safe_remaining_ms() <= 0:
                return None
            self.last_verify_error = None
            before = self.verification_key()
            cand = await asyncio.wait_for(self.solver.verify(self), self.safe_remaining_ms()/1000)
        except asyncio.CancelledError:
            audit.emit("verification",outcome="cancelled")
            raise
        except Exception as exc:
            self.last_verify_error = type(exc).__name__
            audit.emit("verification",outcome="error",exception=self.last_verify_error)
            return None
        if not self.is_current(gen_id) or cand is None or self.verification_key() != before:
            audit.emit("verification",outcome="no_candidate" if cand is None else "stale_input")
            return None
        self.record_candidate(cand, generation_id=gen_id, protect_valid=True)
        audit.emit("verification",outcome="ranked",selected=self.best_candidate() is cand,
                   source=cand.source,valid=cand.valid)
        if cand.valid and not cand.meta.get("retryable") and not self.is_excluded(cand.answer):
            self._verified = self.verification_key()
        return cand

    async def _await_fast_if_needed(self) -> None:
        entry = self._tasks.get("fast")
        if entry is None:
            return
        _, task = entry
        if task.done():
            return
        budget_s = self.safe_remaining_ms() / 1000.0
        if budget_s <= 0:
            await self.cancel_all()
            return
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=budget_s)
        except asyncio.TimeoutError:
            await self.cancel_all()
        except asyncio.CancelledError:
            await self.cancel_all()
            raise

    async def ensure_fast(self, cap_s=None):
        """Do not launch a second producer while a preview/repair is running."""
        self.opponent_active = False
        await self._await_fast_if_needed()
        pending = self._tasks.get("verify")
        if self.best_candidate() is None and pending and not pending[1].done():
            try:
                await asyncio.wait_for(asyncio.shield(pending[1]), max(0, self.safe_remaining_ms()/1000))
            except asyncio.TimeoutError:
                await self.cancel_all()
        if self.best_candidate() is not None or self.solver is None or self._purged:
            return
        seconds = self.safe_remaining_ms()/1000
        from harness import v10
        if v10.deepen(self.kind):
            seconds = min(seconds, 4.3)
        if cap_s is not None:
            seconds = min(seconds, cap_s)
        if seconds <= 0:
            return
        gen_id = self.generation_id
        try:
            candidate = await asyncio.wait_for(self.solver.fast(self), seconds)
            self.record_candidate(candidate, generation_id=gen_id)
        except asyncio.CancelledError:
            await self.cancel_all()
            raise
        except Exception as exc:
            audit.emit("fast_failure", exception=type(exc).__name__)
            await self.cancel_all()

    async def buzz_until_deadline(self):
        while not self.is_purged and self.remaining_ms()>0:
            self.changed.clear()
            if hybrid.buzz(self):return True
            try:await asyncio.wait_for(self.changed.wait(),min(.2,max(.001,self.remaining_ms()/1000-1.49)))
            except asyncio.TimeoutError:pass
        return False

    def should_buzz(self) -> bool:
        best = self.best_candidate()
        if self._on_buzz is not None:
            return bool(self._on_buzz(self, best))
        return bool(best is not None and best.valid and best.confidence >= self.buzz_threshold)

    async def submit_best(self) -> Candidate | None:
        await self.cancel_all()
        best = self.best_candidate()
        if self._on_submit is not None:
            await self._on_submit(best)
        return best

    async def on_event(self, event: str, payload: dict[str, Any] | None = None) -> Any:
        data = payload or {}
        if event == "preview":
            await self.start_preview(data)
            return None

        if event == "buzz_open":
            if "remaining" in data and data["remaining"] is not None:
                self.set_deadline(data["remaining"])
            return self.should_buzz()

        if event == "my_turn":
            self.own_answer_turn = True
            try:
                return await self._answer_turn(data)
            finally:
                self.own_answer_turn = False

        if event == "opponent_turn":
            self.own_answer_turn = False
            self.opponent_active = True
            await self.cancel_all()
            return self.best_candidate()

        if event == "opponent_wrong":
            self.opponent_active = False
            wrong: list[str] = []
            for key in ("answer", "value"):
                if isinstance(data.get(key), str) and data[key].strip():
                    wrong.append(data[key])
            for key in ("wrong_answers", "excluded"):
                vals = data.get(key)
                if isinstance(vals, (list, tuple, set)):
                    wrong.extend(v for v in vals if isinstance(v, str) and v.strip())
            if data.get("events"):
                self.state["events"] = data["events"]
            # One owner for generation: my_turn runs Fast and then Verify.
            # An opponent verdict alone does not grant the right to act.
            self.exclude_answers(wrong)
            return self.best_candidate()

        if event in ("result", "new_question", "disconnect"):
            await self.cancel_all()
            self.purge()
            return None

        raise ValueError(f"Unknown lmfs.v1 event: {event!r}")
