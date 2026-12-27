"""LMFS match handling and model setup for the direct arena client."""

from __future__ import annotations
import asyncio
import hashlib
import json
import math
import time
from copy import deepcopy
from typing import Any
from websockets.exceptions import ConnectionClosed
from harness.object_policy import object_state_version
from harness import trace_log as audit
from harness.session import Candidate, QuestionSession
from contracts import prompt_protocol as pp
from harness.solvers import BaseSolver, CastSolver, build_solver_registry, create_session_for_question
from serving.backend import VLLMBackend, dispatch_allowed
from harness import v10_game_policy as p2


def _visual_signature(state: dict[str, Any]) -> tuple[tuple[Any, ...], str]:
    tiles = tuple(sorted(state.get("tiles") or ()))
    image = state.get("image") or ""
    if not isinstance(image, str):
        image = str(image)
    img_digest = hashlib.sha256(image.encode("utf-8")).hexdigest() if image else ""
    return (tiles, img_digest)


def _extract_opponent_wrong_answers(state: dict[str, Any], seen_count: int) -> tuple[list[str], int]:
    events = state.get("events") or []
    team = state.get("team")
    wrong: list[str] = []
    submitted = {}
    for idx, ev in enumerate(events):
        if not isinstance(ev, dict) or not ev.get("team") or ev.get("team") == team:
            continue
        if state.get("number") is not None and ev.get("number", state["number"]) != state["number"]:
            continue
        key = (ev.get("number", state.get("number")), ev.get("turn"), ev.get("team"))
        if ev.get("action") == "answer":
            val = ev.get("value") or ev.get("answer")
            if isinstance(val, str) and val.strip():
                submitted[key] = val.strip()
        if ev.get("action") in ("correct", "timeout", "ask"):
            submitted.pop(key, None)
        separate = ev.get("action") == "wrong"
        if separate or (
            ev.get("action") == "answer"
            and (ev.get("correct") is False or ev.get("result") in ("wrong", "incorrect", False))
        ):
            val = submitted.pop(key, None)
            if idx >= seen_count and val:
                if state.get("kind") == "math":
                    choice = val.upper() in ("A", "B", "C", "D")
                    if choice != bool(state.get("hint")):
                        continue
                wrong.append(val)
    return (wrong, len(events))


def _cast_names(state):
    try:
        return pp.parse_cast_candidates(state.get("prompt", ""))
    except ValueError:
        return []


def _cast_backup(old, state, key):
    """Carry a post-pick answer only across this team's extra reveal."""
    if not old or old.kind != "cast" or (not old._input_key):
        return None
    previous = old.state
    team = state.get("team")
    tiles = set(previous.get("tiles") or ())
    if (
        team != previous.get("team")
        or team not in previous.get("picked", ())
        or team not in state.get("picked", ())
        or (len(tiles) < 2)
        or (not tiles < set(state.get("tiles") or ()))
        or (old._input_key[:3] != key[:3])
        or (old._input_key[4:-1] != key[4:-1])
    ):
        return None
    names = _cast_names(state)
    best = old.best_candidate()
    if best and best.valid and (best.answer in names):
        return Candidate(
            best.answer,
            best.confidence,
            True,
            "cast_post_pick_backup",
            best.completed_at,
            {"fallback_reason": "refresh_failed"},
        )
    return None


def _normalize_port_from_url(backend_url: str) -> int:
    from urllib.parse import urlparse

    parsed = urlparse(backend_url)
    return parsed.port or (443 if parsed.scheme == "https" else 80)


class MatchSessionHandler:
    """Manages one WebSocket match connection, routing all phases through QuestionSession."""

    def __init__(
        self,
        backend: Any,
        *,
        sandbox: Any = None,
        solvers: dict[str, BaseSolver] | None = None,
        submit_margin_ms: float = 300.0,
    ) -> None:
        self.game = p2.Opponent()
        self._buzz_cache = None
        self.backend = backend
        self.sandbox = sandbox
        self.solvers = solvers if solvers is not None else build_solver_registry(sandbox=sandbox)
        self.submit_margin_ms = float(submit_margin_ms)
        self.latest: dict[str, Any] = {}
        self.current_number: Any = None
        self.session: QuestionSession | None = None
        self._seen_events: int = 0
        self._last_visual_sig: tuple[tuple[Any, ...], str] | None = None
        self._last_object_ver: tuple[Any, ...] | None = None
        self._decision_task: asyncio.Task[Any] | None = None
        self._sent_rev = None

    async def _send(self, ws: Any, rev: int, action: str, value: Any = None) -> None:
        if action != "received":
            if self.session and self.session.state.get("number") != self.latest.get("number"):
                return
            if self.latest.get("paused") or time.monotonic() >= getattr(self, "_until", math.inf):
                return
            if action == "buzz" and self.latest.get("phase") != "buzz":
                return
            if action != "buzz" and (
                self.latest.get("phase") != "answer"
                or self.latest.get("active") != self.latest.get("team")
            ):
                return
        if self.latest.get("rev") == rev and self._sent_rev != rev:
            self._sent_rev = rev
            await ws.send(json.dumps({"action": action, "value": value, "rev": rev}))
            audit.emit("sent", rev=rev, action=action, value=value)
        else:
            audit.emit("suppressed", rev=rev, action=action, latest_rev=self.latest.get("rev"))

    async def _close_current_session(self) -> None:
        if self._decision_task is not None and (not self._decision_task.done()):
            self._decision_task.cancel()
            await asyncio.gather(self._decision_task, return_exceptions=True)
        self._decision_task = None
        if self.session is not None:
            await self.session.on_event("new_question")
            self.session = None
        self.current_number = None
        self._seen_events = 0
        self._last_visual_sig = None
        self._last_object_ver = None

    def _content_key(self, state):
        kind = state["kind"]
        hint = state.get("hint") or ""
        return (
            state.get("number"),
            kind,
            state.get("prompt"),
            _visual_signature(state),
            repr(state.get("candidates")),
            repr(state.get("excluded")),
            repr(state.get("excluded_answers")),
            state.get("model_id"),
            state.get("template_version"),
            state.get("adapter_id"),
            getattr(self.backend, "model", None),
            getattr(self.backend, "adapter", None),
            getattr(self.backend, "template", None),
            state.get("model"),
            state.get("template"),
            state.get("adapter"),
            state.get("object_mode"),
            object_state_version(state) if kind == "object" else None,
            hint,
        )

    def _ensure_session(self, state: dict[str, Any], *, key=None) -> QuestionSession:
        num = state.get("number")
        if self.session is None or self.current_number != num or self.session.is_purged:
            self.current_number = num
            self._seen_events = 0
            self._last_visual_sig = None
            self._last_object_ver = None
            self.session = create_session_for_question(
                state,
                self.backend,
                sandbox=self.sandbox,
                solvers=self.solvers,
                submit_margin_ms=self.submit_margin_ms,
            )
        else:
            self.session.state.update(state)
            if state.get("remaining") is not None:
                self.session.set_deadline(state["remaining"])
        if self.session._input_key is None:
            self.session._input_key = key if key is not None else self._content_key(state)
        return self.session

    def _cache_buzz(self, state, p):
        i = state["number"] - 1
        self._buzz_cache = (
            state["number"],
            state["kind"],
            state["rev"] + 1,
            self.game.buzz(i, p, p2.lead(state)),
        )

    async def _game_snapshot(self, ws, s, previous, arrived):
        phase = s["phase"]
        self._until = arrived + (s.get("remaining") or 0)
        if self._decision_task is not None:
            if not self._decision_task.done():
                self._decision_task.cancel()
                await asyncio.gather(self._decision_task, return_exceptions=True)
            self._decision_task = None
        if self.session is not None and (self.session._tasks or self.session.active_request_ids()):
            await self.session.cancel_all()
        changed = previous.get("number") != s.get("number")
        if changed or phase in ("preview", "result", "finished", "aborted"):
            await self._close_current_session()
            self._buzz_cache = None
        if phase == "preview" and changed and (previous.get("phase") == "result"):
            self.game.resolve(previous)
        self.game.observe(s, arrived)
        if s.get("paused") or len(s.get("online", ())) != 2 or time.monotonic() >= self._until:
            self._buzz_cache = None
            return
        if phase == "buzz":
            if self._buzz_cache == (s["number"], s["kind"], s["rev"], True):
                await self._send(ws, s["rev"], "buzz")
            self._buzz_cache = None
            return
        if phase == "preview":
            self._cache_buzz(s, 0 if s["kind"] == "object" else p2.B[(s["number"] - 1) // 2])
            if s["kind"] == "object":
                return
        elif phase != "answer" or not s.get("team") or s.get("active") != s["team"]:
            return
        self._decision_task = asyncio.create_task(self._game_work(ws, s))

    async def _game_work(self, ws, s):
        cutoff = self._until - (0.15 if s["phase"] == "preview" else 0.05)

        def allowed():
            return (
                self.latest is s
                and time.monotonic() < cutoff
                and (s["phase"] == "preview" or self._sent_rev != s["rev"])
            )

        if not allowed():
            return
        token = dispatch_allowed.set(allowed)
        try:
            async with asyncio.timeout(cutoff - time.monotonic()):
                await self._decide_and_send(ws, s)
        except TimeoutError:
            audit.emit("policy_deadline", rev=s["rev"])
        except Exception as exc:
            audit.emit("policy_failure", rev=s["rev"], exception=type(exc).__name__)
        finally:
            dispatch_allowed.reset(token)
            if self.session is not None:
                await self.session.cancel_all()

    async def _decide_and_send(self, ws: Any, snapshot: dict[str, Any]) -> None:
        phase = snapshot.get("phase")
        own = snapshot.get("team") and snapshot.get("active") == snapshot["team"]
        if self.latest is not snapshot or not (
            phase == "preview" and snapshot["kind"] != "object" or (phase == "answer" and own)
        ):
            return
        rev = snapshot["rev"]
        state = deepcopy(snapshot)
        received = time.monotonic()
        if hasattr(self, "_until") and state.get("remaining") is not None:
            state["remaining"] = min(state["remaining"], max(0, self._until - received))
        kind = state["kind"]
        hint = state.get("hint") or ""
        if kind == "poem" and hint:
            state["prompt"] = hint
        elif kind == "picture" and hint:
            state["prompt"] = state["prompt"] + "\n提示：" + hint
        key = self._content_key(state)
        evidence = []
        old = self.session
        backup = _cast_backup(old, state, key) if kind == "cast" else None
        if old is not None and old._input_key != key:
            if (
                kind == "math"
                and hint
                and old._input_key
                and (not old._input_key[-1])
                and (old._input_key[:-1] == key[:-1])
            ):
                evidence = deepcopy(old.math_numeric_evidence)
                seen = {(e.get("source"), e.get("value")) for e in evidence}
                for c in old.candidates:
                    if not c.valid or c.meta.get("mode") != "numeric":
                        continue
                    src = "FAST" if c is old.numeric_first else c.source
                    if src != "FAST" and (not src.startswith("math_verify_calc")):
                        continue
                    if (src, c.answer) in seen:
                        continue
                    try:
                        value = float(c.answer)
                    except ValueError:
                        continue
                    if math.isfinite(value):
                        evidence.append(
                            dict(
                                source=src,
                                value=c.answer,
                                float_val=value,
                                ast_sig=src.lower(),
                                guard_flag=None,
                            )
                        )
                        seen.add((src, c.answer))
            audit.emit(
                "superseded",
                previous_generation=old.generation_id,
                hint_changed=bool(hint),
                carried_evidence=len(evidence),
            )
            self.session = None
            old._purged = True
            await old.cancel_all()
            old.purge()
        if state.get("remaining") is not None:
            state["remaining"] = max(0, state["remaining"] - (time.monotonic() - received))
        session = self._ensure_session(state, key=key)
        audit.bind(state, session.generation_id)
        audit.emit(
            "context",
            has_hint=bool(hint),
            remaining_ms=round(session.remaining_ms(), 2),
            candidates=len(session.candidates),
            carried_evidence=len(evidence),
        )
        if phase == "preview":
            await session.ensure_fast()
            if self.latest is snapshot and time.monotonic() < self._until:
                self._cache_buzz(state, p2.confidence(session, state["number"] - 1))
            return
        if kind == "object":
            action = await p2.object_action(session, state)
            if action:
                await self._send(ws, rev, *action)
            return
        if evidence:
            session.math_numeric_evidence = evidence
        if backup:
            session.cast_backup = backup
        wrong, self._seen_events = _extract_opponent_wrong_answers(state, 0)
        wrong = [v for v in wrong if not session.is_excluded(v)]
        if wrong:
            audit.emit("excluded", count=len(wrong), answer_hashes=[audit.digest(v) for v in wrong])
            await session.on_event(
                "opponent_wrong", {"wrong_answers": wrong, "events": state.get("events", [])}
            )
        if session.safe_remaining_ms() <= 0:
            if (
                phase == "answer"
                and state.get("team") == state.get("active")
                and (session.remaining_ms() > 0)
            ):
                if kind == "cast" and state.get("team") not in state.get("picked", ()):
                    tile = CastSolver.choose_tile(state)
                    audit.emit("pick_rule", tile=tile, learned=False)
                    await self._send(ws, rev, "pick", tile)
                    return
                best = session.best_candidate()
                await self._submit(ws, state, session, best, "deadline_guard")
            return
        if phase != "answer":
            return
        active = state.get("active")
        team = state.get("team")
        if active != team:
            await session.on_event("opponent_turn", state)
            return
        kind = state.get("kind")
        if kind == "cast" and team not in state.get("picked", ()):
            tile = CastSolver.choose_tile(state)
            audit.emit("pick_rule", tile=tile, learned=False)
            await self._send(ws, rev, "pick", tile)
            return
        if kind == "cast":
            await session.ensure_fast(cap_s=3.0)
            if session.best_candidate() is None:
                session.exclude_answers([])
            best = session.best_candidate()
            print("cast_refresh", state.get("tiles"), best.confidence if best else None, flush=True)
            audit.emit(
                "cast_refresh",
                tiles=state.get("tiles"),
                backup=bool(session.cast_backup),
                best=audit.capsule(best),
            )
        if kind != "cast":
            await session.ensure_fast()
        p = p2.confidence(session, state["number"] - 1)
        if p2.request_help(state, p):
            await self._send(ws, rev, "help")
            return
        state["remaining"] = max(0, session.remaining_ms() / 1000)
        if kind == "cast" and session.best_candidate() is None:
            await session.cancel_all()
            await self._submit(ws, state, session, None, "empty_refresh")
            return
        cand = await session.on_event("my_turn", state)
        if session is not self.session or session.is_purged:
            audit.emit("no_action", reason="superseded")
            return
        await self._submit(ws, state, session, cand, "valid_then_confidence_then_recency")

    async def _submit(self, ws, state, session, cand, reason):
        kind, rev = (state["kind"], state["rev"])
        if not cand or not cand.answer.strip() or session.is_excluded(cand.answer) or (not cand.valid):
            audit.emit("no_action", reason="no_unexcluded_candidate")
            return
        text = cand.answer.strip()[:32000]
        if kind == "math" and state.get("hint"):
            text = text.upper()[:1]
            if text not in ("A", "B", "C", "D") or session.is_excluded(text):
                return
        if not text or session.is_excluded(text) or session.remaining_ms() <= 0:
            audit.emit("no_action", reason="invalid_or_expired")
            return
        if kind == "object":
            action = (
                "ask"
                if cand.meta.get("mode") == "ask" or state.get("object_mode") == "ask"
                else "answer"
            )
        else:
            action = "answer"
        audit.emit(
            "decision",
            reason=cand.meta.get("fallback_reason", reason),
            choice=audit.capsule(cand),
            candidates=len(session.candidates),
            excluded=len(session.excluded_answers),
            remaining_ms=round(session.remaining_ms(), 2),
        )
        await self._send(ws, rev, action, text[:32000])

    @audit.record_play
    async def play(self, ws: Any) -> None:
        self.latest = {}
        self.game = p2.Opponent()
        self._buzz_cache = None
        self._sent_rev = None
        try:
            async for raw_msg in ws:
                arrived = time.monotonic()
                s = json.loads(raw_msg)
                if "error" in s:
                    audit.emit("protocol_notice", stale=s["error"] == "stale")
                    print("protocol_error", s["error"], flush=True)
                    continue
                if self.latest and s["rev"] <= self.latest["rev"]:
                    continue
                if s.get("phase") == "buzz" and self.latest.get("number") == s.get("number"):
                    s["image"] = self.latest.get("image", "")
                self.latest.get("number")
                previous = self.latest
                self.latest = s
                audit.bind(s)
                if s["phase"] == "preview":
                    await self._send(ws, s["rev"], "received")
                await self._game_snapshot(ws, s, previous, arrived)
                audit.snapshot(s)
                if s["phase"] in ("finished", "aborted"):
                    break
                continue
        except ConnectionClosed:
            pass
        finally:
            if self._decision_task is not None and (not self._decision_task.done()):
                self._decision_task.cancel()
                await asyncio.gather(self._decision_task, return_exceptions=True)
            self._decision_task = None
            if self.session is not None:
                await self.session.on_event("disconnect")
                self.session = None
            self.current_number = None
            self._seen_events = 0
            self._last_visual_sig = None
            self._last_object_ver = None


def create_backend(model, port):
    if not model:
        raise ValueError("model path required")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    return VLLMBackend(model, port=port, tokenizer=tokenizer)
