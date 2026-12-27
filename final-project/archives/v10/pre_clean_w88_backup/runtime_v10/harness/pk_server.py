"""Native lmfs.v1 WebSocket server preserving 100% ABI parity with pk_agent.py."""
from __future__ import annotations

import argparse
from harness import hybrid_decision as hybrid
from harness.v8 import on
import signal
import asyncio
import hashlib
import ipaddress
import json
import math
import time
import os
from copy import deepcopy
from http import HTTPStatus
from typing import Any

import httpx
from websockets.exceptions import ConnectionClosed

from harness.object_policy import object_state_version
from harness import trace_log as audit
from harness.sandbox import SandboxPool
from harness.session import Candidate, QuestionSession
from contracts import prompt_protocol as pp
from harness.solvers import BaseSolver, CastSolver, build_solver_registry, create_session_for_question
from serving.backend import VLLMBackend, dispatch_allowed
from harness import v10, v10_game_policy as p2


def may_help(state: dict[str, Any]) -> bool:
    team = state.get("team")
    if int((state.get("used") or {}).get(team, 0)) >= 2:
        return False
    if state.get("inherited") == team and state.get("kind") != "cast":
        return False
    return not any(e.get("action") == "help" and e.get("team") == team for e in state.get("events", ()))


def should_request_free_help(
    state: dict[str, Any],
    session: QuestionSession | None,
    *,
    smart_help: bool = True,
) -> bool:
    """Gate free help requests intelligently to avoid burning quota on no-info tasks."""
    if not may_help(state):
        return False
    if not smart_help:
        return True
    kind = state.get("kind")
    if kind in ("arc", "code", "riddle", "object"):
        return False
    if session is None:
        return False
    best = session.best_candidate()
    if kind == "math":
        if any(c.meta.get("conflict") for c in session.candidates):
            return True
        if best is None or not best.valid or best.confidence < 0.65:
            return True
        numeric_cands = [c for c in session.candidates if c.meta.get("mode") != "choice" and c.valid]
        if len({c.answer.strip() for c in numeric_cands if c.answer.strip()}) >= 2:
            return True
        return False
    if kind == "cast":
        if best is None or not best.valid:
            return True
        if best.meta.get("disagreement",
                         best.meta.get("agreement_3way", 3) < best.meta.get("valid_orders", 3)):
            return True
        if best.confidence < 0.60:
            return True
        if best.meta.get("margin", 1.0) < 0.15:
            return True
        return False
    if kind == "poem":
        has_valid = bool(best and best.valid)
        failed_count = sum(1 for c in session.ranked_candidates() if not c.valid)
        return (not has_valid) and failed_count >= 2
    if kind == "picture":
        return best is None or not best.valid or best.confidence < 0.50
    return False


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
            ev.get("action") == "answer" and
            (ev.get("correct") is False or ev.get("result") in ("wrong", "incorrect", False))
        ):
            val = submitted.pop(key, None)
            if idx >= seen_count and val:
                if state.get("kind") == "math":
                    # A wrong numeric submission is not a wrong A-D label.
                    choice = val.upper() in ("A", "B", "C", "D")
                    if choice != bool(state.get("hint")):
                        continue
                wrong.append(val)
    return wrong, len(events)


def _cast_names(state):
    try:
        return pp.parse_cast_candidates(state.get("prompt", ""))
    except ValueError:
        return []


def _cast_backup(old, state, key):
    """Carry a post-pick answer only across this team's extra reveal."""
    if not old or old.kind != "cast" or not old._input_key:
        return None
    previous = old.state
    team = state.get("team")
    tiles = set(previous.get("tiles") or ())
    if (team != previous.get("team") or team not in previous.get("picked", ())
            or team not in state.get("picked", ()) or len(tiles) < 2
            or not tiles < set(state.get("tiles") or ())
            or old._input_key[:3] != key[:3] or old._input_key[4:-1] != key[4:-1]):
        return None
    names = _cast_names(state)
    best = old.best_candidate()
    if best and best.valid and best.answer in names:
        return Candidate(best.answer, best.confidence, True, "cast_post_pick_backup",
                         best.completed_at, {"fallback_reason": "refresh_failed"})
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
        wait: bool = False,
        help_if_free: bool = False,
        smart_help: bool = True,
        submit_margin_ms: float = 300.0,
        enable_arc_search: bool = True,
        arc_search_budget_s: float = 4.0,
        cast_temperature: float = 1.0,
        object_policy: str = "neural",
        cast_ensemble: bool = False,
        cast_use_pick: bool = False,
        code_codet: bool = False,
        math_multi_calc: bool = False,
        arc_cpu_solver: bool = False,
        arc_feedback_repair: bool = False,
    ) -> None:
        self.game = p2.Opponent() if v10.enabled("GAME_POLICY") else None
        self._buzz_cache = None
        self.backend = backend
        self.sandbox = sandbox
        self.solvers = solvers if solvers is not None else build_solver_registry(
            sandbox=sandbox,
            enable_arc_search=enable_arc_search,
            arc_search_budget_s=arc_search_budget_s,
            cast_temperature=cast_temperature,
            cast_ensemble=cast_ensemble,
            cast_use_pick=cast_use_pick,
            code_codet=code_codet,
            math_multi_calc=math_multi_calc,
            arc_cpu_solver=False,
            arc_feedback_repair=arc_feedback_repair,
            object_policy=object_policy,
        )
        self.wait = bool(wait)
        self.help_if_free = bool(help_if_free)
        self.smart_help = bool(smart_help)
        self.submit_margin_ms = float(submit_margin_ms)

        self.latest: dict[str, Any] = {}
        self.current_number: Any = None
        self.session: QuestionSession | None = None
        self._seen_events: int = 0
        self._last_visual_sig: tuple[tuple[Any, ...], str] | None = None
        self._last_object_ver: tuple[Any, ...] | None = None
        self._decision_task: asyncio.Task[Any] | None = None
        self._sent_rev = None
        self.opponent=hybrid.Opponent()

    async def _send(self, ws: Any, rev: int, action: str, value: Any = None) -> None:
        if (self.game or on("ARENA_P0")) and action!="received":
            if self.session and self.session.state.get("number")!=self.latest.get("number"):return
            if self.latest.get("paused") or time.monotonic()>=getattr(self,"_until",math.inf):return
            if action=="buzz" and self.latest.get("phase")!="buzz":return
            if action!="buzz" and (self.latest.get("phase")!="answer" or self.latest.get("active")!=self.latest.get("team")):return
        if self.latest.get("rev") == rev and self._sent_rev != rev:
            self._sent_rev = rev
            await ws.send(json.dumps({"action": action, "value": value, "rev": rev}))
            audit.emit("sent", rev=rev, action=action, value=value)
        else:
            audit.emit("suppressed", rev=rev, action=action, latest_rev=self.latest.get("rev"))

    async def _close_current_session(self) -> None:
        if self._decision_task is not None and not self._decision_task.done():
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
            state.get("number"), kind, state.get("prompt"), _visual_signature(state),
            repr(state.get("candidates")), repr(state.get("excluded")),
            repr(state.get("excluded_answers")), state.get("model_id"),
            state.get("template_version"), state.get("adapter_id"),
            getattr(self.backend, "model", None), getattr(self.backend, "adapter", None),
            getattr(self.backend, "template", None), state.get("model"), state.get("template"),
            state.get("adapter"), state.get("object_mode"),
            object_state_version(state) if kind == "object" else None, hint,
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
        self._buzz_cache = (state["number"], state["kind"], state["rev"] + 1,
                            self.game.buzz(i, p, p2.lead(state)))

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
        if phase == "preview" and changed and previous.get("phase") == "result":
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
            # W75 uses the subject prior when no fast estimate is ready.
            self._cache_buzz(s, 0 if s["kind"] == "object" else p2.B[(s["number"]-1)//2])
            if s["kind"] == "object":
                return
        elif phase != "answer" or not s.get("team") or s.get("active") != s["team"]:
            return
        self._decision_task = asyncio.create_task(self._game_work(ws, s))

    async def _game_work(self, ws, s):
        cutoff = self._until - (.15 if s["phase"] == "preview" else .05)
        def allowed():
            return (self.latest is s and time.monotonic() < cutoff
                    and (s["phase"] == "preview" or self._sent_rev != s["rev"]))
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
        if self.game:
            own = snapshot.get("team") and snapshot.get("active") == snapshot["team"]
            if self.latest is not snapshot or not (
                (phase == "preview" and snapshot["kind"] != "object")
                or (phase == "answer" and own)
            ):
                return
        rev = snapshot["rev"]
        state = deepcopy(snapshot)
        received = time.monotonic()
        if (self.game or on("ARENA_P0")) and hasattr(self,"_until") and state.get("remaining") is not None:
            state["remaining"]=min(state["remaining"],max(0,self._until-received))
        kind = state["kind"]
        hint = state.get("hint") or ""
        if kind == "poem" and hint:
            state["prompt"] = hint
        elif kind == "picture" and hint:
            state["prompt"] = state["prompt"] + "\n提示：" + hint
        # Transport revisions do not change content. Replacing the session,
        # instead of clearing its list in place, also isolates late callbacks.
        key = self._content_key(state)
        evidence = []
        old = self.session
        backup = _cast_backup(old, state, key) if kind == "cast" else None
        if old is not None and old._input_key != key:
            if (kind == "math" and hint and old._input_key and not old._input_key[-1]
                    and old._input_key[:-1] == key[:-1]):
                evidence = deepcopy(old.math_numeric_evidence)
                # Preserve legacy single-CALC records for provenance, without
                # counting a fused winner as a new independent CALC script.
                seen = {(e.get("source"), e.get("value")) for e in evidence}
                for c in old.candidates:
                    if not c.valid or c.meta.get("mode") != "numeric":
                        continue
                    src = "FAST" if c is old.numeric_first else c.source
                    if src != "FAST" and not src.startswith("math_verify_calc"):
                        continue
                    if (src, c.answer) in seen:
                        continue
                    try:
                        value = float(c.answer)
                    except ValueError:
                        continue
                    if math.isfinite(value):
                        evidence.append(dict(source=src, value=c.answer, float_val=value,
                                             ast_sig=src.lower(), guard_flag=None))
                        seen.add((src, c.answer))
            audit.emit("superseded",previous_generation=old.generation_id,hint_changed=bool(hint),
                       carried_evidence=len(evidence))
            self.session = None
            old._purged = True
            await old.cancel_all()
            old.purge()
        if state.get("remaining") is not None:
            state["remaining"] = max(0, state["remaining"] - (time.monotonic() - received))
        session = self._ensure_session(state, key=key)
        session.opponent=self.opponent
        audit.bind(state,session.generation_id)
        audit.emit("context",has_hint=bool(hint),remaining_ms=round(session.remaining_ms(),2),
                   candidates=len(session.candidates),carried_evidence=len(evidence))
        if self.game and phase == "preview":
            await session.ensure_fast()
            if self.latest is snapshot and time.monotonic() < self._until:
                self._cache_buzz(state, p2.confidence(session, state["number"] - 1))
            return
        if self.game and kind == "object":
            action = await p2.object_action(session, state)
            if action:
                await self._send(ws, rev, *action)
            return
        if evidence:
            session.math_numeric_evidence = evidence
        if backup:
            session.cast_backup = backup
        # Events are a complete, short, per-card history. Recompute the pairs
        # even on reconnect and before any deadline fallback can submit.
        wrong, self._seen_events = _extract_opponent_wrong_answers(state, 0)
        wrong = [v for v in wrong if not session.is_excluded(v)]
        if wrong:
            audit.emit("excluded",count=len(wrong),answer_hashes=[audit.digest(v) for v in wrong])
            await session.on_event("opponent_wrong", {"wrong_answers": wrong, "events": state.get("events", [])})

        if on("ARENA_P0") and phase=="buzz" and not self.wait and 0<session.remaining_ms()<1500:
            await self._send(ws,rev,"buzz",None)
            return
        if session.safe_remaining_ms() <= 0:
            if phase == "answer" and state.get("team") == state.get("active") and session.remaining_ms() > 0:
                if kind == "cast" and state.get("team") not in state.get("picked", ()):
                    tile = CastSolver.choose_tile(state)
                    audit.emit("pick_rule",tile=tile,learned=False)
                    await self._send(ws, rev, "pick", tile)
                    return
                best = session.best_candidate()
                await self._submit(ws, state, session, best, "deadline_guard")
            return

        if phase == "preview":
            await session.on_event("preview", state)
            return

        if phase == "buzz":
            if self.wait:
                return
            if on("ARENA_P0"):
                if not session.best_candidate() and not session._tasks:
                    await session.start_preview(state)
                if await session.buzz_until_deadline() and self.session is session:
                    await self._send(ws,rev,"buzz",None)
                return
            buzz = await session.on_event("buzz_open", state)
            audit.emit("buzz_rule",initial=buzz,threshold=session.buzz_threshold,
                       delay_cast=not buzz and kind=="cast",best=audit.capsule(session.best_candidate()))
            if not buzz and state.get("kind") == "cast":
                # There is just one buzz snapshot. Yield briefly, then commit.
                await asyncio.sleep(min(0.8, session.safe_remaining_ms() / 2000))
                buzz = session.safe_remaining_ms() > 0
            if buzz:
                await self._send(ws, rev, "buzz", None)
            return

        if phase != "answer":
            return

        active = state.get("active")
        team = state.get("team")
        if active != team:
            # Opponent's turn: keep best candidate, IMMEDIATELY cancel in-flight speculative generation.
            await session.on_event("opponent_turn", state)
            if on("ARENA_P0"):await hybrid.shadow(session)
            return

        kind = state.get("kind")
        if kind == "cast" and team not in state.get("picked", ()):
            cast_solver = self.solvers.get("cast")
            if cast_solver is not None and hasattr(cast_solver, "choose_tile_async") and getattr(cast_solver, "cast_use_pick", False):
                tile = await cast_solver.choose_tile_async(session, state)
            else:
                tile = CastSolver.choose_tile(state)
            audit.emit("pick_rule",tile=tile,learned=bool(getattr(cast_solver,"cast_use_pick",False)))
            await self._send(ws, rev, "pick", tile)
            return

        if kind == "cast":
            await session.ensure_fast(cap_s=3.0)
            if session.best_candidate() is None:
                session.exclude_answers([])
            best = session.best_candidate()
            print("cast_refresh", state.get("tiles"), best.confidence if best else None, flush=True)
            audit.emit("cast_refresh", tiles=state.get("tiles"), backup=bool(session.cast_backup),
                       best=audit.capsule(best))

        if self.game:
            if kind != "cast":
                await session.ensure_fast()
            p = p2.confidence(session, state["number"] - 1)
            if p2.request_help(state, p):
                await self._send(ws, rev, "help")
                return
        elif on("ARENA_P0") or (self.help_if_free and may_help(state)):
            if self.smart_help and kind in ("math", "poem", "picture") and session.best_candidate() is None:
                await session.ensure_fast()
            ask_help = should_request_free_help(state, session, smart_help=self.smart_help)
            if on("ARENA_P0"):ask_help=hybrid.help_worth(session,ask_help)
            audit.emit("help_rule",ask=ask_help,best=audit.capsule(session.best_candidate()),
                       any_conflict=any(c.meta.get("conflict") for c in session.candidates))
            if ask_help and session.remaining_ms() > 0:
                await self._send(ws, rev, "help", None)
                return

        state["remaining"] = max(0, session.remaining_ms() / 1000)
        if kind == "cast" and session.best_candidate() is None:
            # The refreshed image already got its bounded score attempt.
            await session.cancel_all()
            await self._submit(ws, state, session, None, "empty_refresh")
            return
        cand = await session.on_event("my_turn", state)
        if session is not self.session or session.is_purged:
            audit.emit("no_action",reason="superseded")
            return
        if not self.game and not cand and kind == "poem" and self.help_if_free and may_help(state) and session.remaining_ms() > 0:
            audit.emit("help_rule",ask=True,reason="empty_after_repair")
            await self._send(ws,rev,"help",None)
            return
        await self._submit(ws, state, session, cand, "valid_then_confidence_then_recency")

    async def _submit(self, ws, state, session, cand, reason):
        kind, rev = state["kind"], state["rev"]
        if (not cand or not cand.answer.strip() or session.is_excluded(cand.answer)
                or not cand.valid):
            audit.emit("no_action",reason="no_unexcluded_candidate")
            return
        text = cand.answer.strip()[:32000]
        if kind == "math" and state.get("hint"):
            text = text.upper()[:1]
            if text not in ("A","B","C","D") or session.is_excluded(text):
                return
        if not text or session.is_excluded(text) or session.remaining_ms() <= 0:
            audit.emit("no_action",reason="invalid_or_expired")
            return
        if kind == "object":
            action = "ask" if cand.meta.get("mode") == "ask" or state.get("object_mode") == "ask" else "answer"
        else:
            action = "answer"
        audit.emit("decision",reason=cand.meta.get("fallback_reason", reason),choice=audit.capsule(cand),
                   candidates=len(session.candidates),excluded=len(session.excluded_answers),
                   remaining_ms=round(session.remaining_ms(),2))
        await self._send(ws, rev, action, text[:32000])

    @audit.record_play
    async def play(self, ws: Any) -> None:
        self.latest = {}
        if self.game:
            self.game = p2.Opponent()
            self._buzz_cache = None
        self.opponent=hybrid.Opponent()
        self._sent_rev = None
        try:
            async for raw_msg in ws:
                arrived = time.monotonic()
                s = json.loads(raw_msg)
                if "error" in s:
                    audit.emit("protocol_notice",stale=s["error"]=="stale")
                    print("protocol_error", s["error"], flush=True)
                    continue
                if self.latest and s["rev"] <= self.latest["rev"]:
                    continue
                if s.get("phase") == "buzz" and self.latest.get("number") == s.get("number"):
                    s["image"] = self.latest.get("image", "")
                prev_number = self.latest.get("number")
                previous = self.latest
                self.latest = s
                if self.game:
                    audit.bind(s)
                    if s["phase"] == "preview":
                        await self._send(ws, s["rev"], "received")
                    await self._game_snapshot(ws, s, previous, arrived)
                    audit.snapshot(s)
                    if s["phase"] in ("finished", "aborted"):
                        break
                    continue
                if on("ARENA_P0"):
                    self.opponent.update(s)
                    self._until=time.monotonic()+(s["remaining"] if s.get("remaining") is not None else math.inf)
                    if s.get("phase")!="answer" or s.get("team")==s.get("active"):hybrid.preempt()

                phase = s.get("phase")
                rev = s["rev"]

                audit.bind(s)
                if phase == "preview":
                    await self._send(ws, rev, "received", None)
                audit.snapshot(s)

                if prev_number is not None and s.get("number") != prev_number:
                    await self._close_current_session()

                if phase in ("finished", "aborted"):
                    await self._close_current_session()
                    break

                if phase == "result":
                    await self._close_current_session()
                    continue

                if self._decision_task is not None and not self._decision_task.done():
                    self._decision_task.cancel()
                    await asyncio.gather(self._decision_task, return_exceptions=True)
                    self._decision_task = None

                if s.get("paused") or len(s.get("online", ())) != 2:
                    if self.session is not None:
                        await self.session.cancel_all()
                    continue

                # Immediately abort in-flight speculative generation on opponent turn.
                if not on("ARENA_P0") and phase == "answer" and s.get("active") is not None and s.get("active") != s.get("team"):
                    if self.session is not None:
                        await self.session.on_event("opponent_turn", s)
                    continue

                if phase in ("preview", "buzz", "answer") and s.get("remaining") is not None:
                    self._decision_task = asyncio.create_task(self._decide_and_send(ws, s))
        except ConnectionClosed:
            pass
        finally:
            if self._decision_task is not None and not self._decision_task.done():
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


async def announce(judge_ip: str, web_port: int, port: int) -> None:
    url = f"http://{judge_ip}:{web_port}/api/agent-presence"
    async with httpx.AsyncClient(trust_env=False, timeout=3, follow_redirects=False) as client:
        while True:
            try:
                reply = await client.post(url, params={"port": port}, headers={"X-LMFS-Agent": "1"})
                reply.raise_for_status()
                delay = 15
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                delay = 5
            await asyncio.sleep(delay)


def create_backend(model, port):
    tokenizer = None
    if os.getenv("V6_POEM_TOKENIZER"):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            os.environ["V6_POEM_TOKENIZER"], local_files_only=True, trust_remote_code=False)
    return VLLMBackend(model, port=port, tokenizer=tokenizer)


async def service(
    args: argparse.Namespace,
    ready: asyncio.Future[int] | None = None,
    *,
    backend: Any = None,
    sandbox: Any = None,
    solvers: dict[str, BaseSolver] | None = None,
) -> None:
    from websockets.asyncio.server import serve

    occupied = False
    owns_backend = backend is None
    owns_sandbox = sandbox is None

    if owns_sandbox:
        sandbox = SandboxPool(max_workers=2)
    if owns_backend:
        backend_url = getattr(args, "backend_url", None) or getattr(args, "model_url", "http://127.0.0.1:8001/v1/")
        port = _normalize_port_from_url(backend_url)
        backend = create_backend(args.model, port)

    def check(conn: Any, request: Any) -> Any:
        local_probe = request.path == "/health" and conn.remote_address[0] == "127.0.0.1"
        if not local_probe and getattr(args, "judge_ip", None) and conn.remote_address[0] != args.judge_ip:
            return conn.respond(HTTPStatus.FORBIDDEN, "judge IP only")
        if request.path == "/health":
            reply = conn.respond(
                HTTPStatus.CONFLICT if occupied else HTTPStatus.OK,
                "busy" if occupied else "ready",
            )
            reply.headers["X-LMFS-Agent"] = "1"
            return reply
        if request.path != "/play":
            return conn.respond(HTTPStatus.NOT_FOUND, "unknown path")
        if occupied:
            return conn.respond(HTTPStatus.CONFLICT, "busy")
        return None

    async def handler(ws: Any) -> None:
        nonlocal occupied
        if occupied or ws.subprotocol != "lmfs.v1":
            await ws.close(1008)
            return
        occupied = True
        match_handler = MatchSessionHandler(
            backend,
            sandbox=audit.Checks(sandbox) if os.getenv("LMFS_TRACE_DIR") else sandbox,
            solvers=solvers,
            wait=getattr(args, "wait", False),
            help_if_free=getattr(args, "help_if_free", False),
            smart_help=getattr(args, "smart_help", True),
            submit_margin_ms=getattr(args, "submit_margin_ms", 300.0),
            enable_arc_search=getattr(args, "enable_arc_search", True),
            arc_search_budget_s=getattr(args, "arc_search_budget_s", 4.0),
            cast_temperature=getattr(args, "cast_temperature", 1.0),
            object_policy=getattr(args, "object_policy", "neural"),
            cast_ensemble=getattr(args, "cast_ensemble", False),
            cast_use_pick=getattr(args, "cast_use_pick", False),
            code_codet=getattr(args, "code_codet", False),
            math_multi_calc=getattr(args, "math_multi_calc", False),
            arc_cpu_solver=False,
            arc_feedback_repair=getattr(args, "arc_feedback_repair", False),
        )
        try:
            await match_handler.play(ws)
        finally:
            occupied = False

    host = getattr(args, "host", "127.0.0.1")
    print(
        f"[pk_server] starting host={host} port={args.port} "
        f"cast_temperature={getattr(args, 'cast_temperature', 1.0)} "
        f"arc_search_budget_s={getattr(args, 'arc_search_budget_s', 4.0)} "
        f"enable_arc_search={getattr(args, 'enable_arc_search', True)} "
        f"help_if_free={getattr(args, 'help_if_free', False)} "
        f"smart_help={getattr(args, 'smart_help', True)} "
        f"object_policy={getattr(args, 'object_policy', 'neural')} "
        f"cast_ensemble={getattr(args, 'cast_ensemble', False)} "
        f"cast_use_pick={getattr(args, 'cast_use_pick', False)} "
        f"code_codet={getattr(args, 'code_codet', False)} "
        f"math_multi_calc={getattr(args, 'math_multi_calc', False)} "
        f"arc_cpu_solver={False} "
        f"arc_feedback_repair={getattr(args, 'arc_feedback_repair', False)}",
        flush=True,
    )
    try:
        async with serve(
            handler,
            host,
            args.port,
            process_request=check,
            origins=[None],
            subprotocols=["lmfs.v1"],
            max_size=16_000_000,
            compression=None,
        ) as server:
            bound_port = server.sockets[0].getsockname()[1]
            if ready is not None and not ready.done():
                ready.set_result(bound_port)
            job = None
            if getattr(args, "judge_ip", None) and host != "127.0.0.1":
                job = asyncio.create_task(announce(args.judge_ip, getattr(args, "judge_port", 8080), bound_port))
            try:
                await server.serve_forever()
            finally:
                if job is not None:
                    job.cancel()
                    await asyncio.gather(job, return_exceptions=True)
    finally:
        if owns_backend and hasattr(backend, "client"):
            await backend.client.aclose()
        if owns_sandbox and hasattr(sandbox, "close"):
            sandbox.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--judge-ip", type=lambda value: str(ipaddress.IPv4Address(value)))
    parser.add_argument("--judge-port", type=int, default=8080)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--backend-url", "--model-url", dest="backend_url", default=os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8001/v1/"))
    parser.add_argument("--model", default=os.getenv("VLLM_MODEL", "team-model"))
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--help-if-free", action="store_true")
    parser.add_argument("--smart-help", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--submit-margin-ms", type=float, default=300.0)
    parser.add_argument("--disable-arc-search", action="store_false", dest="enable_arc_search", default=True)
    parser.add_argument("--arc-search-budget-s", type=float, default=4.0)
    parser.add_argument("--cast-temperature", type=float, default=1.0)
    parser.add_argument("--object-policy", default="neural")
    parser.add_argument("--cast-ensemble", action="store_true", default=False)
    parser.add_argument("--cast-use-pick", action="store_true", default=False)
    parser.add_argument("--code-codet", action="store_true", default=False)
    parser.add_argument("--math-multi-calc", action="store_true", default=False)
    parser.add_argument("--arc-feedback-repair", action="store_true", default=False)
    args = parser.parse_args()
    if args.host != "127.0.0.1" and not args.judge_ip:
        parser.error("远程监听需指定 --judge-ip")
    async def serve_until_stop():
        if os.name=="posix":
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM,asyncio.current_task().cancel)
        await service(args)
    try:
        asyncio.run(serve_until_stop())
    except (KeyboardInterrupt,asyncio.CancelledError):
        pass


if __name__ == "__main__":
    main()
