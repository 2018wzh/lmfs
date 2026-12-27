"""Public-only arena decisions. Priors below are heuristics, not fitted scores."""

import asyncio
import math
import time
from dataclasses import replace
from weakref import WeakKeyDictionary
from harness.v8 import on

TIERS = {
    "Direct": (8, 64),
    "Fast": (64, 192),
    "Standard": (192, 512),
    "Deep": (512, 1024),
    "Reflect": (1024, 2048),
}
PRIORS = {
    "math": 0.54,
    "code": 0.58,
    "arc": 0.32,
    "picture": 0.43,
    "cast": 0.38,
    "riddle": 0.42,
    "poem": 0.48,
}


def budget(
    tier, remaining, tps, context, queue=0, prefill=0.15, verify=0.1, margin=0.3
):
    cap = TIERS[tier][1]
    available = max(0, remaining - queue - prefill - verify - margin)
    return max(
        0,
        min(
            cap,
            context,
            math.floor(available * tps) if math.isfinite(available) else cap,
        ),
    )


def pressured(session):
    gate = getattr(getattr(session, "backend", None), "_gate", None)
    return on("FLEX_BUDGET") and (
        bool(getattr(gate, "waiting", ())) or getattr(session, "slow_generation", False)
    )


def verification_budget(session, normal, extended):
    # Leave room for ranking and cancellation before the outer watchdog.
    available = max(0., session.safe_remaining_ms() / 1000 - .15)
    return min(extended if pressured(session) else normal, available)


def limit(session, req, timeout=None):
    if (
        not on("FLEX_BUDGET")
        or not hasattr(req, "max_tokens")
        or not hasattr(req, "__dataclass_fields__")
    ):
        return req
    kind = session.kind
    n = req.max_tokens
    if not isinstance(n, int):
        return req
    gate = getattr(session.backend, "_gate", None)
    waiting = len(getattr(gate, "waiting", ()))
    difficult = kind in ("arc", "math", "code") and any(
        c.meta.get("conflict") or not c.valid for c in session.candidates
    )
    tier = next((k for k, (_, cap) in TIERS.items() if n <= cap), "Reflect")
    if difficult and not pressured(session) and n >= 192 and not req.regex and not req.native:
        tier = "Reflect" if session.remaining_ms() > 18000 and n >= 512 else "Deep"
        n = TIERS[tier][1]
    if waiting and on("ARENA_P0") and session.candidates:
        n = min(n, 192)
    visual = 2048 * (
        len(req.image) if isinstance(req.image, tuple) else int(bool(req.image))
    )
    context = 8192 - len(req.prompt.encode()) - visual
    tok = getattr(session.backend, "tokenizer", None)
    if tok and hasattr(tok, "encode"):
        try:
            context = (
                8192 - len(tok.encode(req.prompt, add_special_tokens=False)) - visual
            )
        except (ValueError, TypeError):
            pass
    remaining = session.remaining_ms() / 1000
    if timeout is not None:
        remaining = min(remaining, timeout + max(0.3, session.submit_margin_ms / 1000))
    cap = budget(
        tier,
        remaining,
        session.v8_speed,
        context,
        0.15 * waiting,
        session.v8_prefill,
        0.15 if kind in ("code", "arc") else 0.05,
        max(0.3, session.submit_margin_ms / 1000),
    )
    # A tiny program fragment cannot verify an incumbent.
    if (kind == "math" and session.candidates and timeout is not None
            and n >= 64 and cap < 24 and not req.native):
        return None
    if cap < 1:
        return None
    if kind == "math" and req.max_tokens in (448, 576) and req.prompt.startswith("[CALC]"):
        from harness import v10
        if v10.enabled("MATH_CLEAN") and (req.max_tokens == 448 or
                                          (v10.deepen("math") and v10.active(session))):
            # Generation deadlines remain in force. Preserve the requested ceiling
            # even when the running throughput estimate is pessimistic.
            return replace(req, max_tokens=min(req.max_tokens, context))
    return replace(req, max_tokens=min(n, cap))


def observe(session, result):
    first = getattr(result, "ttft_ms", None)
    elapsed = getattr(result, "elapsed_ms", 0)
    if (elapsed or 0) >= 2000 or (first or 0) >= 500:
        session.slow_generation = True
    size = len(getattr(result, "token_ids", ()) or ())
    if first is not None and elapsed > first and size > 4:
        session.v8_speed = max(
            5,
            min(
                200,
                0.65 * session.v8_speed + 0.35 * (size - 1) * 850 / (elapsed - first),
            ),
        )
        session.v8_prefill = 0.65 * session.v8_prefill + 0.35 * first / 1000


def difficulty(state):
    kind = state["kind"]
    return (
        PRIORS.get(kind, 0.4)
        - min(0.12, len(state.get("prompt") or "") / 15000)
        + (0.05 if state.get("hint") else 0)
    )


def accuracy(session):
    p = difficulty(session.state)
    best = session.best_candidate()
    if best and best.valid:
        p = 0.32 * p + 0.68 * best.confidence
        p += 0.12 * bool(
            best.meta.get("facts_verified") or best.meta.get("tests_passed")
        )
        p -= 0.13 * bool(best.meta.get("conflict"))
        p += 0.04 * (
            len(
                {
                    c.source
                    for c in session.candidates
                    if c.valid and c.answer == best.answer
                }
            )
            > 1
        )
    return min(0.99, max(0.02, p))


def joint(p, q, points):
    # A miss costs five, then the opponent can answer. Mirror for yielding.
    return p * points + (1 - p) * (-5 - q * points + (1 - q) * 5)


class Opponent:
    """Match-local smoothed rates. Observe a single verdict and buzz per card."""

    def __init__(self):
        self.results = {}
        self.delays = []
        self.opened = {}
        self.seen = set()

    def update(self, state):
        number = state.get("number")
        if state.get("phase") == "buzz":
            self.opened.setdefault(number, time.monotonic())
        team = state.get("team")
        if (
            state.get("phase") == "answer"
            and state.get("active") != team
            and number in self.opened
        ):
            self.delays.append(time.monotonic() - self.opened.pop(number))
        elif state.get("phase") == "answer":
            self.opened.pop(number, None)
        for event in state.get("events", ()):
            verdict = event.get("action")
            if verdict not in ("wrong", "correct") or event.get("team") in (None, team):
                continue
            key = (number, event.get("turn"))
            if key in self.seen:
                continue
            self.seen.add(key)
            self.results.setdefault(state.get("kind"), []).append(verdict == "correct")

    def estimate(self, kind, prior):
        outcomes = self.results.get(kind, [])
        return (4 * prior + sum(outcomes)) / (4 + len(outcomes))


def buzz(session):
    s = session.state
    if session.remaining_ms() <= 0:
        return False
    if session.remaining_ms() < 1500:
        return True
    if degraded(session.backend):
        return session.should_buzz()
    p = accuracy(session)
    q = PRIORS.get(s["kind"], 0.45)
    opponent = getattr(session, "opponent", None)
    if opponent:
        q = opponent.estimate(s["kind"], q)
    points = 15 if s["kind"] in ("cast", "code") else 10
    scores = s.get("score") or {}
    lead = scores.get(s.get("team"), 0) - max(
        (v for k, v in scores.items() if k != s.get("team")), default=0
    )
    elapsed = 20 - session.remaining_ms() / 1000
    risk = min(0.95, 0.35 + max(0, elapsed) * 0.05)
    if opponent and opponent.delays:
        risk = (risk * 3 + sum(d <= elapsed + 1 for d in opponent.delays)) / (
            3 + len(opponent.delays)
        )
    gain = 0.08 if not session.best_candidate() else 0.015
    now = joint(p, q, points)
    wait = (1 - risk) * joint(min(0.99, p + gain), q, points) - risk * joint(
        q, p, points
    )
    yield_value = -joint(q, p, points)
    return now >= max(wait, yield_value) + max(-1, min(1, lead / 30))


def help_worth(session, free_recommended):
    state = session.state
    team = state["team"]
    if state["kind"] == "object" or any(
        e.get("team") == team and e.get("action") == "help"
        for e in state.get("events", ())
    ):
        return False
    if team == state.get("inherited") and state["kind"] != "cast":
        return False
    used = (state.get("used") or {}).get(team, 0)
    if used < 2:
        return free_recommended or (
            session.remaining_ms() < 1800 and not session.best_candidate()
        )
    if state["kind"] not in ("math", "picture", "cast", "poem"):
        return False
    best = session.best_candidate()
    p = accuracy(session) if best and best.valid else 0.0
    post = {"math": 0.66, "cast": 0.63, "poem": 0.57, "picture": 0.6}.get(
        state["kind"], 0.32
    )
    points = 15 if state["kind"] in ("cast", "code") else 10
    return (post - p) * (points + 5) > 5


_shadows = WeakKeyDictionary()


def degraded(backend):
    gate = getattr(backend, "_gate", None)
    return (
        bool(getattr(gate, "waiting", ()))
        or len(getattr(gate, "active", ())) >= 2
        or len(getattr(backend, "_active", ())) >= 2
    )


def preempt():
    task = _shadows.pop(asyncio.get_running_loop(), None)
    if task and not task.done():
        task.cancel()


async def shadow(session):
    loop = asyncio.get_running_loop()
    if session.kind == "object" or degraded(session.backend) or loop in _shadows:
        return
    task = asyncio.current_task()
    _shadows[loop] = task
    try:
        await asyncio.sleep(0.05)
        if degraded(session.backend) or not session.opponent_active:
            return
        # Isolate mutable solver state and reject all late writes.
        from harness.session import QuestionSession

        child = QuestionSession(
            session.question_id,
            session.kind,
            session.backend,
            solver=session.solver,
            state=session.state,
            deadline_s=session.remaining_ms() / 1000,
            max_inflight=1,
        )
        child.shadow = True
        child.candidates = list(session.candidates)
        child.numeric_first = session.numeric_first
        child.excluded_answers = set(session.excluded_answers)
        child._excluded_keys = set(session._excluded_keys)
        child.wrong_answers = list(session.wrong_answers)

        # Stop background work if another match fills the backend without a new snapshot.
        async def watch_load():
            while True:
                await asyncio.sleep(0.025)
                if degraded(session.backend):
                    task.cancel()
                    return

        monitor = asyncio.create_task(watch_load())
        rev = session.state.get("rev")
        try:
            async with asyncio.timeout(max(0, child.safe_remaining_ms() / 1000)):
                if not child.best_candidate():
                    await child.ensure_fast()
                else:
                    await child._run_verify(child.generation_id)
                if (
                    session.opponent_active
                    and session.state.get("rev") == rev
                    and not task.cancelling()
                ):
                    for c in child.candidates:
                        if (
                            c.valid
                            and c not in session.candidates
                            and not session.is_excluded(c.answer)
                        ):
                            session.record_candidate(
                                c,
                                generation_id=session.generation_id,
                                protect_valid=True,
                            )
        except TimeoutError:
            pass
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
            await child.cancel_all()
    finally:
        if _shadows.get(loop) is task:
            _shadows.pop(loop, None)
