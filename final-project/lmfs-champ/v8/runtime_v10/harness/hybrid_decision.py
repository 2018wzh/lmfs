"""Public-only arena decisions. Priors below are heuristics, not fitted scores."""

import math
from dataclasses import replace

TIERS = {
    "Direct": (8, 64),
    "Fast": (64, 192),
    "Standard": (192, 512),
    "Deep": (512, 1024),
    "Reflect": (1024, 2048),
}


def budget(tier, remaining, tps, context, queue=0, prefill=0.15, verify=0.1, margin=0.3):
    cap = TIERS[tier][1]
    available = max(0, remaining - queue - prefill - verify - margin)
    return max(0, min(cap, context, math.floor(available * tps) if math.isfinite(available) else cap))


def pressured(session):
    return getattr(session, "slow_generation", False)


def verification_budget(session, normal, extended):
    available = max(0.0, session.safe_remaining_ms() / 1000 - 0.15)
    return min(extended if pressured(session) else normal, available)


def limit(session, req, timeout=None):
    if not hasattr(req, "max_tokens") or not hasattr(req, "__dataclass_fields__"):
        return req
    kind = session.kind
    n = req.max_tokens
    if not isinstance(n, int):
        return req
    difficult = kind in ("arc", "math", "code") and any(
        (c.meta.get("conflict") or not c.valid for c in session.candidates)
    )
    tier = next((k for k, (_, cap) in TIERS.items() if n <= cap), "Reflect")
    if difficult and (not pressured(session)) and (n >= 192) and (not req.regex) and (not req.native):
        tier = "Reflect" if session.remaining_ms() > 18000 and n >= 512 else "Deep"
        n = TIERS[tier][1]
    visual = 2048 * (len(req.image) if isinstance(req.image, tuple) else int(bool(req.image)))
    context = 8192 - len(req.prompt.encode()) - visual
    tok = getattr(session.backend, "tokenizer", None)
    if tok and hasattr(tok, "encode"):
        try:
            context = 8192 - len(tok.encode(req.prompt, add_special_tokens=False)) - visual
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
        0,
        session.v8_prefill,
        0.15 if kind in ("code", "arc") else 0.05,
        max(0.3, session.submit_margin_ms / 1000),
    )
    if (
        kind == "math"
        and session.candidates
        and (timeout is not None)
        and (n >= 64)
        and (cap < 24)
        and (not req.native)
    ):
        return None
    if cap < 1:
        return None
    if kind == "math" and req.max_tokens in (448, 576) and req.prompt.startswith("[CALC]"):
        if req.max_tokens == 448:
            return replace(req, max_tokens=min(req.max_tokens, context))
    return replace(req, max_tokens=min(n, cap))


def observe(session, result):
    first = getattr(result, "ttft_ms", None)
    elapsed = getattr(result, "elapsed_ms", 0)
    if (elapsed or 0) >= 2000 or (first or 0) >= 500:
        session.slow_generation = True
    size = len(getattr(result, "token_ids", ()) or ())
    if first is not None and elapsed > first and (size > 4):
        session.v8_speed = max(
            5, min(200, 0.65 * session.v8_speed + 0.35 * (size - 1) * 850 / (elapsed - first))
        )
        session.v8_prefill = 0.65 * session.v8_prefill + 0.35 * first / 1000
