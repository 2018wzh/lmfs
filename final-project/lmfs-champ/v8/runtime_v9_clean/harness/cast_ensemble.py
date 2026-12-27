"""Cast order ensemble and [PICK] tile selector."""
from __future__ import annotations

import asyncio
import os
import base64
import io
import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

from contracts import prompt_protocol as pp
from harness.session import normalize_answer_key

DEFAULT_CAST_TEMPERATURE: float = 2.394996992501495
DEFAULT_SHIFTS: tuple[int, ...] = (0, 3, 6)
DEFAULT_TILE_ORDER: tuple[int, ...] = (5, 2, 4, 6, 8, 1, 3, 7, 9)


@dataclass(frozen=True)
class CastEnsembleResult:
    best_name: str
    probs: dict[str, float]
    agreement_3way: int
    top2_stable: bool
    jsd: float
    margin: float
    per_shift_top1: tuple[str, ...]
    per_shift_probs: tuple[dict[str, float], ...]

    @property
    def valid_orders(self) -> int:
        return len(self.per_shift_top1)

    @property
    def disagreement(self) -> bool:
        return len(set(self.per_shift_top1)) > 1


def _excluded_names(names: Sequence[str], excluded: Iterable[str]) -> set[str]:
    blocked = {normalize_answer_key(n) for n in excluded}
    return {n for n in names if normalize_answer_key(n) in blocked}


def cyclic_shift_candidates(names: Sequence[str], shift: int) -> list[str]:
    n = len(names)
    if n == 0:
        return []
    k = shift % n
    return list(names[k:]) + list(names[:k])


def _softmax(values: Sequence[float], temperature: float = 1.0) -> list[float]:
    if not values:
        return []
    t = max(float(temperature), 1e-6)
    scaled = [float(v) / t for v in values]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps)
    if s <= 0.0 or not math.isfinite(s):
        return [1.0 / len(values)] * len(values)
    return [e / s for e in exps]


def _entropy_base2(dist: Sequence[float]) -> float:
    h = 0.0
    for p in dist:
        if p > 0.0:
            h -= p * math.log2(p)
    return h


def compute_jsd(dists: Sequence[Sequence[float]]) -> float:
    """Compute base-2 Jensen-Shannon divergence across probability distributions."""
    k = len(dists)
    if k <= 1:
        return 0.0
    dim = len(dists[0])
    if dim == 0:
        return 0.0
    mean_dist = [sum(d[i] for d in dists) / k for i in range(dim)]
    h_mean = _entropy_base2(mean_dist)
    mean_h = sum(_entropy_base2(d) for d in dists) / k
    return max(0.0, h_mean - mean_h)


def _extract_probs_from_score(result: Any, temperature: float, expected_n: int) -> list[float] | None:
    if result is None:
        return None
    try:
        logprobs = getattr(result, "logprobs", None)
        if logprobs is not None and len(logprobs) == expected_n:
            if all(math.isfinite(float(v)) for v in logprobs):
                return _softmax(logprobs, temperature=temperature)
        probs = getattr(result, "probs", None)
        if probs is not None and len(probs) == expected_n:
            clean = [float(v) for v in probs]
            total = sum(clean)
            if math.isfinite(total) and total > 0.0 and min(clean) >= 0.0:
                return [v / total for v in clean]
    except (TypeError, ValueError, OverflowError):
        return None
    return None


async def score_cast_ensemble(
    score_fn: Callable,
    raw_prompt: str,
    image: Any,
    *,
    names: Sequence[str] | None = None,
    excluded: Iterable[str] = (),
    shifts: Sequence[int] = DEFAULT_SHIFTS,
    temperature: float = DEFAULT_CAST_TEMPERATURE,
    reverse_orders: bool = False,
) -> CastEnsembleResult | None:
    """Score the same names in each order, optionally reversing each displayed list."""
    canon_names = list(pp.parse_cast_candidates(raw_prompt) if names is None else names)
    excluded_set = _excluded_names(canon_names, excluded)
    if len(canon_names) != len(pp.CAST_LABELS) or len(excluded_set) == len(canon_names):
        return None
    token_ids = pp.QWEN35_TOKEN_IDS["cast"]

    blank = None
    if os.getenv("V6_CAST_DEBIAS") == "1" and image:
        from PIL import Image
        try:
            raw = base64.b64decode(image.split(",")[-1]) if isinstance(image, str) else image
            with Image.open(io.BytesIO(raw)) as original:
                buf = io.BytesIO()
                Image.new("RGB",original.size,"#142236").save(buf,format="PNG")
                blank = buf.getvalue()
        except (ValueError,TypeError,OSError):
            blank = None

    async def _run_shift(shift: int) -> dict[str, float] | None:
        if os.getenv("V6_BALANCED_CAST") == "1" and shift in DEFAULT_SHIFTS:
            # Position-balanced orders, with 36/36 pair reversals across the three lists.
            plan = ("123456789", "974812635", "568397241")[shift // 3]
            shifted_names = [canon_names[int(i)-1] for i in plan]
        else:
            shifted_names = cyclic_shift_candidates(canon_names, shift)
        if reverse_orders:
            shifted_names.reverse()
        prompt = pp.build_cast_prompt(raw_prompt, candidates=shifted_names, excluded=excluded_set)
        try:
            if blank is not None:
                res, bias = await asyncio.gather(
                    score_fn(prompt,token_ids,image), score_fn(prompt,token_ids,blank),
                    return_exceptions=True)
                if isinstance(res,BaseException):return None
                if isinstance(bias,BaseException):bias=None
            else:
                res = await score_fn(prompt, token_ids, image)
                bias = None
        except Exception:
            return None
        probs_vec = _extract_probs_from_score(res, temperature=temperature, expected_n=len(shifted_names))
        if probs_vec is None:
            return None
        if bias is not None:
            prior = _extract_probs_from_score(bias,temperature=temperature,expected_n=len(shifted_names))
            if prior is not None:
                # Fixed coefficient. Do not refit the inherited temperature or mix identity orders.
                probs_vec = _softmax([math.log(max(1e-12,p))-0.25*math.log(max(1e-12,b))
                                      for p,b in zip(probs_vec,prior)])
        return {name: p for name, p in zip(shifted_names, probs_vec)}

    shift_results = await asyncio.gather(*[_run_shift(s) for s in shifts])
    return combine_cast_orders(canon_names, [r for r in shift_results if r is not None], excluded_set)


def fuse_visible(names, full, zoom, excluded=()):
    if full.margin >= .40 or full.valid_orders != 3 or not zoom or zoom.valid_orders != 3:
        return full
    orders = [{name: .65 * a[name] + .35 * b[name] for name in names}
              for a, b in zip(full.per_shift_probs, zoom.per_shift_probs)]
    return combine_cast_orders(names, orders, excluded) or full


def combine_cast_orders(
    canon_names: Sequence[str],
    orders: Sequence[dict[str, float]],
    excluded: Iterable[str] = (),
) -> CastEnsembleResult | None:
    """Condition each order on legal names before computing votes, margins and dispersion."""
    excluded_set = _excluded_names(canon_names, excluded)
    remaining = [n for n in canon_names if n not in excluded_set]
    if not remaining:
        return None
    valid_shift_probs = []
    for sp in orders:
        if excluded_set:
            mass = sum(sp.get(n, 0.0) for n in remaining)
            if not math.isfinite(mass) or mass <= 0:
                continue
            sp = {n: 0.0 if n in excluded_set else sp.get(n, 0.0) / mass for n in canon_names}
        valid_shift_probs.append(sp)
    if not valid_shift_probs:
        return None

    k = len(valid_shift_probs)
    avg_probs = {
        name: sum(sp[name] for sp in valid_shift_probs) / k
        for name in canon_names
    }
    ranked = sorted(remaining, key=lambda name: avg_probs[name], reverse=True)
    best_name = ranked[0]
    p1 = avg_probs[ranked[0]]
    p2 = avg_probs[ranked[1]] if len(ranked) > 1 else 0.0
    margin = p1 - p2

    per_shift_top1: list[str] = []
    per_shift_top2_sets: list[frozenset[str]] = []
    for sp in valid_shift_probs:
        s_ranked = sorted(remaining, key=lambda name: sp[name], reverse=True)
        per_shift_top1.append(s_ranked[0])
        per_shift_top2_sets.append(frozenset(s_ranked[:2]))

    agreement_3way = sum(1 for top1 in per_shift_top1 if top1 == best_name)
    top2_stable = bool(per_shift_top2_sets) and len(set(per_shift_top2_sets)) == 1
    jsd = compute_jsd([[sp[name] for name in canon_names] for sp in valid_shift_probs])

    return CastEnsembleResult(
        best_name=best_name,
        probs=avg_probs,
        agreement_3way=agreement_3way,
        top2_stable=top2_stable,
        jsd=jsd,
        margin=margin,
        per_shift_top1=tuple(per_shift_top1),
        per_shift_probs=tuple(valid_shift_probs),
    )


async def choose_tile_with_pick(
    score_fn: Callable,
    raw_prompt: str,
    image: Any,
    revealed_tiles: Iterable[int],
) -> tuple[int, dict[str, Any]]:
    """Select next tile (1..9) using [PICK] head masked to unrevealed tiles."""
    revealed = {int(t) for t in revealed_tiles if 1 <= int(t) <= 9}
    available = [t for t in range(1, 10) if t not in revealed]
    if not available:
        return DEFAULT_TILE_ORDER[0], {"source": "fallback_empty_available", "scores": {}}

    fallback_tile = next((t for t in DEFAULT_TILE_ORDER if t in available), available[0])
    prompt = pp.build_pick_prompt(raw_prompt, available=available)
    token_ids = pp.QWEN35_TOKEN_IDS["pick"]
    try:
        res = await score_fn(prompt, token_ids, image)
    except Exception as exc:
        return fallback_tile, {"source": "fallback_error", "error": type(exc).__name__, "scores": {}}

    probs_vec = _extract_probs_from_score(res, temperature=1.0, expected_n=9)
    if probs_vec is None:
        return fallback_tile, {"source": "fallback_none", "scores": {}}

    tile_scores = {t: probs_vec[t - 1] for t in available}
    chosen = max(available, key=lambda t: tile_scores[t])
    return chosen, {"source": "pick_head", "scores": tile_scores}
