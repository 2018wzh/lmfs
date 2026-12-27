"""Zero-RAG 20Q object policy module with dual-event pairing and competitive Self-IG."""
from __future__ import annotations

import asyncio
import inspect
import math
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

try:
    from contracts import prompt_protocol as pp
except Exception:  # pragma: no cover - fallback when imported standalone
    pp = None  # type: ignore

try:
    from experiments.object20.policies import FALLBACK_CANDIDATES, FALLBACK_QUESTIONS
except Exception:  # pragma: no cover - fallback when imported standalone
    FALLBACK_CANDIDATES = (
        "桌子", "椅子", "书本", "水杯", "雨伞", "钥匙", "钟表", "眼镜",
        "苹果", "香蕉", "西瓜", "米饭", "咖啡", "汽车", "自行车", "火车",
        "飞机", "手机", "电脑", "电视", "吉他", "钢琴", "篮球", "足球",
        "猫", "狗", "太阳", "月亮", "医院", "图书馆",
    )
    FALLBACK_QUESTIONS = (
        "它是日常生活中常见的物品吗？",
        "它通常在室内使用吗？",
        "它需要电力才能工作吗？",
        "它比一本普通书大吗？",
        "它可以吃或喝吗？",
        "它是有生命的吗？",
    )

VALID_MODES: tuple[str, ...] = (
    "entropy_first",
    "adaptive_ef",
    "candidate_first",
    "self_ig",
    "self_ig_lite",
    "competitive_self_ig",
)
_VERDICT_ACTIONS = frozenset({"yes", "no", "inappropriate", "correct", "wrong", "timeout"})
_PLAY_ACTIONS = frozenset({"ask", "answer"})

_QUESTION_ANGLES: tuple[tuple[str, float], ...] = (
    ("从工作原理或核心属性出发", 0.25),
    ("从常见用途或功能出发", 0.45),
    ("从外观、材质或物理结构出发", 0.65),
    ("从出现环境、场景或所属类别出发", 0.55),
)


@dataclass(frozen=True)
class ObjectDecision:
    action: str  # "ask" or "answer"
    text: str
    mode: str
    confidence: float
    candidates: tuple[str, ...] = ()
    top_question_score: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


from harness.v8 import on

# Closed grammar: one observable binary predicate, no alternatives or compound questions.
PREDICATES=("是生物","是人造物品","是动物","是植物","需要用电","能食用","通常在室内使用",
            "主要由金属制成","通常能单手拿起","有轮子","是交通工具","主要由木材制成",
            "可以穿戴","通常有屏幕","需要充电","属于食物","生活在水中","属于家具",
            "是自然形成的","有翅膀","能自行移动","是液体","是乐器","有按键")

def binary_question(q):
    return q in {f"它{p}吗？" for p in PREDICATES}

def safe_question(asked):
    return next((q for p in PREDICATES if _norm_text(q:=f"它{p}吗？") not in asked),None)

def opponent_pressure(turns, active):
    """Shared turn 6 is the second seat's first opportunity after turn 5."""
    opponent = [t for t in turns if t["team"] != active and t["action"] in ("ask", "answer")]
    early = any(t["action"] == "answer" and 1 <= int(t.get("turn") or 99) <= 6 for t in opponent)
    return early or sum(t["action"] == "answer" for t in opponent[-3:]) >= 2


def posterior(names,probs,other):
    # Shrink overconfident single-order logits toward a prior with explicit missing mass.
    weights=[max(0,p)**.8 for p in probs]
    total=sum(weights) or 1
    prior=[(1-other)/len(names)]*len(names)+[other]
    return dict(zip([*names,"OTHER"],[.8*w/total+.2*b for w,b in zip(weights,prior)]))

def _norm_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").strip().casefold().rstrip("。.!！?？")


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _token_jaccard(a: str, b: str) -> float:
    """Character bigram + CJK/word token Jaccard similarity for question deduplication."""
    na = re.sub(r"[\s？?。，,！!、：:；;\"'“”‘’「」『』（）()]", "", _norm_text(a))
    nb = re.sub(r"[\s？?。，,！!、：:；;\"'“”‘’「」『』（）()]", "", _norm_text(b))
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    sa = {na[i : i + 2] for i in range(max(len(na) - 1, 1))}
    sb = {nb[i : i + 2] for i in range(max(len(nb) - 1, 1))}
    union = len(sa | sb)
    return len(sa & sb) / union if union else 0.0


def pair_pk_object_events(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Pair official pk.py dual events into chronological turns.

    Handles:
      - Dual events: {"action": "ask"|"answer", "value": ...} followed by
        {"action": "yes"|"no"|"inappropriate"|"correct"|"wrong"|"timeout"}
        sharing (number, turn, team) (or adjacent with rev progression).
      - Standalone timeout events.
      - Single-event legacy dicts carrying "reply" or "result".
    """
    raw_events = state.get("events") or state.get("history") or []
    paired: list[dict[str, Any]] = []
    pending: dict[tuple[Any, Any, Any], dict[str, Any]] = {}

    for idx, ev in enumerate(raw_events):
        if not isinstance(ev, dict):
            continue
        number = ev.get("number", state.get("number"))
        turn = ev.get("turn", idx + 1)
        team = ev.get("team", ev.get("actor"))
        action = str(ev.get("action") or "").strip().lower()
        rev = ev.get("rev", idx)
        text = str(ev.get("value") if ev.get("value") is not None else ev.get("text") or "").strip()
        explicit_verdict = ev.get("reply") if ev.get("reply") is not None else ev.get("result")
        if explicit_verdict is None and "verdict" in ev:
            explicit_verdict = ev.get("verdict")

        key = (number, turn, team)

        # Single-event backward-compatible record already carrying verdict/reply/result.
        if action in _PLAY_ACTIONS and explicit_verdict is not None:
            paired.append(
                {
                    "turn": turn,
                    "team": team,
                    "action": action,
                    "text": text,
                    "verdict": str(explicit_verdict).strip().lower(),
                    "rev": rev,
                }
            )
            continue

        if action in _PLAY_ACTIONS:
            entry = {
                "turn": turn,
                "team": team,
                "action": action,
                "text": text,
                "verdict": "",
                "rev": rev,
            }
            pending[key] = entry
            paired.append(entry)
            continue

        if action in _VERDICT_ACTIONS:
            matched = pending.pop(key, None)
            if matched is None:
                # Try matching latest unanswered play event for the same (number, team).
                for pkey in list(pending.keys())[::-1]:
                    if pkey[0] == number and pkey[2] == team:
                        matched = pending.pop(pkey)
                        break
            if matched is not None:
                matched["verdict"] = action
                if rev is not None:
                    matched["rev"] = rev
            elif action == "timeout":
                paired.append(
                    {
                        "turn": turn,
                        "team": team,
                        "action": "timeout",
                        "text": text,
                        "verdict": "timeout",
                        "rev": rev,
                    }
                )
            continue

        if action == "timeout":
            paired.append(
                {
                    "turn": turn,
                    "team": team,
                    "action": "timeout",
                    "text": text,
                    "verdict": str(explicit_verdict or "timeout").strip().lower(),
                    "rev": rev,
                }
            )

    paired.sort(key=lambda item: (item["turn"] if item["turn"] is not None else -1, item["rev"] if item["rev"] is not None else -1))
    return paired


def object_state_version(state: dict[str, Any]) -> tuple[Any, ...]:
    """Deterministic version tuple for caching / state-change detection."""
    turns = pair_pk_object_events(state)
    active = state.get("active") if "active" in state else state.get("team")
    return (
        state.get("number"),
        state.get("turn"),
        active,
        tuple(
            (t["turn"], t["team"], t["action"], t["text"], t["verdict"])
            for t in turns
        ),
    )


def format_object_public_context(
    public_prompt: str,
    turns: Sequence[dict[str, Any]],
    active_team: str | None = None,
    remaining: int | None = None,
) -> str:
    """Format strictly public prompt + paired history for the model."""
    parts: list[str] = []
    if public_prompt and public_prompt.strip():
        parts.append(public_prompt.strip())
    if remaining is not None:
        parts.append(f"当前剩余回合：{remaining}。")

    history_lines: list[str] = []
    for t in turns:
        action = t.get("action")
        text = t.get("text", "")
        verdict = t.get("verdict") or "pending"
        if action in ("ask", "answer") and text:
            if active_team is not None:
                actor = "我方" if t.get("team") == active_team else "对方"
            else:
                actor = str(t.get("team") or "玩家")
            history_lines.append(f"{actor} {action}: {text} -> {verdict}")
        elif action == "timeout":
            actor = "我方" if active_team is not None and t.get("team") == active_team else "对方"
            history_lines.append(f"{actor} timeout -> timeout")

    if history_lines:
        parts.append("公开问答历史：\n" + "\n".join(history_lines))
    return "\n\n".join(parts)


def clean_object_output(text: str | None, mode: str) -> str:
    """Normalize raw model output for ask / guess actions."""
    s = (text or "").strip()
    if not s:
        return ""
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if not lines:
        return ""
    line = lines[0]
    line = re.sub(r"^(?:答案|回答|问题|猜测|提问)[:：]\s*", "", line).strip()
    line = re.sub(r"^\s*\d+[.、)）]\s*", "", line).strip()
    if mode in ("guess", "answer"):
        line = re.split(r"[、,，;；/]", line)[0].strip()
        line = line.strip("「」『』“”\"'。！!？?`")
    else:
        line = line.strip("「」『』“”\"'`")
        if line and not line.endswith(("？", "?")):
            line += "？"
    return line.strip()


def parse_bitvector(text: str | None, n: int) -> list[str] | None:
    """Parse a length-n partition bitvector containing only '1', '0', '?'."""
    if not text or n <= 0:
        return None
    s = text.strip()
    # Prefer the first contiguous or space-separated token sequence matching length n.
    m = re.search(rf"(?<![01?])([01?](?:[\s,|/]*[01?]){{{n - 1}}})(?![01?])", s)
    if m:
        tokens = re.findall(r"[01?]", m.group(1))
        if len(tokens) == n:
            return tokens
    tokens = re.findall(r"[01?]", s)
    if len(tokens) == n:
        return tokens
    return None


def compute_ig_and_risk(
    bits: Sequence[str],
    weights: Sequence[float],
    *,
    p_other: float = 0.25,
    uncertain_p: float = 0.5,
) -> dict[str, float]:
    """Compute information gain, uncertainty fraction, and opponent steal risk.

    Normalizes candidate weights so sum(p_i) = 1 - p_other, with explicit OTHER
    mass p_other having P(Y|other) = 0.5.
    """
    n = len(bits)
    if n == 0 or len(weights) != n:
        return {"ig": 0.0, "h_y": 0.0, "cond_h": 0.0, "p_y": 0.5, "uncertain_frac": 1.0, "r_opp": 0.0}

    p_other = max(0.0, min(0.99, float(p_other)))
    clean_w = [max(0.0, float(w)) if math.isfinite(float(w)) else 0.0 for w in weights]
    total_w = sum(clean_w)
    if total_w <= 0.0:
        clean_w = [1.0] * n
        total_w = float(n)

    cand_mass = 1.0 - p_other
    probs = [(w / total_w) * cand_mass for w in clean_w]

    p_y = p_other * 0.5
    cond_h = p_other * 1.0
    uncertain_mass = 0.0
    max_y = 0.0
    max_n = 0.0

    for b, p in zip(bits, probs):
        if b == "1":
            p_y += p
            if p > max_y:
                max_y = p
        elif b == "0":
            if p > max_n:
                max_n = p
        else:
            p_y += p * uncertain_p
            cond_h += p * 1.0
            uncertain_mass += p

    h_y = _binary_entropy(p_y)
    ig = max(0.0, h_y - cond_h)
    uncertain_frac = (uncertain_mass / cand_mass) if cand_mass > 0 else 0.0
    r_opp = max_y + max_n
    return {
        "ig": ig,
        "h_y": h_y,
        "cond_h": cond_h,
        "p_y": p_y,
        "uncertain_frac": uncertain_frac,
        "r_opp": r_opp,
    }


def _parse_candidates(text: str | None, wrong_norm: set[str], max_candidates: int = 10) -> list[str]:
    if not text:
        return []
    raw_items: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^(?:候选|名单|目标|答案)[:：]\s*", "", line).strip()
        line = re.sub(r"^\s*[-*•]?\s*\d+[.、)）]\s*", "", line).strip()
        line = re.sub(r"^\s*[-*•]\s*", "", line).strip()
        parts = re.split(r"[、,，;；|/]+", line)
        for p in parts:
            item = p.strip("「」『』“”\"'。！!？?` ")
            item = re.sub(r"\s*\(.*?\)\s*$", "", item).strip()
            item = re.sub(r"\s*（.*?）\s*$", "", item).strip()
            if item and len(item) <= 24:
                raw_items.append(item)

    dedup: list[str] = []
    seen: set[str] = set(wrong_norm)
    for item in raw_items:
        n = _norm_text(item)
        if not n or n in seen:
            continue
        seen.add(n)
        dedup.append(item)
        if len(dedup) >= max_candidates:
            break
    return dedup


def _accepts_regex_kwarg(fn: Callable) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if name == "regex" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


async def _call_many(
    generate_fn: Callable,
    generate_many_fn: Callable | None,
    specs: list[tuple[str, int, float] | tuple[str, int, float, str | None]],
) -> list[str | None]:
    if not specs:
        return []
    if generate_many_fn is not None:
        if getattr(generate_many_fn, "accepts_regex", False):
            return list(await generate_many_fn(specs))
        stripped = [(s[0], s[1], s[2]) for s in specs]
        return list(await generate_many_fn(stripped))

    supports_regex = _accepts_regex_kwarg(generate_fn)

    async def _one(spec: tuple[str, int, float] | tuple[str, int, float, str | None]) -> str | None:
        p, mt, t = spec[0], spec[1], spec[2]
        rx = spec[3] if len(spec) >= 4 else None
        if rx is not None and supports_regex:
            return await generate_fn(p, mt, t, regex=rx)
        return await generate_fn(p, mt, t)

    return list(await asyncio.gather(*[_one(s) for s in specs]))


def _prefix(kind: str, fallback: str) -> str:
    if pp is not None:
        return pp.PREFIXES.get(kind, fallback)
    return fallback


def _trigger() -> str:
    return pp.ANSWER_TRIGGER if pp is not None else "答案："


_LITE_QUESTION_ANGLES: tuple[tuple[str, float], ...] = (
    ("从物理特征或外观结构出发", 0.55),
    ("从用途、功能或行为习惯出发", 0.80),
    ("从出现环境、材质或来源背景出发", 1.00),
)


class ObjectPolicy:
    """Unified Zero-RAG 20Q policy supporting 5 strategies."""

    def __init__(
        self,
        mode: str = "entropy_first",
        *,
        lam: float = 0.35,
        mu: float = 0.25,
        nu: float = 0.40,
        p_other: float = 0.25,
        guess_remaining_threshold: int = 2,
        max_candidates: int = 10,
        num_questions: int = 4,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown ObjectPolicy mode: {mode!r}; expected one of {VALID_MODES}")
        self.mode = mode
        self.lam = lam
        self.mu = mu
        self.nu = nu
        self.p_other = p_other
        self.guess_remaining_threshold = guess_remaining_threshold
        self.max_candidates = max_candidates
        self.num_questions = max(1, min(4, num_questions))
        # Per-question surviving candidate pool keyed by game_id/number.
        # Stores (turns_signature, surviving_candidates) to guarantee zero cross-game leakage.
        self._surviving_pools: dict[str, tuple[tuple[tuple[Any, ...], ...], list[str]]] = {}

    def reset_state(self, pool_key: str | None = None) -> None:
        if pool_key is None:
            self._surviving_pools.clear()
        else:
            self._surviving_pools.pop(str(pool_key), None)

    @staticmethod
    def _pool_key(public_state: dict[str, Any]) -> str:
        key = public_state.get("game_id") if public_state.get("game_id") is not None else public_state.get("number")
        return str(key) if key is not None else "default"

    @staticmethod
    def _turns_signature(turns: Sequence[dict[str, Any]]) -> tuple[tuple[Any, ...], ...]:
        return tuple(
            (t.get("turn"), t.get("team"), t.get("action"), t.get("text"), t.get("verdict"))
            for t in turns
        )

    def _get_surviving_candidates(
        self,
        pool_key: str,
        turns: Sequence[dict[str, Any]],
        wrong_norm: set[str],
        external: Sequence[str] | None = None,
    ) -> list[str]:
        if external is not None:
            source = list(external)
        elif len(turns) == 0:
            self._surviving_pools.pop(pool_key, None)
            return []
        else:
            entry = self._surviving_pools.get(pool_key)
            if not entry:
                return []
            prev_sig, prev_cands = entry
            curr_sig = self._turns_signature(turns)
            if len(curr_sig) < len(prev_sig) or curr_sig[: len(prev_sig)] != prev_sig:
                self._surviving_pools.pop(pool_key, None)
                return []
            source = list(prev_cands)

        dedup: list[str] = []
        seen: set[str] = set(wrong_norm)
        for item in source:
            text = str(item or "").strip()
            norm = _norm_text(text)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            dedup.append(text)
        return dedup

    @staticmethod
    def _merge_candidates(
        surviving: Sequence[str],
        fresh: Sequence[str],
        wrong_norm: set[str],
        cap: int,
    ) -> list[str]:
        merged: list[str] = []
        seen: set[str] = set(wrong_norm)
        for item in (*surviving, *fresh):
            text = str(item or "").strip()
            norm = _norm_text(text)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            merged.append(text)
            if len(merged) >= cap:
                break
        return merged

    def _time_left(self, deadline: float | None) -> float:
        if deadline is None:
            return float("inf")
        return deadline - time.monotonic()

    def _fallback_guess(self, wrong_norm: set[str]) -> str:
        for cand in FALLBACK_CANDIDATES:
            if _norm_text(cand) not in wrong_norm:
                return cand
        idx = 1
        while _norm_text(f"未知物体{idx}") in wrong_norm:
            idx += 1
        return f"未知物体{idx}"

    def _fallback_question(self, asked_norm: set[str], turn: int) -> str:
        for q in FALLBACK_QUESTIONS:
            if _norm_text(q) not in asked_norm:
                return q
        return f"它通常出现在第{turn}类常见生活场景中吗？"

    def _ask_prompt(self, context: str, excluded_note: str = "", extra_hint: str = "") -> str:
        body = context
        if extra_hint:
            body = f"{body}\n\n{extra_hint}"
        if excluded_note:
            body = f"{body}\n\n{excluded_note}"
        return f"{_prefix('object_ask', '[ASK]')}\n{body}\n请提出一个能高效缩小范围的是/否问题。\n{_trigger()}"

    def _guess_prompt(self, context: str, excluded_note: str = "", extra_hint: str = "") -> str:
        body = context
        if extra_hint:
            body = f"{body}\n\n{extra_hint}"
        if excluded_note:
            body = f"{body}\n\n{excluded_note}"
        return f"{_prefix('object_guess', '[GUESS]')}\n{body}\n不进行提问。输出最可能的目标名称，只输出名称。\n{_trigger()}"

    async def _generate_candidates(
        self,
        context: str,
        wrong_norm: set[str],
        generate_fn: Callable,
        *,
        max_candidates: int | None = None,
        max_tokens: int = 128,
    ) -> list[str]:
        cap = max_candidates if max_candidates is not None else self.max_candidates
        wrong_note = ""
        if wrong_norm:
            wrong_note = f"\n已排除的错误猜测（不得包含）：{'、'.join(sorted(wrong_norm))}"
        prompt = (
            f"{context}{wrong_note}\n\n"
            f"请根据以上公开信息，列出{cap}个最可能的具体目标名称，用顿号分隔，不要解释：\n{_trigger()}"
        )
        raw = await generate_fn(prompt, max_tokens, 0.2)
        return _parse_candidates(raw, wrong_norm, max_candidates=cap)

    async def _direct_action(
        self,
        context: str,
        action_mode: str,
        excluded_norm: set[str],
        turn: int,
        generate_fn: Callable,
        *,
        extra_hint: str = "",
        candidates: Sequence[str] = (),
        top_question_score: float | None = None,
        diagnostics: dict[str, Any] | None = None,
    ) -> ObjectDecision:
        diag = dict(diagnostics or {})
        label = "已排除的错误猜测" if action_mode == "guess" else "已提问过的问题"
        for attempt in range(2):
            note = ""
            if attempt > 0 and excluded_norm:
                note = f"{label}（禁止重复）：{'、'.join(sorted(excluded_norm))}"
            prompt = (
                self._guess_prompt(context, note, extra_hint)
                if action_mode == "guess"
                else self._ask_prompt(context, note, extra_hint)
            )
            raw = await generate_fn(prompt, 48, 0.0)
            cleaned = clean_object_output(raw, action_mode)
            if cleaned and _norm_text(cleaned) not in excluded_norm:
                diag["attempts"] = attempt + 1
                diag["fallback_used"] = False
                return ObjectDecision(
                    action="answer" if action_mode == "guess" else "ask",
                    text=cleaned,
                    mode=self.mode,
                    confidence=0.65 if action_mode == "guess" else 0.70,
                    candidates=tuple(candidates),
                    top_question_score=top_question_score,
                    diagnostics=diag,
                )

        diag["attempts"] = 2
        diag["fallback_used"] = True
        if action_mode == "guess":
            return ObjectDecision(
                action="answer",
                text=self._fallback_guess(excluded_norm),
                mode=self.mode,
                confidence=0.10,
                candidates=tuple(candidates),
                top_question_score=top_question_score,
                diagnostics=diag,
            )
        return ObjectDecision(
            action="ask",
            text=self._fallback_question(excluded_norm, turn),
            mode=self.mode,
            confidence=0.20,
            candidates=tuple(candidates),
            top_question_score=top_question_score,
            diagnostics=diag,
        )

    async def decide(
        self,
        public_state: dict[str, Any],
        generate_fn: Callable,
        generate_many_fn: Callable | None = None,
        *,
        deadline: float | None = None,
        score_fn=None,
    ) -> ObjectDecision:
        turns = pair_pk_object_events(public_state)
        active = public_state.get("active") if "active" in public_state else public_state.get("team")
        turn = int(public_state.get("turn") or (len(turns) + 1))
        # Public arena snapshots carry seconds in remaining. The simulator carries turns.
        # Turn is shared by both players and starts at 1. Preview has turn 0.
        if "phase" in public_state or "rev" in public_state:
            remaining = max(0, 21 - max(1, turn))
        else:
            remaining = int(public_state.get("remaining") if public_state.get("remaining") is not None else max(0, 21 - turn))
        public_prompt = str(public_state.get("prompt") or "")

        wrong_norm = {
            _norm_text(t["text"])
            for t in turns
            if t["action"] == "answer" and t["verdict"] == "wrong" and t["text"]
        }
        asked_texts = [t["text"] for t in turns if t["action"] == "ask" and t["text"]]
        asked_norm = {_norm_text(q) for q in asked_texts}
        yes_count = sum(1 for t in turns if t["action"] == "ask" and t["verdict"] == "yes")
        last_turn = turns[-1] if turns else None
        last_opp_yes = bool(
            last_turn
            and active is not None
            and last_turn["team"] != active
            and last_turn["action"] == "ask"
            and last_turn["verdict"] == "yes"
        )

        context = format_object_public_context(public_prompt, turns, active_team=active, remaining=remaining)
        diag: dict[str, Any] = {
            "turn": turn,
            "remaining": remaining,
            "yes_count": yes_count,
            "last_opp_yes": last_opp_yes,
            "question_scores": [],
        }

        competitive = on("OBJECT_COMP")
        adaptive = competitive and os.getenv("V8_OBJECT_ADAPTIVE") == "1"
        pressure = adaptive and opponent_pressure(turns, active)
        if adaptive:
            diag["opponent_pressure"] = pressure
        # Limit information disclosure until both seats have had an early guess opportunity.
        opening = adaptive and turn <= 6
        if competitive and (not adaptive or opening or pressure or yes_count >= 2):
            from contracts import prompt_protocol as pp
            guesses=[t for t in turns if t["team"]!=active and t["action"]=="answer"]
            aggro=len(guesses)>=2 or any(int(t.get("turn") or 99)<=5 for t in guesses)
            valid=[t for t in turns if t["verdict"]!="inappropriate"]
            context=format_object_public_context(public_prompt,valid,active_team=active,remaining=remaining)
            names=await self._generate_candidates(context,wrong_norm,generate_fn,max_candidates=3,max_tokens=32)
            names=[n for n in names if re.fullmatch(r"[\w·-]{1,16}",n) and n.upper()!="OTHER"]
            if not names:names=[self._fallback_guess(wrong_norm)]
            choices=names+["以上都不是"]
            probs=[1/(i+1) for i in range(len(names))]+[1.]
            immediate=remaining<=4 or (last_opp_yes and (yes_count>=2 or len(names)==1))
            if not immediate and score_fn and self._time_left(deadline)>.2:
                q=context+"\n最可能的目标？"+''.join(f"\n{k}. {v}" for k,v in zip("ABCD",choices))+pp.ANSWER_TRIGGER
                try:
                    score=await asyncio.wait_for(score_fn(q,pp.QWEN35_TOKEN_IDS["math_choice"][:len(choices)]),
                        timeout=min(.5,self._time_left(deadline)-.1))
                    if score and len(score.probs)==len(choices):probs=score.probs
                except (TimeoutError,ValueError):pass
            dist=posterior(names,probs,self.p_other)
            best=max(names,key=dist.get)
            if adaptive:
                aggro = pressure
                entropy = -sum(p * math.log2(p) for p in dist.values() if p > 0)
                diag["candidate_entropy_bits"] = entropy
                confident = entropy <= 1.0 and dist[best] > dist["OTHER"]
            if not adaptive or opening or pressure or confident:
                threshold=.79 if aggro else .61
                narrow=last_opp_yes and (yes_count>=2 or len(names)==1 or dist[best]>=.45)
                snipe=remaining<=4 or narrow
                question=safe_question(asked_norm)
                guess=snipe or dist[best]>=threshold or not question
                if pressure and not guess:
                    # A direct counterguess gives the opponent no new binary clue.
                    return await self._direct_action(
                        context, "guess", wrong_norm, turn, generate_fn, diagnostics=diag,
                    )
                diag.update(aggressive=aggro,posterior=dist,threshold=threshold,free_ride=snipe)
                return ObjectDecision("answer" if guess else "ask",best if guess else question,self.mode,
                                      dist[best],tuple(names),diagnostics=diag)

        # --- Mode 1: entropy_first (protocol-fixed baseline) ---
        if self.mode == "entropy_first":
            should_guess = (
                remaining <= self.guess_remaining_threshold
                or yes_count >= 4
                or (remaining <= 4 and yes_count >= 3)
            )
            return await self._direct_action(
                context,
                "guess" if should_guess else "ask",
                wrong_norm if should_guess else asked_norm,
                turn,
                generate_fn,
                diagnostics=diag,
            )

        # --- Mode 1b: adaptive_ef (opponent-adaptive entropy-first, zero extra calls) ---
        if self.mode == "adaptive_ef":
            opp_actions = [
                t["action"]
                for t in turns
                if t["team"] != active and t["action"] in ("ask", "answer")
            ]
            aggressive = (
                len(opp_actions) >= 2
                and opp_actions[-1] == "answer"
                and opp_actions[-2] == "answer"
            )
            last_own_guess_turn = max(
                (
                    int(t["turn"])
                    for t in turns
                    if t["team"] == active and t["action"] == "answer" and t.get("turn") is not None
                ),
                default=-999,
            )
            diag["adaptive_aggressive"] = aggressive
            diag["last_own_guess_turn"] = last_own_guess_turn
            if aggressive:
                first_response = (os.getenv("V7_OBJECT_EARLY") == "1" and
                                  last_own_guess_turn < 0 and turn >= 5)
                should_guess = (
                    first_response or (yes_count >= 2)
                    or (turn >= 9 and turn - last_own_guess_turn >= 4)
                    or (remaining <= 4)
                )
                if first_response:diag["guess_trigger"] = "first_response_to_two_guesses"
            else:
                should_guess = (
                    remaining <= self.guess_remaining_threshold
                    or yes_count >= 4
                    or (remaining <= 4 and yes_count >= 3)
                )
            return await self._direct_action(
                context,
                "guess" if should_guess else "ask",
                wrong_norm if should_guess else asked_norm,
                turn,
                generate_fn,
                diagnostics=diag,
            )

        # --- Modes 2-5 generate explicit candidate list first ---
        if self.mode in ("candidate_first", "self_ig_lite"):
            t_cand0 = time.monotonic()
            cand_cap = min(self.max_candidates, 8)
            pool_key = self._pool_key(public_state)
            external_surviving = public_state.get("_surviving_candidates")
            surviving = self._get_surviving_candidates(
                pool_key,
                turns,
                wrong_norm,
                external=external_surviving if isinstance(external_surviving, (list, tuple)) else None,
            )
            fresh = await self._generate_candidates(
                context,
                wrong_norm,
                generate_fn,
                max_candidates=cand_cap,
                max_tokens=88,
            )
            candidates = self._merge_candidates(surviving, fresh, wrong_norm, cap=cand_cap)
            self._surviving_pools[pool_key] = (self._turns_signature(turns), list(candidates))
            candidate_ms = (time.monotonic() - t_cand0) * 1000.0
            diag["candidate_ms"] = round(candidate_ms, 3)
            diag["surviving_in_count"] = len(surviving)
            diag["fresh_candidates_count"] = len(fresh)
            diag["candidates_count"] = len(candidates)
        else:
            candidates = await self._generate_candidates(context, wrong_norm, generate_fn)
            diag["candidates_count"] = len(candidates)

        # --- Mode 2: candidate_first ---
        if self.mode == "candidate_first":
            should_guess = (
                remaining <= self.guess_remaining_threshold
                or yes_count >= 4
                or (len(candidates) <= 1 and remaining <= 6)
            )
            if should_guess and candidates:
                diag["fallback_used"] = False
                return ObjectDecision(
                    action="answer",
                    text=candidates[0],
                    mode=self.mode,
                    confidence=0.75 if len(candidates) == 1 else 0.55,
                    candidates=tuple(candidates),
                    diagnostics=diag,
                )
            cand_hint = f"当前候选列表：{'、'.join(candidates)}" if candidates else ""
            return await self._direct_action(
                context,
                "guess" if should_guess else "ask",
                wrong_norm if should_guess else asked_norm,
                turn,
                generate_fn,
                extra_hint=cand_hint,
                candidates=candidates,
                diagnostics=diag,
            )

        # --- Mode 3: self_ig_lite (3Q + 3P concurrent, tight deadline degradation) ---
        if self.mode == "self_ig_lite":
            diag["question_gen_ms"] = 0.0
            diag["partition_ms"] = 0.0
            diag["degraded_to_candidate_first"] = False
            diag["degraded_reason"] = "none"
            diag["ig_scores"] = []

            should_guess = (
                remaining <= self.guess_remaining_threshold
                or yes_count >= 4
                or (len(candidates) <= 1 and remaining <= 6)
            )
            if should_guess:
                if candidates:
                    diag["fallback_used"] = False
                    return ObjectDecision(
                        action="answer",
                        text=candidates[0],
                        mode=self.mode,
                        confidence=0.75 if len(candidates) == 1 else 0.55,
                        candidates=tuple(candidates),
                        diagnostics=diag,
                    )
                return await self._direct_action(
                    context,
                    "guess",
                    wrong_norm,
                    turn,
                    generate_fn,
                    candidates=candidates,
                    diagnostics=diag,
                )

            if len(candidates) < 2 or self._time_left(deadline) < 0.90:
                reason = "too_few_candidates" if len(candidates) < 2 else "tight_deadline"
                diag["degraded_to_candidate_first"] = True
                diag["degraded"] = reason
                diag["degraded_reason"] = reason
                cand_hint = f"当前候选列表：{'、'.join(candidates)}" if candidates else ""
                return await self._direct_action(
                    context,
                    "ask",
                    asked_norm,
                    turn,
                    generate_fn,
                    extra_hint=cand_hint,
                    candidates=candidates,
                    diagnostics=diag,
                )

            # Generate 3 concurrent questions (max_tokens=32, temps 0.55, 0.80, 1.00).
            cand_list_str = "、".join(candidates)
            asked_note = (
                f"已提问过的问题（严禁重复或同义改写）：{'；'.join(asked_texts[-12:])}\n"
                if asked_texts
                else ""
            )
            q_specs: list[tuple[str, int, float]] = []
            for angle, temp in _LITE_QUESTION_ANGLES:
                q_prompt = (
                    f"{_prefix('object_ask', '[ASK]')}\n{context}\n\n"
                    f"当前候选列表：{cand_list_str}\n"
                    f"{asked_note}"
                    f"请{angle}，提出一个能把上述候选尽量平分的是/否问题，只输出问题本身。\n"
                    f"{_trigger()}"
                )
                q_specs.append((q_prompt, 32, temp))

            t_q0 = time.monotonic()
            raw_questions = await _call_many(generate_fn, generate_many_fn, q_specs)
            diag["question_gen_ms"] = round((time.monotonic() - t_q0) * 1000.0, 3)

            valid_qs: list[str] = []
            seen_q: set[str] = set(asked_norm)
            for rq in raw_questions:
                cq = clean_object_output(rq, "ask")
                nq = _norm_text(cq)
                if not nq or nq in seen_q:
                    continue
                seen_q.add(nq)
                valid_qs.append(cq)

            if not valid_qs:
                diag["degraded_to_candidate_first"] = True
                diag["degraded"] = "no_valid_questions"
                diag["degraded_reason"] = "no_valid_questions"
                return await self._direct_action(
                    context,
                    "ask",
                    asked_norm,
                    turn,
                    generate_fn,
                    extra_hint=f"当前候选列表：{cand_list_str}",
                    candidates=candidates,
                    diagnostics=diag,
                )

            if len(valid_qs) == 1 or self._time_left(deadline) < 0.55:
                reason = "single_question" if len(valid_qs) == 1 else "skip_bitvector_deadline"
                diag["degraded_to_candidate_first"] = True
                diag["degraded"] = reason
                diag["degraded_reason"] = reason
                return ObjectDecision(
                    action="ask",
                    text=valid_qs[0],
                    mode=self.mode,
                    confidence=0.55,
                    candidates=tuple(candidates),
                    diagnostics=diag,
                )

            # Run 3 (up to len(valid_qs)) concurrent bitvector partitions (regex-constrained exact length).
            numbered_cands = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(candidates))
            bv_regex = rf"[01?]{{{len(candidates)}}}"
            bv_specs: list[tuple[str, int, float, str]] = []
            for q in valid_qs[:3]:
                bv_prompt = (
                    f"候选目标（共{len(candidates)}个）：\n{numbered_cands}\n\n"
                    f"问题：{q}\n"
                    f"请依次判断每个候选目标对该问题的回答，输出恰好{len(candidates)}个字符："
                    f"1=是，0=否，?=不确定。只输出这{len(candidates)}个字符，不要其他内容。\n{_trigger()}"
                )
                bv_specs.append((bv_prompt, len(candidates), 0.0, bv_regex))

            t_p0 = time.monotonic()
            raw_bvs = await _call_many(generate_fn, generate_many_fn, bv_specs)
            diag["partition_ms"] = round((time.monotonic() - t_p0) * 1000.0, 3)

            weights = [1.0 / (i + 1.0) ** 0.35 for i in range(len(candidates))]
            ig_scores: list[dict[str, Any]] = []
            best_entry: dict[str, Any] | None = None
            for q, raw_bv in zip(valid_qs[:3], raw_bvs):
                bits = parse_bitvector(raw_bv, len(candidates))
                if bits is None:
                    continue
                metrics = compute_ig_and_risk(bits, weights, p_other=self.p_other)
                entry = {
                    "question": q,
                    "bits": "".join(bits),
                    "ig": round(metrics["ig"], 6),
                    "score": round(metrics["ig"], 6),
                    "uncertain_frac": round(metrics["uncertain_frac"], 6),
                }
                ig_scores.append(entry)
                if best_entry is None or entry["ig"] > best_entry["ig"]:
                    best_entry = entry

            diag["ig_scores"] = ig_scores
            diag["question_scores"] = ig_scores

            if best_entry is not None:
                return ObjectDecision(
                    action="ask",
                    text=best_entry["question"],
                    mode=self.mode,
                    confidence=min(0.95, 0.50 + max(0.0, best_entry["ig"]) * 0.45),
                    candidates=tuple(candidates),
                    top_question_score=best_entry["ig"],
                    diagnostics=diag,
                )

            diag["degraded_to_candidate_first"] = True
            diag["degraded"] = "malformed_bitvectors"
            diag["degraded_reason"] = "malformed_bitvectors"
            return ObjectDecision(
                action="ask",
                text=valid_qs[0],
                mode=self.mode,
                confidence=0.50,
                candidates=tuple(candidates),
                diagnostics=diag,
            )

        # --- Modes 3 & 4: self_ig & competitive_self_ig ---
        diag["degraded_reason"] = "none"
        # Immediate hard guess checks before spending extra question budget.
        hard_guess = (
            remaining <= (3 if self.mode == "competitive_self_ig" else self.guess_remaining_threshold)
            or yes_count >= 4
            or (self.mode == "competitive_self_ig" and len(candidates) <= 3 and remaining <= 8 and len(candidates) > 0)
            or (self.mode == "competitive_self_ig" and last_opp_yes and turn >= 6 and 0 < len(candidates) <= 5)
        )
        if hard_guess:
            diag["guess_trigger"] = "hard_rule"
            if candidates:
                return ObjectDecision(
                    action="answer",
                    text=candidates[0],
                    mode=self.mode,
                    confidence=0.80 if len(candidates) <= 2 else 0.60,
                    candidates=tuple(candidates),
                    diagnostics=diag,
                )
            return await self._direct_action(
                context, "guess", wrong_norm, turn, generate_fn, candidates=candidates, diagnostics=diag
            )

        # Tight deadline or empty candidates -> fall back cleanly to candidate-first / direct ask.
        if not candidates or self._time_left(deadline) < 1.2:
            diag["degraded"] = "no_candidates" if not candidates else "tight_deadline"
            diag["degraded_reason"] = "too_few_candidates" if not candidates else "tight_deadline"
            cand_hint = f"当前候选列表：{'、'.join(candidates)}" if candidates else ""
            return await self._direct_action(
                context,
                "ask",
                asked_norm,
                turn,
                generate_fn,
                extra_hint=cand_hint,
                candidates=candidates,
                diagnostics=diag,
            )

        # Generate 3-4 candidate questions concurrently from distinct angles.
        cand_list_str = "、".join(candidates)
        q_specs: list[tuple[str, int, float]] = []
        for angle, temp in _QUESTION_ANGLES[: self.num_questions]:
            q_prompt = (
                f"{_prefix('object_ask', '[ASK]')}\n{context}\n\n"
                f"当前候选列表：{cand_list_str}\n"
                f"请{angle}，提出一个能把上述候选尽量平分的是/否问题，只输出问题本身。\n"
                f"{_trigger()}"
            )
            q_specs.append((q_prompt, 48, temp))

        raw_questions = await _call_many(generate_fn, generate_many_fn, q_specs)
        unique_questions: list[str] = []
        seen_q: set[str] = set(asked_norm)
        for rq in raw_questions:
            cq = clean_object_output(rq, "ask")
            nq = _norm_text(cq)
            if not nq or nq in seen_q:
                continue
            seen_q.add(nq)
            unique_questions.append(cq)

        if not unique_questions:
            diag["degraded"] = "no_valid_questions"
            diag["degraded_reason"] = "no_valid_questions"
            return await self._direct_action(
                context,
                "ask",
                asked_norm,
                turn,
                generate_fn,
                extra_hint=f"当前候选列表：{cand_list_str}",
                candidates=candidates,
                diagnostics=diag,
            )

        # If budget is tight, pick the first valid generated question without bitvector scoring.
        if self._time_left(deadline) < 0.8:
            diag["degraded"] = "skip_bitvector_deadline"
            diag["degraded_reason"] = "skip_bitvector_deadline"
            return ObjectDecision(
                action="ask",
                text=unique_questions[0],
                mode=self.mode,
                confidence=0.55,
                candidates=tuple(candidates),
                diagnostics=diag,
            )

        # Dispatch concurrent bitvector partition queries for each candidate question.
        numbered_cands = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(candidates))
        bv_regex = rf"[01?]{{{len(candidates)}}}"
        bv_specs: list[tuple[str, int, float, str]] = []
        for q in unique_questions:
            bv_prompt = (
                f"候选目标（共{len(candidates)}个）：\n{numbered_cands}\n\n"
                f"问题：{q}\n"
                f"请依次判断每个候选目标对该问题的回答，输出恰好{len(candidates)}个字符："
                f"1=是，0=否，?=不确定。只输出这{len(candidates)}个字符，不要其他内容。\n{_trigger()}"
            )
            bv_specs.append((bv_prompt, len(candidates), 0.0, bv_regex))

        raw_bvs = await _call_many(generate_fn, generate_many_fn, bv_specs)
        weights = [1.0 / (i + 1.0) ** 0.35 for i in range(len(candidates))]

        scored: list[dict[str, Any]] = []
        best_ig: float | None = None
        for q, raw_bv in zip(unique_questions, raw_bvs):
            bits = parse_bitvector(raw_bv, len(candidates))
            if bits is None:
                continue
            metrics = compute_ig_and_risk(bits, weights, p_other=self.p_other)
            if best_ig is None or metrics["ig"] > best_ig:
                best_ig = metrics["ig"]
            dup_sim = max((_token_jaccard(q, prev) for prev in asked_texts), default=0.0)
            if self.mode == "competitive_self_ig":
                score = (
                    metrics["ig"]
                    - self.lam * metrics["r_opp"]
                    - self.mu * metrics["uncertain_frac"]
                    - self.nu * dup_sim
                )
            else:
                score = metrics["ig"]
            scored.append(
                {
                    "question": q,
                    "bits": "".join(bits),
                    "score": round(score, 6),
                    "ig": round(metrics["ig"], 6),
                    "r_opp": round(metrics["r_opp"], 6),
                    "uncertain_frac": round(metrics["uncertain_frac"], 6),
                    "dup_sim": round(dup_sim, 6),
                }
            )

        diag["question_scores"] = scored

        # Competitive IG exhaustion switch to Guess.
        if (
            self.mode == "competitive_self_ig"
            and best_ig is not None
            and best_ig <= 0.05
            and len(candidates) > 0
            and turn >= 6
        ):
            diag["guess_trigger"] = "low_ig_switch"
            return ObjectDecision(
                action="answer",
                text=candidates[0],
                mode=self.mode,
                confidence=0.65,
                candidates=tuple(candidates),
                top_question_score=round(max(s["score"] for s in scored), 6) if scored else None,
                diagnostics=diag,
            )

        if scored:
            scored.sort(key=lambda item: item["score"], reverse=True)
            best = scored[0]
            return ObjectDecision(
                action="ask",
                text=best["question"],
                mode=self.mode,
                confidence=min(0.95, 0.50 + max(0.0, best["ig"]) * 0.45),
                candidates=tuple(candidates),
                top_question_score=best["score"],
                diagnostics=diag,
            )

        diag["degraded"] = "malformed_bitvectors"
        diag["degraded_reason"] = "malformed_bitvectors"
        return ObjectDecision(
            action="ask",
            text=unique_questions[0],
            mode=self.mode,
            confidence=0.50,
            candidates=tuple(candidates),
            diagnostics=diag,
        )
