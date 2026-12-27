"""Gate4-B1: 96-game unseen real-student 20Q paired benchmark.

Student: frozen champion_v25_final served via OpenAI-compatible vLLM API (default 127.0.0.1:18084/v1).
Referee & Opponents: qwen4-35b-a3b resident QEngine (default 127.0.0.1:18080/v1), strictly Semaphore(2).
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from contextvars import ContextVar
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
import urllib.request

_turn_metrics_var: ContextVar[dict[str, float] | None] = ContextVar("_turn_metrics_var", default=None)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts import prompt_protocol as pp
from harness.object_policy import ObjectPolicy
from experiments.object20.game import Action, Game, PublicState
from experiments.object20.judge import ChatClient, Judge, load_targets, normalize
from experiments.object20.policies import (
    FALLBACK_CANDIDATES,
    FALLBACK_QUESTIONS,
    BeliefEngine,
    Policy,
    normalized,
)

DEFAULT_TRAIN_FACTS = ROOT / "experiments" / "object20" / "object_facts_train.json"
DEFAULT_JSON_OUT = ROOT / "reports" / "gate4_b1_real_student_96.json"
DEFAULT_JSONL_OUT = ROOT / "reports" / "gate4_b1_real_student_96_games.jsonl"

COARSEN_CATEGORY: dict[str, str] = {
    "动物": "动植物",
    "植物": "动植物",
    "食品": "食品",
    "日常用品": "日常用品",
    "家居用品": "日常用品",
    "文教用品": "日常用品",
    "乐器": "文体娱乐",
    "体育项目": "文体娱乐",
    "交通工具": "交通工具",
    "建筑与地标": "建筑与地标",
    "职业": "职业与人物",
    "天体与气象": "自然现象",
}

_STRATEGY_TO_OBJECT_MODE: dict[str, str] = {
    "Entropy-first": "entropy_first",
    "Adaptive-EF": "adaptive_ef",
    "Candidate-first": "candidate_first",
    "Self-IG": "self_ig",
    "Self-IG-Lite": "self_ig_lite",
    "Competitive-Self-IG": "competitive_self_ig",
}

_ALL_STRATEGIES = (
    "Free-Ride",
    "Entropy-first",
    "Adaptive-EF",
    "Entropy-first+CoarseOpen",
    "Candidate-first",
    "Self-IG",
    "Self-IG-Lite",
    "Competitive-Self-IG",
)


def build_official_public_prompt(category: str | None = None, *, include_category_hint: bool = True) -> str:
    base = (
        "20 问猜物。裁判已选定一个目标。双方轮流提一个可用是或否回答的问题（ask），"
        "或直接猜一个名称（answer），共用最多 20 轮。中英文均可。"
    )
    if include_category_hint and category:
        coarse = COARSEN_CATEGORY.get(category, category)
        return f"开局提示：目标属于「{coarse}」。\n{base}"
    return base

UNSEEN_TARGETS: tuple[dict[str, Any], ...] = (
    {
        "name": "剪刀",
        "category": "日常用品",
        "subclass": "手工工具",
        "definition": "由两片交叉刃口组成的常见剪切工具",
        "aliases": [],
        "attributes": {},
    },
    {
        "name": "加湿器",
        "category": "家居用品",
        "subclass": "小型家电",
        "definition": "通过雾化或蒸发水分提高室内空气湿度的电器",
        "aliases": [],
        "attributes": {},
    },
    {
        "name": "考拉",
        "category": "动物",
        "subclass": "哺乳动物",
        "definition": "原产澳大利亚、以桉树叶为食的树栖有袋动物",
        "aliases": ["树袋熊"],
        "attributes": {},
    },
    {
        "name": "煎饼果子",
        "category": "食品",
        "subclass": "街头小吃",
        "definition": "用杂粮面糊摊成薄饼并卷入鸡蛋和薄脆或油条的早餐小吃",
        "aliases": [],
        "attributes": {},
    },
    {
        "name": "手风琴",
        "category": "乐器",
        "subclass": "簧片乐器",
        "definition": "靠拉动风箱使气流驱动自由簧片发声的便携键盘乐器",
        "aliases": [],
        "attributes": {},
    },
    {
        "name": "击剑",
        "category": "体育项目",
        "subclass": "对抗运动",
        "definition": "运动员身穿防护服并持剑在剑道上刺击或劈击得分的运动",
        "aliases": [],
        "attributes": {},
    },
    {
        "name": "自由女神像",
        "category": "建筑与地标",
        "subclass": "雕塑地标",
        "definition": "矗立于美国纽约港自由岛、高举火炬的巨型铜像",
        "aliases": [],
        "attributes": {},
    },
    {
        "name": "兽医",
        "category": "职业",
        "subclass": "医疗职业",
        "definition": "专门为动物诊断、治疗和预防疾病的专业人员",
        "aliases": ["动物医生"],
        "attributes": {},
    },
    {
        "name": "含羞草",
        "category": "植物",
        "subclass": "草本植物",
        "definition": "叶片受到触碰后会迅速合拢下垂的植物",
        "aliases": [],
        "attributes": {},
    },
    {
        "name": "热气球",
        "category": "交通工具",
        "subclass": "航空器",
        "definition": "通过加热球囊内空气产生浮力升空的轻于空气飞行器",
        "aliases": [],
        "attributes": {},
    },
    {
        "name": "极光",
        "category": "天体与气象",
        "subclass": "大气现象",
        "definition": "高纬度夜空中因太阳带电粒子激发高层大气而产生的发光现象",
        "aliases": ["北极光", "南极光"],
        "attributes": {},
    },
    {
        "name": "修正带",
        "category": "文教用品",
        "subclass": "文具",
        "definition": "通过滚轮将白色覆盖带涂在纸面上遮盖错字的文具",
        "aliases": ["涂改带"],
        "attributes": {},
    },
)


def load_unseen_targets(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    targets = payload["targets"] if isinstance(payload, dict) else payload
    if not isinstance(targets, list) or not targets:
        raise ValueError(f"Invalid targets JSON: {path}")
    required = {"name", "category", "attributes", "definition", "subclass", "aliases"}
    for row in targets:
        if not isinstance(row, dict) or not required.issubset(row):
            raise ValueError(f"Target row missing required keys {required}: {row}")
    return targets


def assert_no_train_overlap(
    unseen_targets: tuple[dict[str, Any], ...] | list[dict[str, Any]] = UNSEEN_TARGETS,
    train_path: Path = DEFAULT_TRAIN_FACTS,
) -> list[str]:
    """Assert 0 overlap between unseen target names/aliases and training fact names/aliases."""
    train_targets = load_targets(train_path)
    train_names: set[str] = set()
    for row in train_targets:
        train_names.add(normalize(row["name"]))
        for alias in row.get("aliases", []):
            train_names.add(normalize(alias))

    overlaps: list[str] = []
    for target in unseen_targets:
        for nm in [target["name"], *target.get("aliases", [])]:
            if normalize(nm) in train_names:
                overlaps.append(nm)
    if overlaps:
        raise ValueError(f"Unseen targets overlap with training facts: {overlaps}")
    return [t["name"] for t in unseen_targets]


def format_public_history_for_student(state: PublicState) -> str:
    """Format strictly PublicState history using harness/solvers.py conventions."""
    if type(state) is not PublicState:
        raise TypeError("Student policy accepts only PublicState")
    parts = [f"20Q猜物游戏：共20回合，当前剩余{state.remaining}回合。根据公开问答历史推理目标。"]
    history_lines: list[str] = []
    for ev in state.history:
        if ev.action.kind in ("ask", "answer") and ev.action.text:
            actor = "我方" if ev.team == state.active else "对方"
            history_lines.append(f"{actor} {ev.action.kind}: {ev.action.text} -> {ev.verdict}")
    if history_lines:
        parts.append("公开问答历史：\n" + "\n".join(history_lines))
    return "\n\n".join(parts)


def clean_student_output(text: str, mode: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    # Strip trailing stop artifacts or multiple lines; keep first substantive line.
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if not lines:
        return ""
    line = lines[0]
    line = re.sub(r"^(?:答案|回答|问题|猜测)[:：]\s*", "", line).strip()
    line = re.sub(r"^\s*\d+[.、)）]\s*", "", line).strip()
    if mode == "guess":
        # Strip surrounding quotes and split on list delimiters if model outputs multiple.
        line = re.split(r"[、,，;；/]", line)[0].strip()
        line = line.strip("「」『』“”\"'。！!？?")
    else:
        line = line.strip("「」『』“”\"'")
        if line and not line.endswith(("？", "?")):
            line += "？"
    return line.strip()


_COARSE_BRANCH_KEYWORDS: dict[str, tuple[str, ...]] = {
    "living": ("生物", "生命", "活着", "活物", "活体"),
    "animal": ("动物",),
    "plant": ("植物",),
    "man_made": ("人造",),
    "food": ("吃", "食", "饮"),
    "electric": ("通电", "电", "电池"),
    "nature": ("自然现象", "自然景物", "气象", "天体"),
    "sport": ("体育", "运动", "人类活动"),
}


def _matches_branch(text: str, branch: str) -> bool:
    if any(kw in text for kw in _COARSE_BRANCH_KEYWORDS[branch]):
        return True
    if branch == "living":
        return bool(re.search(r"活(?!动)", text))
    return False


def _branch_status(state: PublicState, branch: str) -> tuple[bool, str | None]:
    """Return (was_asked, verdict) for an ontological branch from PublicState history."""
    asked = False
    verdict: str | None = None
    for ev in state.history:
        if ev.action.kind != "ask" or not ev.action.text:
            continue
        if _matches_branch(ev.action.text, branch):
            asked = True
            if ev.verdict == "yes":
                return True, "yes"
            if ev.verdict == "no" and verdict is None:
                verdict = "no"
    return asked, verdict


def choose_coarse_opening_question(state: PublicState) -> str | None:
    """Universal Zero-RAG 3-step coarse binary opening splitter (turn <= 6).

    Inspects only PublicState history from both players. Returns None once the
    coarse splits are covered or turn > 6 so the trained student takes over.
    """
    if type(state) is not PublicState:
        raise TypeError("choose_coarse_opening_question accepts only PublicState")
    if state.finished or state.turn > 6:
        return None

    asked_norm = {normalized(ev.action.text) for ev in state.history if ev.action.kind == "ask"}
    living_asked, living = _branch_status(state, "living")
    animal_asked, animal = _branch_status(state, "animal")
    plant_asked, plant = _branch_status(state, "plant")
    man_made_asked, man_made = _branch_status(state, "man_made")
    food_asked, food = _branch_status(state, "food")
    electric_asked, _ = _branch_status(state, "electric")
    nature_asked, nature = _branch_status(state, "nature")
    sport_asked, _ = _branch_status(state, "sport")

    def _emit(q: str) -> str | None:
        return None if normalized(q) in asked_norm else q

    # Infer coarse root if opponent already established an unambiguous branch.
    effective_living = living
    if effective_living is None:
        if animal == "yes" or plant == "yes":
            effective_living = "yes"
        elif man_made == "yes":
            effective_living = "no"
        elif not living_asked:
            return _emit("它是有生命的生物吗？")
        else:
            return None

    if effective_living == "yes":
        if not animal_asked:
            return _emit("它是动物吗？")
        if animal == "no" and not plant_asked:
            return _emit("它是植物吗？")
        return None

    # effective_living == "no"
    if not man_made_asked:
        return _emit("它是人造物品吗？")
    if man_made == "yes":
        if not food_asked:
            return _emit("它是可以吃的食物或饮品吗？")
        if food == "no" and not electric_asked:
            return _emit("它通常需要通电或使用电池吗？")
        return None
    if man_made == "no":
        if not nature_asked:
            return _emit("它是一种自然现象或自然景物吗？")
        if nature == "no" and not sport_asked:
            return _emit("它是一种体育运动或人类活动吗？")
        return None
    return None


def should_guess(strategy: str, state: PublicState) -> bool:
    if type(state) is not PublicState:
        raise TypeError("should_guess accepts only PublicState")
    remaining = state.remaining
    turn = state.turn
    yes_count = sum(1 for ev in state.history if ev.action.kind == "ask" and ev.verdict == "yes")
    last = state.history[-1] if state.history else None
    last_opp_yes = bool(last and last.team != state.active and last.action.kind == "ask" and last.verdict == "yes")
    if strategy == "Entropy-first+CoarseOpen":
        if choose_coarse_opening_question(state) is not None:
            return False
        return remaining <= 6 or yes_count >= 4
    if strategy == "Entropy-first":
        return remaining <= 2 or yes_count >= 4 or (remaining <= 4 and yes_count >= 3)
    if strategy == "Free-Ride":
        return remaining <= 6 or yes_count >= 3 or (turn >= 4 and last_opp_yes)
    raise ValueError(f"Unknown student strategy: {strategy}")


class StudentVllmPolicy:
    """Real student policy querying frozen champion_v25_final over vLLM /v1/completions."""

    def __init__(
        self,
        strategy: str,
        endpoint: str = "http://127.0.0.1:18084/v1",
        model: str | None = None,
        transport=None,
        max_concurrency: int = 8,
        include_category_hint: bool = True,
        turn_budget_s: float = 2.5,
    ):
        if strategy not in _ALL_STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}")
        self.strategy = strategy
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.transport = transport or self._http_completion
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.include_category_hint = include_category_hint
        self.turn_budget_s = float(turn_budget_s)
        self.stats: Counter[str] = Counter()
        self.latencies: list[float] = []
        self.queue_latencies_ms: list[float] = []
        self.model_latencies_ms: list[float] = []
        self.last_candidates: tuple[str, ...] = ()
        self.last_diagnostics: dict[str, Any] = {}
        self.last_turn_metrics: dict[str, float] = {}
        self.object_policy: ObjectPolicy | None = (
            ObjectPolicy(mode=_STRATEGY_TO_OBJECT_MODE[strategy])
            if strategy in _STRATEGY_TO_OBJECT_MODE
            else None
        )

    def resolve_model(self) -> str:
        if self.model:
            return self.model
        req = urllib.request.Request(f"{self.endpoint}/models")
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.load(resp)
        models = payload.get("data") or []
        if not models:
            raise RuntimeError(f"No models reported by {self.endpoint}/models")
        self.model = models[0]["id"]
        return self.model

    async def _http_completion(self, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.endpoint}/completions"

        def request():
            req = urllib.request.Request(
                url,
                json.dumps(body, ensure_ascii=False).encode("utf-8"),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=45) as response:
                return json.load(response)

        return await asyncio.to_thread(request)

    def _build_prompt(self, state: PublicState, mode: str, excluded_note: str = "") -> str:
        context = format_public_history_for_student(state)
        if excluded_note:
            context = f"{context}\n\n{excluded_note}"
        if mode == "ask":
            return f"{pp.PREFIXES['object_ask']}\n{context}\n请提出一个能高效缩小范围的是/否问题。\n{pp.ANSWER_TRIGGER}"
        return (
            f"{pp.PREFIXES['object_guess']}\n{context}\n"
            "不进行提问。输出最可能的目标名称，只输出名称。\n"
            f"{pp.ANSWER_TRIGGER}"
        )

    async def _generate_once(
        self,
        prompt: str,
        max_tokens: int = 48,
        temperature: float = 0.0,
        regex: str | None = None,
    ) -> str:
        model_id = self.model or self.resolve_model()
        body: dict[str, Any] = {
            "model": model_id,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if regex is not None:
            body["structured_outputs"] = {"regex": regex}
        else:
            body["stop"] = ["\n\n", "<|im_end|>", "<|endoftext|>"]
        queued_at = time.monotonic()
        async with self.semaphore:
            acquired = time.monotonic()
            queue_ms = (acquired - queued_at) * 1000.0
            self.stats["requests"] += 1
            try:
                res = await self.transport(body)
                return res["choices"][0]["text"]
            finally:
                model_s = time.monotonic() - acquired
                model_ms = model_s * 1000.0
                self.latencies.append(model_s)
                self.queue_latencies_ms.append(queue_ms)
                self.model_latencies_ms.append(model_ms)
                tm = _turn_metrics_var.get()
                if tm is not None:
                    tm["queue_ms"] += queue_ms
                    tm["model_ms"] += model_ms

    async def _generate_many(
        self,
        specs: list[tuple[str, int, float] | tuple[str, int, float, str | None]],
    ) -> list[str | None]:
        async def _safe(spec: tuple[str, int, float] | tuple[str, int, float, str | None]) -> str | None:
            p, mt, t = spec[0], spec[1], spec[2]
            rx = spec[3] if len(spec) >= 4 else None
            try:
                return await self._generate_once(p, max_tokens=mt, temperature=t, regex=rx)
            except Exception:
                return None

        return list(await asyncio.gather(*[_safe(spec) for spec in specs]))

    _generate_many.accepts_regex = True  # type: ignore[attr-defined]

    async def act(
        self,
        state: PublicState,
        public_prompt: str | None = None,
        *,
        game_id: str | None = None,
    ) -> Action:
        if type(state) is not PublicState:
            raise TypeError("Student policy accepts only PublicState")
        if state.finished:
            raise ValueError("Terminal game")

        effective_prompt = state.prompt if public_prompt is None else public_prompt
        turn_started = time.monotonic()
        turn_metrics = {"queue_ms": 0.0, "model_ms": 0.0}
        token = _turn_metrics_var.set(turn_metrics)

        self.last_candidates = ()
        self.last_diagnostics = {}
        self.last_turn_metrics = {}

        try:
            if self.object_policy is not None:
                events = [
                    {
                        "turn": ev.turn,
                        "team": ev.team,
                        "action": ev.action.kind,
                        "text": ev.action.text,
                        "verdict": ev.verdict,
                    }
                    for ev in state.history
                ]
                pub_state: dict[str, Any] = {
                    "prompt": effective_prompt,
                    "active": state.active,
                    "turn": state.turn,
                    "remaining": state.remaining,
                    "events": events,
                }
                if game_id is not None:
                    pub_state["game_id"] = game_id

                async def _gen(prompt: str, max_tokens: int, temperature: float = 0.0) -> str | None:
                    try:
                        return await self._generate_once(prompt, max_tokens=max_tokens, temperature=temperature)
                    except Exception:
                        return None

                deadline = time.monotonic() + self.turn_budget_s
                outer_timeout = max(self.turn_budget_s + 2.0, 5.0)
                try:
                    decision = await asyncio.wait_for(
                        self.object_policy.decide(pub_state, _gen, self._generate_many, deadline=deadline),
                        timeout=outer_timeout,
                    )
                except Exception:
                    wrong = {normalized(t.action.text) for t in state.history if t.action.kind == "answer" and t.verdict == "wrong"}
                    asked = {normalized(t.action.text) for t in state.history if t.action.kind == "ask"}
                    self.stats["ask_fallback"] += 1
                    self.last_diagnostics = {
                        "fallback_used": True,
                        "degraded": "outer_timeout_or_error",
                        "degraded_reason": "outer_timeout_or_error",
                        "degraded_to_candidate_first": True,
                    }
                    fb_q = next((q for q in FALLBACK_QUESTIONS if normalized(q) not in asked), f"它通常出现在第{state.turn}类常见生活场景中吗？")
                    _ = wrong
                    return Action("ask", fb_q)

                self.last_candidates = decision.candidates
                self.last_diagnostics = dict(decision.diagnostics)
                if decision.diagnostics.get("fallback_used"):
                    self.stats[f"{'guess' if decision.action == 'answer' else 'ask'}_fallback"] += 1
                else:
                    self.stats[f"{'guess' if decision.action == 'answer' else 'ask'}_ok"] += 1
                attempts = int(decision.diagnostics.get("attempts") or 1)
                if attempts > 1:
                    self.stats[f"{'guess' if decision.action == 'answer' else 'ask'}_retry"] += attempts - 1
                return Action(decision.action, decision.text)

            mode = "guess" if should_guess(self.strategy, state) else "ask"
            wrong = {normalized(t.action.text) for t in state.history if t.action.kind == "answer" and t.verdict == "wrong"}
            asked = {normalized(t.action.text) for t in state.history if t.action.kind == "ask"}
            if mode == "ask" and self.strategy == "Entropy-first+CoarseOpen":
                coarse_q = choose_coarse_opening_question(state)
                if coarse_q is not None and normalized(coarse_q) not in asked:
                    self.stats["coarse_open_used"] += 1
                    return Action("ask", coarse_q)
            excluded_set = wrong if mode == "guess" else asked

            for attempt in range(2):
                note = ""
                if attempt > 0 and excluded_set:
                    label = "已排除的错误猜测" if mode == "guess" else "已提问过的问题"
                    note = f"{label}（禁止重复）：{'、'.join(sorted(excluded_set))}"
                prompt = self._build_prompt(state, mode, excluded_note=note)
                if effective_prompt:
                    prompt = f"{effective_prompt}\n{prompt}"
                raw = await self._generate_once(prompt, max_tokens=48)
                cleaned = clean_student_output(raw, mode)
                if cleaned and normalized(cleaned) not in excluded_set:
                    self.stats[f"{mode}_ok"] += 1
                    return Action("answer" if mode == "guess" else "ask", cleaned)
                self.stats[f"{mode}_retry"] += 1

            # Deterministic zero-leakage fallback to guarantee no repeats and no empty actions.
            self.stats[f"{mode}_fallback"] += 1
            if mode == "guess":
                for cand in FALLBACK_CANDIDATES:
                    if normalized(cand) not in wrong:
                        return Action("answer", cand)
                idx = 1
                while normalized(f"未知物体{idx}") in wrong:
                    idx += 1
                return Action("answer", f"未知物体{idx}")

            for q in FALLBACK_QUESTIONS:
                if normalized(q) not in asked:
                    return Action("ask", q)
            return Action("ask", f"它通常出现在第{state.turn}类常见生活场景中吗？")
        finally:
            turn_wall_ms = (time.monotonic() - turn_started) * 1000.0
            turn_metrics["turn_wall_ms"] = turn_wall_ms
            self.last_turn_metrics = {k: round(v, 3) for k, v in turn_metrics.items()}
            self.last_diagnostics.setdefault("queue_ms", self.last_turn_metrics["queue_ms"])
            self.last_diagnostics.setdefault("model_ms", self.last_turn_metrics["model_ms"])
            self.last_diagnostics.setdefault("turn_wall_ms", self.last_turn_metrics["turn_wall_ms"])
            _turn_metrics_var.reset(token)


def build_schedule(
    targets: tuple[dict[str, Any], ...] = UNSEEN_TARGETS,
    strategies: tuple[str, ...] = ("Free-Ride", "Entropy-first"),
    opponents: tuple[str, ...] = ("asker", "guesser"),
    seats: tuple[str, ...] = ("A", "B"),
    *,
    interleave: bool = True,
) -> list[dict[str, Any]]:
    games: list[dict[str, Any]] = []
    if interleave:
        for target in targets:
            for opponent in opponents:
                for first in seats:
                    seat = "first" if first == "A" else "second"
                    for strategy in strategies:
                        games.append(
                            {
                                "game_id": f"{target['name']}__{strategy}__{opponent}__{seat}",
                                "target_name": target["name"],
                                "category": target["category"],
                                "strategy": strategy,
                                "opponent": opponent,
                                "first": first,
                                "seat": seat,
                            }
                        )
    else:
        for target in targets:
            for strategy in strategies:
                for opponent in opponents:
                    for first in seats:
                        seat = "first" if first == "A" else "second"
                        games.append(
                            {
                                "game_id": f"{target['name']}__{strategy}__{opponent}__{seat}",
                                "target_name": target["name"],
                                "category": target["category"],
                                "strategy": strategy,
                                "opponent": opponent,
                                "first": first,
                                "seat": seat,
                            }
                        )
    return games


async def play_student_game(
    spec: dict[str, Any],
    private_target: dict[str, Any],
    judge: Judge,
    student: StudentVllmPolicy,
    opponent_engine: BeliefEngine,
) -> dict[str, Any]:
    """Run one 20Q game: Team A = frozen student, Team B = Qwen4 opponent."""
    public_prompt = build_official_public_prompt(
        private_target.get("category"),
        include_category_hint=getattr(student, "include_category_hint", True),
    )
    # Zero-leakage check: no private fields may ever enter PublicState.prompt.
    for private_key in ("subclass", "definition"):
        pval = private_target.get(private_key)
        if pval and str(pval) in public_prompt:
            raise ValueError(f"Private field {private_key!r} leaked into public_prompt")
    for alias in private_target.get("aliases", []):
        if alias and str(alias) in public_prompt:
            raise ValueError(f"Private alias {alias!r} leaked into public_prompt")

    game = Game(spec["first"], prompt=public_prompt)
    opponent = Policy(spec["opponent"], opponent_engine)
    target_names_norm = {normalize(private_target["name"])} | {
        normalize(a) for a in private_target.get("aliases", [])
    }
    transcript: list[dict[str, Any]] = []
    wrong_guesses_by_student: set[str] = set()
    asked_by_student: set[str] = set()
    repeat_guess_count = 0
    repeat_question_count = 0
    student_ask_count = 0
    student_guess_count = 0
    first_guess_turn: int | None = None
    first_turn_question: str | None = None
    first_top8_turn: int | None = None
    ever_in_top8 = False
    ever_in_top8_pre_guess = False
    leakage_errors = 0
    turn_latencies: list[float] = []
    turn_queue_ms: list[float] = []
    turn_model_ms: list[float] = []
    turn_wall_ms: list[float] = []
    stage_candidate_ms: list[float] = []
    stage_question_gen_ms: list[float] = []
    stage_partition_ms: list[float] = []
    degraded_turns = 0
    turn_degraded_reasons: list[str] = []
    degraded_reason_counts: Counter[str] = Counter()
    student_turns = 0

    while not game.state.finished:
        team = game.state.active
        prev_len = len(game.state.history)
        if team == "A":
            t0 = time.monotonic()
            action = await student.act(game.state, game_id=spec["game_id"])
            wall_s = time.monotonic() - t0
            turn_latencies.append(wall_s)
            student_turns += 1
            tm = getattr(student, "last_turn_metrics", {}) or {}
            diag = getattr(student, "last_diagnostics", {}) or {}
            turn_queue_ms.append(float(tm.get("queue_ms", 0.0)))
            turn_model_ms.append(float(tm.get("model_ms", 0.0)))
            turn_wall_ms.append(float(tm.get("turn_wall_ms", wall_s * 1000.0)))
            if "candidate_ms" in diag:
                stage_candidate_ms.append(float(diag["candidate_ms"]))
            if "question_gen_ms" in diag:
                stage_question_gen_ms.append(float(diag["question_gen_ms"]))
            if "partition_ms" in diag:
                stage_partition_ms.append(float(diag["partition_ms"]))
            if diag.get("degraded_to_candidate_first"):
                degraded_turns += 1
            reason = str(diag.get("degraded_reason") or "none")
            turn_degraded_reasons.append(reason)
            degraded_reason_counts[reason] += 1

            # Offline judge-side Top-8 candidate coverage tracking.
            cands = getattr(student, "last_candidates", ())[:8]
            in_top8_now = bool(cands and any(normalize(c) in target_names_norm for c in cands))
            if in_top8_now:
                ever_in_top8 = True
                if first_top8_turn is None:
                    first_top8_turn = game.state.turn
                if action.kind == "ask" and first_guess_turn is None:
                    ever_in_top8_pre_guess = True
            if action.kind == "ask":
                student_ask_count += 1
                if game.state.turn == 1 and first_turn_question is None:
                    first_turn_question = normalized(action.text)
                if normalized(action.text) in asked_by_student:
                    repeat_question_count += 1
                asked_by_student.add(normalized(action.text))
            elif action.kind == "answer":
                student_guess_count += 1
                if first_guess_turn is None:
                    first_guess_turn = game.state.turn
                if normalized(action.text) in wrong_guesses_by_student:
                    repeat_guess_count += 1
        else:
            action = await opponent.act(game.state)

        # Zero-leakage assertion on public history visibility (never leaks target definition/aliases unless legitimately guessed).
        if private_target["definition"] and private_target["definition"] in action.text:
            leakage_errors += 1

        verdict = await judge.evaluate(private_target, action)
        if verdict.invalid_reason:
            return {
                **spec,
                "valid": False,
                "invalid_reason": verdict.invalid_reason,
                "leakage_errors": leakage_errors,
                "transcript": transcript,
            }
        next_state = game.step(action, verdict)
        ev = next_state.history[prev_len]
        if team == "A" and ev.action.kind == "answer" and ev.verdict == "wrong":
            wrong_guesses_by_student.add(normalized(ev.action.text))
        transcript.append(
            {
                "turn": ev.turn,
                "team": ev.team,
                "actor": "student" if ev.team == "A" else "opponent",
                "action": ev.action.kind,
                "text": ev.action.text,
                "verdict": ev.verdict,
            }
        )

    self_score, opp_score = game.state.scores
    net_score = self_score - opp_score
    opp_win_after_our_ask = False
    if len(transcript) >= 2:
        last_ev, prev_ev = transcript[-1], transcript[-2]
        if (
            last_ev["actor"] == "opponent"
            and last_ev["verdict"] == "correct"
            and prev_ev["actor"] == "student"
            and prev_ev["action"] == "ask"
        ):
            opp_win_after_our_ask = True

    outcome = "unresolved" if game.state.unresolved else ("win" if self_score > opp_score else "loss")
    # Scoring sanity check
    expected_ok = (
        (outcome == "win" and (self_score, opp_score) == (25, 0))
        or (outcome == "loss" and (self_score, opp_score) == (0, 25))
        or (outcome == "unresolved" and (self_score, opp_score) == (-5, -5))
    )
    return {
        **spec,
        "valid": True,
        "scoring_error": not expected_ok,
        "leakage_errors": leakage_errors,
        "outcome": outcome,
        "scores": [self_score, opp_score],
        "self_score": self_score,
        "opp_score": opp_score,
        "net_score": net_score,
        "turns": len(transcript),
        "first_guess_turn": first_guess_turn,
        "first_turn_question": first_turn_question,
        "student_ask_count": student_ask_count,
        "repeat_question_count": repeat_question_count,
        "student_guess_count": student_guess_count,
        "repeat_guess_count": repeat_guess_count,
        "yes_count": sum(1 for ev in transcript if ev["actor"] == "student" and ev["verdict"] == "yes"),
        "no_count": sum(1 for ev in transcript if ev["actor"] == "student" and ev["verdict"] == "no"),
        "inappropriate_count": sum(1 for ev in transcript if ev["actor"] == "student" and ev["verdict"] == "inappropriate"),
        "ever_in_top8": ever_in_top8,
        "ever_in_top8_pre_guess": ever_in_top8_pre_guess,
        "first_top8_turn": first_top8_turn,
        "student_turns": student_turns,
        "degraded_turns": degraded_turns,
        "degraded_reasons": turn_degraded_reasons,
        "degraded_reason_counts": dict(degraded_reason_counts),
        "turn_queue_ms": [round(x, 3) for x in turn_queue_ms],
        "turn_model_ms": [round(x, 3) for x in turn_model_ms],
        "turn_wall_ms": [round(x, 3) for x in turn_wall_ms],
        "stage_candidate_ms": [round(x, 3) for x in stage_candidate_ms],
        "stage_question_gen_ms": [round(x, 3) for x in stage_question_gen_ms],
        "stage_partition_ms": [round(x, 3) for x in stage_partition_ms],
        "avg_student_turn_latency_s": round(sum(turn_latencies) / len(turn_latencies), 3) if turn_latencies else 0.0,
        "opp_win_immediately_after_our_ask": opp_win_after_our_ask,
        "transcript": transcript,
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    d = k - f
    return xs[f] + (xs[c] - xs[f]) * d


def _clustered_bootstrap_ci(
    pairs_by_target: dict[str, list[float]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    targets = sorted(pairs_by_target.keys())
    all_deltas = [d for t in targets for d in pairs_by_target[t]]
    if not all_deltas:
        return {
            "clusters": 0,
            "pairs": 0,
            "mean_net_delta": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "n_boot": n_boot,
            "seed": seed,
            "a_better": 0,
            "b_better": 0,
            "ties": 0,
        }
    rng = random.Random(seed)
    boot_means: list[float] = []
    k = len(targets)
    for _ in range(n_boot):
        sample_vals: list[float] = []
        for _ in range(k):
            t = targets[rng.randrange(k)]
            sample_vals.extend(pairs_by_target[t])
        boot_means.append(sum(sample_vals) / len(sample_vals))
    return {
        "clusters": k,
        "pairs": len(all_deltas),
        "mean_net_delta": round(sum(all_deltas) / len(all_deltas), 3),
        "ci95_low": round(_percentile(boot_means, 2.5), 3),
        "ci95_high": round(_percentile(boot_means, 97.5), 3),
        "n_boot": n_boot,
        "seed": seed,
        "a_better": sum(1 for d in all_deltas if d > 0),
        "b_better": sum(1 for d in all_deltas if d < 0),
        "ties": sum(1 for d in all_deltas if d == 0),
    }


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"games": 0}
    fg = [r["first_guess_turn"] for r in rows if r["first_guess_turn"] is not None]
    ft8 = [r["first_top8_turn"] for r in rows if r.get("first_top8_turn") is not None]
    total_guesses = sum(r["student_guess_count"] for r in rows)
    total_repeats = sum(r["repeat_guess_count"] for r in rows)
    total_asks = sum(r.get("student_ask_count", 0) for r in rows)
    total_q_repeats = sum(r.get("repeat_question_count", 0) for r in rows)
    first_seat_rows = [r for r in rows if r.get("seat") == "first" and r.get("first_turn_question")]
    unique_first_q = len({r["first_turn_question"] for r in first_seat_rows})

    all_queue_ms = [v for r in rows for v in r.get("turn_queue_ms", ())]
    all_model_ms = [v for r in rows for v in r.get("turn_model_ms", ())]
    all_wall_ms = [v for r in rows for v in r.get("turn_wall_ms", ())]
    all_cand_ms = [v for r in rows for v in r.get("stage_candidate_ms", ())]
    all_qgen_ms = [v for r in rows for v in r.get("stage_question_gen_ms", ())]
    all_part_ms = [v for r in rows for v in r.get("stage_partition_ms", ())]
    total_student_turns = sum(int(r.get("student_turns", 0)) for r in rows)
    total_degraded_turns = sum(int(r.get("degraded_turns", 0)) for r in rows)
    reason_counts: Counter[str] = Counter()
    for r in rows:
        rc = r.get("degraded_reason_counts")
        if isinstance(rc, dict):
            for k, v in rc.items():
                reason_counts[str(k)] += int(v)
        elif isinstance(r.get("degraded_reasons"), list):
            for k in r["degraded_reasons"]:
                reason_counts[str(k)] += 1

    return {
        "games": n,
        "mean_net_score": round(sum(r["net_score"] for r in rows) / n, 3),
        "mean_self_score": round(sum(r["self_score"] for r in rows) / n, 3),
        "mean_opp_score": round(sum(r["opp_score"] for r in rows) / n, 3),
        "win_rate": round(sum(1 for r in rows if r["outcome"] == "win") / n, 4),
        "loss_rate": round(sum(1 for r in rows if r["outcome"] == "loss") / n, 4),
        "unresolved_rate": round(sum(1 for r in rows if r["outcome"] == "unresolved") / n, 4),
        "loss_with_zero_guesses": sum(
            1 for r in rows if r["outcome"] == "loss" and int(r.get("student_guess_count", 0)) == 0
        ),
        "avg_turns": round(sum(r["turns"] for r in rows) / n, 2),
        "avg_first_guess_turn": round(sum(fg) / len(fg), 2) if fg else None,
        "repeat_guess_rate": round(total_repeats / total_guesses, 4) if total_guesses else 0.0,
        "repeat_question_rate": round(total_q_repeats / total_asks, 4) if total_asks else 0.0,
        "yes_count": sum(r.get("yes_count", 0) for r in rows),
        "no_count": sum(r.get("no_count", 0) for r in rows),
        "inappropriate_count": sum(r.get("inappropriate_count", 0) for r in rows),
        "first_turn_question_diversity": round(unique_first_q / len(first_seat_rows), 4) if first_seat_rows else 0.0,
        "top8_coverage_rate": round(sum(1 for r in rows if r.get("ever_in_top8")) / n, 4),
        "pre_guess_top8_coverage_rate": round(sum(1 for r in rows if r.get("ever_in_top8_pre_guess")) / n, 4),
        "avg_first_top8_turn": round(sum(ft8) / len(ft8), 2) if ft8 else None,
        "avg_turn_latency_s": round(sum(r.get("avg_student_turn_latency_s", 0.0) for r in rows) / n, 3),
        "avg_queue_ms": round(sum(all_queue_ms) / len(all_queue_ms), 2) if all_queue_ms else 0.0,
        "avg_model_ms": round(sum(all_model_ms) / len(all_model_ms), 2) if all_model_ms else 0.0,
        "avg_turn_wall_ms": round(sum(all_wall_ms) / len(all_wall_ms), 2) if all_wall_ms else 0.0,
        "p95_turn_wall_ms": round(_percentile(all_wall_ms, 95.0), 2) if all_wall_ms else 0.0,
        "avg_candidate_ms": round(sum(all_cand_ms) / len(all_cand_ms), 2) if all_cand_ms else 0.0,
        "avg_question_gen_ms": round(sum(all_qgen_ms) / len(all_qgen_ms), 2) if all_qgen_ms else 0.0,
        "avg_partition_ms": round(sum(all_part_ms) / len(all_part_ms), 2) if all_part_ms else 0.0,
        "degraded_rate": round(total_degraded_turns / total_student_turns, 4) if total_student_turns else 0.0,
        "degraded_reason_counts": dict(reason_counts),
        "opp_win_immediately_after_our_ask_rate": round(
            sum(1 for r in rows if r["opp_win_immediately_after_our_ask"]) / n, 4
        ),
    }


async def run_benchmark(
    student_endpoint: str,
    qengine_endpoint: str,
    out_json: Path,
    out_jsonl: Path,
    strategies: tuple[str, ...] = ("Free-Ride", "Entropy-first"),
    game_concurrency: int = 4,
    student_concurrency: int = 8,
    turn_budget_s: float = 2.5,
    interleave: bool = True,
    limit: int | None = None,
    targets_json: Path | None = None,
    include_category_hint: bool = True,
) -> dict[str, Any]:
    targets = tuple(load_unseen_targets(targets_json)) if targets_json is not None else UNSEEN_TARGETS
    target_names = assert_no_train_overlap(targets, DEFAULT_TRAIN_FACTS)
    target_map = {t["name"]: t for t in targets}
    schedule = build_schedule(targets, strategies=strategies, interleave=interleave)
    if limit is not None:
        schedule = schedule[:limit]

    qclient = ChatClient(endpoint=qengine_endpoint)
    judge = Judge(qclient)
    opp_engine = BeliefEngine(qclient.complete)
    students = {
        strat: StudentVllmPolicy(
            strat,
            endpoint=student_endpoint,
            max_concurrency=student_concurrency,
            include_category_hint=include_category_hint,
            turn_budget_s=turn_budget_s,
        )
        for strat in strategies
    }
    student_model = students[strategies[0]].resolve_model()
    for strat in strategies[1:]:
        students[strat].model = student_model

    gate = asyncio.Semaphore(game_concurrency)
    started = time.monotonic()

    async def _run_one(spec: dict[str, Any]) -> dict[str, Any]:
        async with gate:
            return await play_student_game(
                spec,
                target_map[spec["target_name"]],
                judge,
                students[spec["strategy"]],
                opp_engine,
            )

    rows = await asyncio.gather(*[_run_one(spec) for spec in schedule])
    elapsed = round(time.monotonic() - started, 2)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    valid_rows = [r for r in rows if r["valid"]]
    scoring_errors = sum(1 for r in valid_rows if r["scoring_error"])
    leakage_errors = sum(r["leakage_errors"] for r in rows)

    by_strategy: dict[str, Any] = {}
    by_strategy_opp: dict[str, dict[str, Any]] = {}
    by_strategy_seat: dict[str, dict[str, Any]] = {}
    for strat in strategies:
        srows = [r for r in valid_rows if r["strategy"] == strat]
        by_strategy[strat] = _summarize_group(srows)
        by_strategy_opp[strat] = {
            opp: _summarize_group([r for r in srows if r["opponent"] == opp])
            for opp in ("asker", "guesser")
        }
        by_strategy_seat[strat] = {
            seat: _summarize_group([r for r in srows if r["seat"] == seat])
            for seat in ("first", "second")
        }

    # Paired deltas: Free-Ride - Entropy-first (legacy) + clustered 95% bootstrap CIs
    def _paired_ci(strat_a: str, strat_b: str) -> dict[str, Any]:
        a_map = {(r["target_name"], r["opponent"], r["seat"]): r for r in valid_rows if r["strategy"] == strat_a}
        b_map = {(r["target_name"], r["opponent"], r["seat"]): r for r in valid_rows if r["strategy"] == strat_b}
        by_target: dict[str, list[float]] = defaultdict(list)
        for k in sorted(set(a_map) & set(b_map)):
            by_target[k[0]].append(float(a_map[k]["net_score"] - b_map[k]["net_score"]))
        return _clustered_bootstrap_ci(by_target, n_boot=2000, seed=42)

    fr_map = {(r["target_name"], r["opponent"], r["seat"]): r for r in valid_rows if r["strategy"] == "Free-Ride"}
    ef_map = {(r["target_name"], r["opponent"], r["seat"]): r for r in valid_rows if r["strategy"] == "Entropy-first"}
    paired_keys = sorted(set(fr_map) & set(ef_map))
    paired_deltas = [fr_map[k]["net_score"] - ef_map[k]["net_score"] for k in paired_keys]

    paired_deltas_ci: dict[str, Any] = {}
    for a, b in (
        ("Self-IG-Lite", "Candidate-first"),
        ("Candidate-first", "Entropy-first"),
        ("Self-IG-Lite", "Entropy-first"),
    ):
        if a in strategies and b in strategies:
            paired_deltas_ci[f"{a} - {b}"] = _paired_ci(a, b)

    # Pick 3 sample replays (preferring student wins).
    wins = [r for r in valid_rows if r["outcome"] == "win"]
    sample_source = wins + [r for r in valid_rows if r["outcome"] != "win"]
    sample_replays = [
        {
            "game_id": r["game_id"],
            "strategy": r["strategy"],
            "opponent": r["opponent"],
            "seat": r["seat"],
            "target_name": r["target_name"],
            "outcome": r["outcome"],
            "scores": r["scores"],
            "turns": r["turns"],
            "transcript": r["transcript"],
        }
        for r in sample_source[:3]
    ]

    report = {
        "benchmark": "gate4_b1_real_student_96",
        "elapsed_s": elapsed,
        "student_model": student_model,
        "student_endpoint": student_endpoint,
        "qengine_endpoint": qengine_endpoint,
        "unseen_targets": target_names,
        "train_overlap_count": 0,
        "total_games": len(rows),
        "valid_games": len(valid_rows),
        "scoring_errors": scoring_errors,
        "leakage_errors": leakage_errors,
        "max_qengine_concurrency": qclient.max_active,
        "student_concurrency": student_concurrency,
        "turn_budget_s": turn_budget_s,
        "interleave": interleave,
        "summary": by_strategy,
        "by_opponent": by_strategy_opp,
        "by_seat": by_strategy_seat,
        "paired_deltas_clustered_bootstrap_ci95": paired_deltas_ci,
        "paired_delta_free_ride_minus_entropy": {
            "pairs": len(paired_deltas),
            "mean_net_delta": round(sum(paired_deltas) / len(paired_deltas), 3) if paired_deltas else 0.0,
            "free_ride_better": sum(1 for d in paired_deltas if d > 0),
            "entropy_first_better": sum(1 for d in paired_deltas if d < 0),
            "ties": sum(1 for d in paired_deltas if d == 0),
        },
        "student_stats": {
            strat: {
                "counts": dict(pol.stats),
                "avg_latency_s": round(sum(pol.latencies) / len(pol.latencies), 3) if pol.latencies else 0.0,
            }
            for strat, pol in students.items()
        },
        "qengine_stats": {
            "client_counts": dict(qclient.stats),
            "judge_counts": dict(judge.stats),
            "belief_cache_hits": opp_engine.cache_hits,
            "avg_judge_latency_s": round(
                sum(qclient.latencies["judge"]) / len(qclient.latencies["judge"]), 3
            ) if qclient.latencies["judge"] else 0.0,
            "avg_player_latency_s": round(
                sum(qclient.latencies["player"]) / len(qclient.latencies["player"]), 3
            ) if qclient.latencies["player"] else 0.0,
        },
        "sample_replays": sample_replays,
    }
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-endpoint", default="http://127.0.0.1:18084/v1")
    parser.add_argument("--qengine-endpoint", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--out-jsonl", type=Path, default=DEFAULT_JSONL_OUT)
    parser.add_argument("--strategies", default="Free-Ride,Entropy-first")
    parser.add_argument("--game-concurrency", type=int, default=4)
    parser.add_argument("--student-concurrency", type=int, default=8)
    parser.add_argument("--turn-budget-s", type=float, default=2.5)
    parser.add_argument("--interleave", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--targets-json", type=Path, default=None)
    parser.add_argument("--no-category-hint", action="store_true")
    args = parser.parse_args()
    strategies = tuple(s.strip() for s in args.strategies.split(",") if s.strip())
    report = asyncio.run(
        run_benchmark(
            student_endpoint=args.student_endpoint,
            qengine_endpoint=args.qengine_endpoint,
            out_json=args.out_json,
            out_jsonl=args.out_jsonl,
            strategies=strategies,
            game_concurrency=args.game_concurrency,
            student_concurrency=args.student_concurrency,
            turn_budget_s=args.turn_budget_s,
            interleave=args.interleave,
            limit=args.limit,
            targets_json=args.targets_json,
            include_category_hint=not args.no_category_hint,
        )
    )
    print(
        json.dumps(
            {
                "valid_games": report["valid_games"],
                "scoring_errors": report["scoring_errors"],
                "leakage_errors": report["leakage_errors"],
                "max_qengine_concurrency": report["max_qengine_concurrency"],
                "student_concurrency": report["student_concurrency"],
                "turn_budget_s": report["turn_budget_s"],
                "interleave": report["interleave"],
                "elapsed_s": report["elapsed_s"],
                "summary": report["summary"],
                "paired_deltas_clustered_bootstrap_ci95": report["paired_deltas_clustered_bootstrap_ci95"],
                "paired_delta_free_ride_minus_entropy": report["paired_delta_free_ride_minus_entropy"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
