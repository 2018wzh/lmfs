"""Players infer candidate beliefs exclusively from adjudicated public history."""
from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass
import unicodedata

if __package__:
    from .game import Action, PublicState
else:
    from game import Action, PublicState


def normalized(text):
    return unicodedata.normalize("NFKC", text).strip().casefold().rstrip("。.!！")


def public_prompt(state: PublicState):
    if type(state) is not PublicState:
        raise TypeError("Player accepts only PublicState")
    payload = {
        "remaining": state.remaining,
        "history": [
            {"actor": "self" if event.team == state.active else "opponent",
             "action": event.action.kind, "text": event.action.text, "verdict": event.verdict}
            for event in state.history
        ],
    }
    if state.prompt:
        payload["prompt"] = state.prompt
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def binary_entropy(p):
    return -sum(x * math.log2(x) for x in (p, 1-p) if x > 0)


FALLBACK_CANDIDATES: tuple[str, ...] = (
    "桌子", "椅子", "书本", "水杯", "雨伞", "钥匙", "钟表", "眼镜",
    "苹果", "香蕉", "西瓜", "米饭", "咖啡", "汽车", "自行车", "火车",
    "飞机", "手机", "电脑", "电视", "吉他", "钢琴", "篮球", "足球",
    "猫", "狗", "太阳", "月亮", "医院", "图书馆",
)
FALLBACK_QUESTIONS: tuple[str, ...] = (
    "它是日常生活中常见的物品吗？",
    "它通常在室内使用吗？",
    "它需要电力才能工作吗？",
    "它比一本普通书大吗？",
    "它可以吃或喝吗？",
    "它是有生命的吗？",
)


@dataclass(frozen=True)
class Belief:
    candidates: tuple[tuple[str, float], ...]
    p_top1: float
    n_eff: float
    question: str
    information_gain: float
    opponent_last_information_gain: float
    fallback_used: bool = False


def fallback_belief(wrong: set[str], asked: set[str], last_verdict=None) -> Belief:
    fresh = [name for name in FALLBACK_CANDIDATES if normalized(name) not in wrong]
    if not fresh:
        idx = 1
        while normalized(f"未知物体{idx}") in wrong:
            idx += 1
        fresh = [f"未知物体{idx}"]
    question = next((q for q in FALLBACK_QUESTIONS if normalized(q) not in asked), "它通常在白天使用吗？")
    n = max(len(fresh), 1)
    candidates = tuple((name, 1.0 / max(n, 20)) for name in fresh[:5])
    return Belief(
        candidates=candidates,
        p_top1=candidates[0][1],
        n_eff=float(max(n, 20)),
        question=question,
        information_gain=0.5,
        opponent_last_information_gain=0.0,
        fallback_used=True,
    )


def parse_belief(text, wrong, last_verdict):
    text = text.strip()
    if text.startswith("{"):
        raw = json.loads(text)
    else:
        fields = {}
        for line in text.splitlines():
            if "=" in line:
                key, value = line.strip().split("=", 1)
                fields[key.strip().upper()] = value.strip()
        raw = {"c": [item.rsplit(":", 1) for item in fields["C"].split("|")],
               "other": fields["O"], "n": fields["N"], "q": fields["Q"],
               "yes": fields["Y"], "last_yes": fields.get("L", "0.5")}
    candidates = []
    seen = set(wrong)
    for name, weight in raw["c"]:
        if not isinstance(name, str) or not name.strip() or normalized(name) in seen:
            continue
        weight = float(weight)
        if not math.isfinite(weight) or weight <= 0:
            continue
        candidates.append((name, weight))
        seen.add(normalized(name))
    if not candidates:
        raise ValueError("No fresh candidate")
    other = float(raw["other"])
    n = int(raw["n"])
    yes = float(raw["yes"])
    last_yes = float(raw.get("last_yes", 0.5))
    question = raw["q"]
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (other, yes, last_yes)) or n < 1 or not isinstance(question, str) or not question.strip():
        raise ValueError("Invalid belief")
    mass = sum(weight for _,weight in candidates)
    probabilities = tuple(sorted(((name, weight/mass*(1-other)) for name, weight in candidates),
                                 key=lambda pair: pair[1], reverse=True))
    if probabilities[0][1] <= 0:
        raise ValueError("Zero candidate mass")
    n_eff = 1 / (sum(p*p for _,p in probabilities) + other*other/n)
    gain = 0.0
    if last_verdict in ("yes", "no"):
        outcome = last_yes if last_verdict == "yes" else 1-last_yes
        gain = -math.log2(max(outcome, 1e-6))
    return Belief(probabilities, probabilities[0][1], n_eff, question, binary_entropy(yes), gain)


class BeliefEngine:
    def __init__(self, complete):
        self.complete = complete
        self.cache = {}
        self.cache_hits = 0

    async def infer(self, state: PublicState):
        prompt = public_prompt(state)
        if prompt in self.cache:
            self.cache_hits += 1
            return await asyncio.shield(self.cache[prompt])
        wrong = {normalized(t.action.text) for t in state.history if t.action.kind == "answer" and t.verdict == "wrong"}
        asked = {normalized(t.action.text) for t in state.history if t.action.kind == "ask"}
        last = state.history[-1] if state.history else None
        last_verdict = last.verdict if last and last.team != state.active and last.action.kind == "ask" else None
        messages = [
            {"role": "system", "content": (
                "Play Chinese 20 Questions using ONLY the supplied PUBLIC adjudicated history. "
                "Reason across ALL everyday domains: animals, plants, foods/drinks, vehicles, electronics, household items, "
                "sports/activities, places/buildings, professions, musical instruments, astronomy/nature, literature/media — NOT just animals! "
                "Use coarse-to-fine binary search: on early turns or when the domain is still broad, ask a broad domain-splitting question "
                "(e.g., living vs non-living, physical object vs activity/concept, edible vs non-edible, electronic/mechanical vs everyday item, man-made vs natural) "
                "that splits remaining plausible entities roughly in half. Do NOT ask narrow animal/subtype questions before establishing the domain. "
                "Strictly obey ALL prior yes/no/wrong verdicts in public history (e.g., if living->no or mammal->no, stop proposing excluded items/domains) "
                "and never repeat a wrong guess or ask a near-equivalent question. "
                "Generate actual specific entity names, not broad categories. "
                "Calibrate O and N honestly: when N is large (e.g., >50 early on), set O >= 0.85 (e.g., O=0.90-0.98, N=200-500 on turn 1) "
                "so top-1 probability reflects true uncertainty (~0.01-0.05), NOT >=0.15 before evidence narrows the domain. "
                "Return exactly six plain-text lines in this format (examples are format only):\n"
                "C=<name1>:1|<name2>:1|<name3>:1|<name4>:1|<name5>:1|<name6>:1\nO=0.95\nN=300\nQ=它是生物吗？\nY=0.5\nL=0.5\n"
                "C lists 6-10 fresh plausible entity names spanning remaining consistent domains (diverse domains when broad) with positive relative weights, "
                "never a previously rejected guess. O is probability mass outside C (0 to <1). "
                "N estimates total count of other plausible entities (>=1). Q is a fresh Chinese yes/no question splitting remaining plausible targets evenly. "
                "Y is predicted probability Q is yes (0..1). L is estimated probability the last opponent question was yes BEFORE its verdict, or 0.5. "
                "No markdown or explanation. Excluded guesses from public history: " + json.dumps(sorted(wrong), ensure_ascii=False)
                + ". Excluded previously asked questions from public history (do NOT repeat or rephrase): " + json.dumps(sorted(asked), ensure_ascii=False))},
            {"role": "user", "content": prompt},
        ]
        async def generate():
            try:
                return await self.complete(messages, role="player", max_tokens=224,
                                           parse=lambda text: parse_belief(text,wrong,last_verdict))
            except ValueError:
                # Replan from the same public evidence when the proposed candidate list is exhausted.
                fresh = messages + [{"role":"user","content":
                    "Generate a NEW list of specific entities, none in the excluded guesses. "
                    "Even if the remaining possibilities are uncertain, propose fresh alternatives. "
                    "Return the six lines C, O, N, Q, Y, L."}]
                try:
                    return await self.complete(fresh,role="player",max_tokens=224,
                                               parse=lambda text: parse_belief(text,wrong,last_verdict))
                except ValueError:
                    return fallback_belief(wrong, asked, last_verdict)
        task = asyncio.create_task(generate())
        self.cache[prompt] = task
        try:
            return await asyncio.shield(task)
        except Exception:
            self.cache.pop(prompt,None)
            raise


class Policy:
    def __init__(self, name: str, engine: BeliefEngine):
        if name not in ("Guess-only", "Entropy-first", "Free-Ride", "asker", "guesser"):
            raise ValueError("Unknown policy")
        self.name = name
        self.engine = engine
        self.last_belief = None

    async def act(self, public_state: PublicState) -> Action:
        if public_state.finished:
            raise ValueError("Terminal game")
        belief = await self.engine.infer(public_state)
        self.last_belief = belief
        remaining = public_state.remaining
        turn = public_state.turn
        if self.name in ("Guess-only", "guesser"):
            guess = True
        elif self.name == "Free-Ride":
            guess = (
                remaining <= 4
                or belief.p_top1 >= 0.15
                or belief.n_eff <= 5
                or (turn >= 3 and belief.opponent_last_information_gain >= 0.5 and belief.n_eff <= 15)
            )
        elif self.name == "Entropy-first":
            guess = remaining <= 2 or belief.p_top1 >= 0.35 or belief.n_eff <= 3
        else:
            guess = remaining <= 2
        if guess:
            return Action("answer", belief.candidates[0][0])
        return Action("ask", belief.question)
