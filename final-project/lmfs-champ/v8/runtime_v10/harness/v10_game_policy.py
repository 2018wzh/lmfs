"""Worker 75 P2. Card indices are zero-based, shared Object turns one-based."""

import itertools
import json
import math
from functools import cache

from serving.backend import GenerationRequest

V = (10,) * 10 + (15,) * 4 + (25,) * 2
B = tuple(x / 56 for x in (14, 45, 52, 30, 30, 49.5, 32))
R = (0.46, 0.85, 0.95, 0.68, 0.72, 0.92, 0.70)
G = (0.08, 0.19, 0.08, 0.07, 0.32, 0.06, 0.23)
RATES = (
    (0.995,) * 7,
    (0.02, 0.85, 0.96, 0.50, 0.57, 0.94, 0.51),
    (0.01, 0.55, 0.90, 0.20, 0.26, 0.75, 0.24),
)
FAST = (0.98, 0.02, 0.01)


def lead(state):
    scores = state.get("score", {})
    return 2 * scores.get(state["team"], 0) - sum(scores.values())


def utility(margin, sigma):
    if not sigma:
        return float(margin > 0) + 0.5 * (margin == 0)
    return 0.5 * math.erfc(-margin / (math.sqrt(2) * sigma))


class Opponent:
    def __init__(self):
        self.weights = (1 / 3,) * 3
        self.hits = self.attempts = 0
        self.opened = self.first = None

    def observe(self, s, now):
        # Capture timestamps only. Do not infer silence from a missing snapshot.
        if s["phase"] == "preview":
            self.opened = self.first = None
        elif s["phase"] == "buzz":
            self.opened = now
        elif (
            s["phase"] == "answer"
            and s.get("turn") == 1
            and self.first is None
            and self.opened is not None
        ):
            self.first = (s["active"], (now - self.opened) * 1000)

    def resolve(self, state):
        i = state["number"] - 1
        if not 0 <= i < 14:
            return
        events = [e for e in state.get("events", ()) if e.get("number", i + 1) == i + 1]
        red = [e["action"] for e in events if e.get("team") and e["team"] != state["team"]]
        self.hits += int("correct" in red)
        self.attempts += int(any(x in red for x in ("correct", "wrong", "timeout")))
        rates = [row[i // 2] for row in RATES]
        if any(e["action"] == "no_buzz" for e in events):
            like = [1 - a for a in rates]
        elif self.first and self.first[0] != state["team"]:
            quick = self.first[1] <= 12 + 1e-6
            like = [a * (f if quick else 1 - f) for a, f in zip(rates, FAST)]
        else:
            return
        post = [w * x for w, x in zip(self.weights, like)]
        self.weights = tuple(x / sum(post) for x in post)

    def estimates(self, s):
        a = sum(w * row[s] for w, row in zip(self.weights, RATES))
        w = self.weights[0]
        return a, (4 * (w * B[s] + (1 - w) * R[s]) + self.hits) / (4 + self.attempts)

    def buzz(self, i, p, margin):
        if i >= 14:
            return True
        v = V[i]
        a, q = self.estimates(i // 2)
        sigma = 0.9 * math.sqrt(sum(x * x for x in V[i + 1 :]))

        def d(x):
            return utility(margin + x, sigma) - utility(margin, sigma)

        miss = min(1, q + 0.06) * d(-5 - v)
        wait = a * (q * d(-v) + (1 - q) * min(1, p + 0.05) * d(v + 5))
        return p * d(v) + (1 - p) * miss > wait


def confidence(session, i):
    best = session.best_candidate()
    if best and best.valid and math.isfinite(best.confidence):
        return max(0, min(1, best.confidence))
    return B[i // 2]


def gain(i, p, rebound):
    s, v = i // 2, V[i]

    def delta(x):
        return min(1 - x, 4 * x * (1 - x) * G[s])

    d = delta(p)
    if rebound:
        return d * (v + 5)
    leak = 0.55 * delta(R[s]) if s in (1, 2, 4, 6) else 0
    return d * (v + (v + 5) * R[s]) - (1 - p - d) * (v + 5) * leak


@cache
def future(i, k):
    if i >= 14 or k == 0:
        return 0.0
    mu = B[i // 2]
    spread = min(0.2, mu, 1 - mu)
    c = reserve_cost(i, k)
    return future(i + 1, k) + sum(
        weight * 0.5 * max(0, min(5, gain(i, p, rebound)) - c)
        for p in (mu - spread, mu + spread)
        for rebound, weight in ((False, 0.60), (True, 0.25))
    )


def reserve_cost(i, k):
    return future(i + 1, k) - future(i + 1, k - 1) if k else 5.0


def request_help(state, p):
    team = state["team"]
    if (
        state["phase"] != "answer"
        or team != state["active"]
        or state["kind"] == "object"
        or (state["kind"] == "cast" and team not in state.get("picked", ()))
        or (state["kind"] != "cast" and state.get("inherited") == team)
        or any(e.get("team") == team and e["action"] == "help" for e in state.get("events", ()))
    ):
        return False
    i = state["number"] - 1
    k = max(0, 2 - state.get("used", {}).get(team, 0))
    return gain(i, p, state.get("turn", 1) == 2) > reserve_cost(i, k)


def guess(i, p, margin, turn):
    if turn >= 19:
        return True

    # Percentage points keep inclusive confidence boundaries exact.
    threshold = 55
    if (i == 15 and margin < 0) or (i == 14 and margin <= -25):
        threshold -= 12
    elif margin >= 25:
        threshold += 8
    threshold = max(15, threshold - 4 * max(0, turn - 9))
    return p >= threshold / 100


def history(state):
    events = state.get("events", ())
    for item, verdict in itertools.pairwise(events):
        if (
            item.get("number", state["number"]) != state["number"]
            or any(item.get(k) != verdict.get(k) for k in ("team", "turn", "number"))
            or not item.get("value")
        ):
            continue
        if (item["action"] == "ask" and verdict["action"] in ("yes", "no", "inappropriate")) or (
            item["action"] == "answer" and verdict["action"] == "wrong"
        ):
            yield item["value"], verdict["action"]


async def object_action(session, state):
    hist = list(history(state))
    public = json.dumps(hist, ensure_ascii=False).replace("<", r"\u003c")
    wrong_guesses = {v.strip() for v, act in hist if act == "wrong" and v}
    asked_qs = {v.strip() for v, act in hist if act in ("yes", "no", "inappropriate") and v}
    has_yes = any(act == "yes" for _, act in hist)

    async def generate(instruction, pattern, max_tokens=48):
        prompt = (
            "<|im_start|>user\n二十问猜物品。以下是已裁定的公开记录："
            + public
            + "\n"
            + instruction
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        result = await session.call_generate(
            GenerationRequest(prompt, native=True, max_tokens=max_tokens, regex=pattern)
        )
        return result.text.strip() if result else ""

    turn = int(state.get("turn") or 1)
    can_guess = turn >= 19 or has_yes or len(hist) >= 2
    if can_guess:
        excl = (
            ("（禁止再猜：" + "、".join(sorted(wrong_guesses)) + "）")
            if wrong_guesses
            else ""
        )
        top = await generate(
            f"仅输出最可能的一个简短中文物品名（不含标点和解释）、竖线和正确概率（0到1小数，如：苹果|0.85）{excl}。",
            r"[\u4e00-\u9fffA-Za-z0-9]{1,10}\|(0\.[0-9]{1,2}|1\.0|0|1)",
            max_tokens=32,
        )
        name, _, prob = top.partition("|")
        name = name.strip()
        try:
            p = float(prob)
        except ValueError:
            return None
        if not name or not 0 <= p <= 1:
            return None
        if name not in wrong_guesses and guess(state["number"] - 1, p, lead(state), turn):
            return "answer", name

    question = await generate(
        "只提出一个简短、未问过的是非问题（以中文问号结尾，不要解释），让是与否的概率尽量相等。",
        r"[^？?。！!\n\r]{3,30}？",
        max_tokens=48,
    )
    if question.endswith("？") and question not in asked_qs:
        return "ask", question
    if question.endswith(("?", "？")):
        return "ask", question
