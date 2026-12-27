import sys, json, random, hashlib, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from cast_kl import ask, MODEL

remote = Path("w4facts.json").exists()
if remote:
    from game import Game, Action, Verdict

    facts, hashes = json.load(open("w4facts.json"))
    hashes = set(hashes)

    def check(p):
        n = (
            re.sub(
                r"""[\s\u3000，。！？、；：（）()\[\]{}"'“”‘’《》〈〉【】·…—\-_.,!?;:/\\|]+""",
                "",
                p,
            )
            .strip()
            .lower()
        )
        return hashlib.sha256(n.encode()).hexdigest() not in hashes
else:
    from w4gate import *
    from experiments.object20.game import Game, Action, Verdict

    facts = json.loads(
        (V.parent / "experiments/object20/object_facts_train.json").read_bytes()
    )["targets"]

    def check(p):
        return safe("object", p)

    if not all(check(x["name"]) and all(map(check, x["attributes"])) for x in facts):
        raise ValueError()
    (S / "w4facts.json").write_text(
        dump([facts, sorted(idx["exact_prompts"])]), encoding="utf8"
    )


def play(i):
    seed = i // 2
    rng = random.Random(seed + 8117)
    target = facts[(seed * 137 + 29) % len(facts)]
    cat = target["category"]
    pool = [t for t in facts if t["category"] == cat]
    rng.shuffle(pool)
    g = Game("AB"[i % 2])
    opponent = ["conservative", "aggressive"][seed % 2]
    trace = []
    while not g.state.finished:
        n = len(pool)
        side = g.state.active
        qs = sorted(set.intersection(*(set(x["attributes"]) for x in pool)))
        rng.shuffle(qs)
        splits = [
            (abs(n - 2 * k), q)
            for q in qs
            if 0 < (k := sum(x["attributes"][q] for x in pool)) < n
        ]
        splits.sort(key=lambda x: x[0])
        names = [x["name"] for x in pool]
        candidates = {s: 1 / n for s in names[:6]}
        candidates["OTHER"] = max(0, n - 6) / n
        assert abs(sum(candidates.values()) - 1) < 1e-8
        menu = [("ask", q) for _, q in splits[:2]] + [("answer", s) for s in names[:6]]
        history = " ".join(t.action.text + t.verdict for t in g.state.history)
        p = (
            f"轮流猜物，类别{cat}，对手{opponent}。共享信息，猜对立即得25分。第{g.state.turn}/20轮。历史：{history}。剩余等可能：{'、'.join(names)}。选择最有利动作，仅输出序号。"
            + "".join(f"{j + 1}.{a}:{s} " for j, (a, s) in enumerate(menu))
        )
        if not check(p):
            raise ValueError()
        threshold = (
            (4 if opponent == "aggressive" else 1)
            if side == "B"
            else (4 if opponent == "aggressive" else 2)
        )
        j = 0 if n > threshold and splits else len(menu) - min(6, n)
        source = "policy"
        if remote and side == "A" and len(menu) > 1:
            top = ask(p, 1, logprobs=True, top_logprobs=20)["logprobs"]["content"][0][
                "top_logprobs"
            ]
            ans = next(
                (
                    x["token"]
                    for x in top
                    if x["token"] in list("12345678")[: len(menu)]
                ),
                "",
            )
            if ans in list("12345678") and int(ans) <= len(menu):
                j = int(ans) - 1
                source = MODEL
            else:
                source = "fallback"
        a, s = menu[j]
        if a == "ask":
            y = target["attributes"][s]
            verdict = "yes" if y else "no"
            pool = [t for t in pool if t["attributes"][s] == y]
        else:
            verdict = "correct" if target["name"] == s else "wrong"
            pool = [t for t in pool if t["name"] != s]
        if not check(s):
            raise ValueError()
        trace.append(
            dict(
                team=side,
                prompt=p,
                candidates=candidates,
                choice=j + 1,
                action=a,
                text=s,
                verdict=verdict,
                source=source,
                bank52_leakage_hits=0,
            )
        )
        g.step(Action(a, s), Verdict(verdict))
    return dict(
        id=i,
        kind="object",
        opponent=opponent,
        first="AB"[i % 2],
        target=target["name"],
        scores=g.state.scores,
        turns=trace,
        bank52_leakage_hits=0,
    )


if __name__ == "__main__":
    out = Path("sim192_rank.jsonl") if remote else S / "object_w4.jsonl"
    done = (
        {json.loads(l)["id"] for l in out.open(encoding="utf8")}
        if out.exists()
        else set()
    )
    with out.open("a", encoding="utf8") as f, ThreadPoolExecutor(4) as pool:
        for r in pool.map(
            play, [i for i in range(192 if remote else 2016) if i not in done]
        ):
            print(json.dumps(r, ensure_ascii=False), file=f, flush=True)
