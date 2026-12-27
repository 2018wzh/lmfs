"""Export public state only. The private target is used for calibration and never serialized."""

from w4gate import *
from collections import Counter, defaultdict

byname = {
    x["name"]: x["category"]
    for x in json.loads(
        (V.parent / "experiments/object20/object_facts_train.json").read_bytes()
    )["targets"]
}
seen = set()
cal = defaultdict(list)
counts = Counter()
with (S / "object_lora.jsonl").open("w", encoding="utf8") as f:
    for g in rows(S / "object_w4.jsonl"):
        history = []
        for i, t in enumerate(g["turns"]):
            if t["team"] == "A":
                c = t["candidates"]
                for name, prob in c.items():
                    label = g["target"] if g["target"] in c else "OTHER"
                    cal[prob].append(float(name == label))
                ask = t["action"] == "ask"
                prefix = "[ASK]" if ask else "[GUESS]"
                inst = (
                    "请提出一个能高效缩小范围的是/否问题。"
                    if ask
                    else "只输出最可能的目标名称。"
                )
                p = (
                    f"{prefix}\n开局提示：目标属于「{byname[g['target']]}」。\n双方轮流提是非问题或直接猜名称，共用20轮。当前剩余回合：{20 - i}。\n公开问答历史：\n"
                    + "\n".join(history)
                    + "\n"
                    + inst
                    + "\n答案："
                )
                key = sha(dump([p, t["text"]]).encode())
                if key not in seen and safe("object", p, t["text"]):
                    seen.add(key)
                    counts[prefix] += 1
                    print(
                        dump(
                            dict(
                                id="w4_" + key,
                                kind="object",
                                prefix=prefix,
                                prompt=p,
                                target=t["text"],
                                image="",
                                meta=dict(
                                    game=g["id"],
                                    turn=i + 1,
                                    opponent=g["opponent"],
                                    candidates=c,
                                ),
                                bank52_leakage_hits=0,
                            )
                        ),
                        file=f,
                    )
            history.append(
                ("我方" if t["team"] == "A" else "对方")
                + " "
                + t["action"]
                + ": "
                + t["text"]
                + " -> "
                + t["verdict"]
            )
print(
    counts,
    "classwise frequency gap",
    sum(abs(p * len(v) - sum(v)) for p, v in cal.items()) / sum(map(len, cal.values())),
)
