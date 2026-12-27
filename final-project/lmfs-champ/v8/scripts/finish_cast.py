from w4gate import *
from cast_kl import ask, MODEL
import math, zipfile, base64

z = zipfile.ZipFile(S / "cast_w4.zip")
jobs = {r["id"]: r for r in json.loads(z.read("jobs"))}
out = S / "cast_kl.jsonl"
done = {r["id"] for r in rows(out)}
for key in sorted(jobs.keys() - done):
    j = jobs[key].copy()
    raw = z.read(j["image"])
    assert sha(raw) == j["image"]
    uri = (
        "data:image/"
        + ("png" if raw.startswith(b"\x89PNG") else "jpeg")
        + ";base64,"
        + base64.b64encode(raw).decode()
    )
    for hint in [
        "\n请在以下选项中选择最可能者。I H G F E D C B A\n答案为单字母：",
        "\n仅输出对应角色的选项字母，禁止解释。A/B/C/D/E/F/G/H/I\nAnswer:",
        "\n请根据图像判断最符合的角色，只能在ABCDEFGHI中选一项。",
        "\n可用选项 A B C D E F G H I。请只写字母。",
        "\nChoose exactly one letter from A, B, C, D, E, F, G, H, I.",
    ]:
        p = j["prompt"] + hint
        if not safe("cast", p):
            raise ValueError()
        c = ask(
            [
                dict(type="image_url", image_url=dict(url=uri)),
                dict(type="text", text=p),
            ],
            1,
            logprobs=True,
            top_logprobs=20,
        )
        lp = {
            x["token"]: x["logprob"]
            for x in c["logprobs"]["content"][0]["top_logprobs"]
        }
        if not set("ABCDEFGHI") <= lp.keys():
            continue
        v = [lp[x] for x in "ABCDEFGHI"]
        a = [math.exp(x - max(v)) for x in v]
        j["prompt"] = p
        with out.open("a", encoding="utf8") as f:
            print(
                dump(
                    dict(
                        **j,
                        model=MODEL,
                        labels="ABCDEFGHI",
                        logp=v,
                        probs=[x / sum(a) for x in a],
                    )
                ),
                file=f,
            )
        break
records = list(rows(out))
assert len(records) == len({r["id"] for r in records})
for r in records:
    j = jobs[r["id"]]
    assert (
        j["image"] == r["image"]
        and r["prompt"].startswith(j["prompt"])
        and r["bank52_leakage_hits"] == 0
    )
    assert (
        len(r["probs"]) == len(r["logp"]) == 9
        and abs(sum(r["probs"]) - 1) < 1e-8
        and min(r["probs"]) > 0
    )
print(
    len(records),
    len({r["image"] for r in records}),
    sum(r["prompt"] != jobs[r["id"]]["prompt"] for r in records),
)

