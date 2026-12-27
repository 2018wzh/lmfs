from w20_build import *

sys.path.insert(0, str(D.parent / "runtime/harness"))
from checks_v8 import valid_short

res = {j["h"]: j for j in rows(W / "results")}
assert len(res) == 414
old = {r["image"] for r in rows(S / "cast_kl.jsonl")}
kl = []
pics = []
for r, root in originals():
    h = r["sha256"]
    if h not in res:
        continue
    j = res[h]
    assert h not in old and abs(sum(j["probs"]) - 1) < 1e-6 and len(j["probs"]) == 9
    assert (
        j["p"].split("候选名单：\n")[1].splitlines()[abc.index(j["a"])]
        == j["a"] + " " + r["character"]
    )
    b = (root / r["file"]).read_bytes()
    assert sha(b) == h and b.startswith((b"\x89PNG", b"\xff\xd8"))
    x = row(
        "cast",
        "cast_aux_full",
        j["p"],
        j["a"],
        character=r["character"],
        work=r["work"],
    )
    x.update(
        image=store(b),
        labels=abc,
        model="qwen4-35b-a3b",
        logp=j["logp"],
        probs=j["probs"],
    )
    assert safe("cast", x["prompt"], x["target"], x["image"], D)
    kl.append(x)
save("cast_kl_v2.jsonl", kl)
stages = {
    "fast": "只输出最简答案。",
    "repair_1": "直接回答，不解释。",
    "alternate": "按图中可见字形、数量、位置和谐音重新解题，只写一个最符合题意的答案。",
    "repair_2": "重新核对图中文字、位置与谐音，换一个符合题意的短答案。",
}
for r in picture():
    p = r["input"]["prompt"]
    a = r["final"]
    f = r["input"]["image"]
    h = Path(f).stem
    if h not in res:
        continue
    assert r["review"] in ("independent_answer_match", "qwen4_answer_match") or (
        r["review"] == "program_or_source" and "另算答案" in r["verification"]
    )
    assert res[h]["p"] == p + "\n" + stages["fast"]
    if not valid_short(p, a):
        continue
    match = res[h]["answer"] == a
    img = store((T / f).read_bytes())
    for stage, ins in stages.items():
        if not match and stage == "repair_2":
            continue
        q = p + "\n" + ins
        if not safe("picture", q, a, img, D):
            continue
        x = row(
            "picture",
            r["family"],
            q,
            a,
            stage=stage,
            source_id=r["id"],
            verification=r["review"],
            model="qwen4-35b-a3b",
            confidence="exact_match" if match else "source_verified_only",
            hard_negative=not match,
        )
        x["image"] = img
        pics.append(x)
print(Counter(x["meta"]["stage"] for x in pics))
save("picture_exact_v2.jsonl", pics)
