from w4gate import *
import zipfile

paths = {}
for name in ["cast", "cast_extra"]:
    root = D / "sources" / name
    for s in rows(root / "sources.jsonl"):
        if s["split"] == "train":
            paths[s["sha256"]] = (root, s["file"])
seen = set()
jobs = []
with zipfile.ZipFile(S / "cast_w4.zip", "w") as z:
    for r in refs("cast"):
        h = r["original_sha256"]
        root, f = paths[h]
        p = (
            "请依据完整原图判断角色。只能输出一个大写字母。\n候选名单："
            + r["input"]["prompt"].split("候选名单：")[1]
        )
        if not safe("cast", p, r["final"], f, root):
            raise ValueError(r["id"])
        if h not in seen:
            raw = (root / f).read_bytes()
            if sha(raw) != h:
                raise ValueError(h)
            z.writestr(h, raw)
            seen.add(h)
        jobs.append(dict(id=r["id"], image=h, prompt=p, bank52_leakage_hits=0))
    z.writestr("jobs", dump(jobs))
print(len(jobs), len(seen))
