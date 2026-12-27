from factory18 import pp, row, D, check_file_leakage
from w4gate import S, T, safe, rows, refs, sha, dump, idx, D as prep
from pathlib import Path
import random, re, json, zipfile, sys
from collections import Counter

W = S / "w20"
rng = random.Random(20261225)
abc = "ABCDEFGHI"


def originals():
    for n in ("cast", "cast_extra"):
        root = prep / "sources" / n
        for r in rows(root / "sources.jsonl"):
            if r["split"] == "train":
                yield r, root


def picture():
    for r in refs("picture"):
        if (
            r["family"][8:]
            not in "hero_placard phonogram snake_idiom saying_mate signed_words two_stems count_idiom crossword fold_word saying_tail biography province alternating sender extra_lookup extra_lamps extra_timetable extra_stubs".split()
        ):
            continue
        p = r["input"]["prompt"]
        f = r["input"]["image"]
        a = r["final"]
        assert pp.build_picture_prompt(p.split("\n", 1)[1]) == p and re.fullmatch(
            "[一-龥]{2,10}", a
        )
        assert sha((T / f).read_bytes()) == Path(f).stem
        if safe("picture", p, a, f, T) and safe(
            "picture", p + "\n只输出最简答案。", a, f, T
        ):
            yield r


if __name__ == "__main__":
    jobs = []
    seen = {r["image"] for r in rows(S / "cast_kl.jsonl")}
    src = list(originals())
    with zipfile.ZipFile(W / "jobs.zip", "w") as z:
        for r, root in src:
            h = r["sha256"]
            if h in seen:
                continue
            names = list(
                dict.fromkeys(x["character"] for x, _ in src if x["work"] == r["work"])
            )
            names += rng.sample(
                sorted(
                    {
                        x["character"]
                        for x, _ in src
                        if x["work"] != r["work"] and x["character"] not in names
                    }
                ),
                9 - len(names),
            )
            rng.shuffle(names)
            p = pp.build_cast_prompt("请依据完整原图判断角色。", names)
            a = abc[names.index(r["character"])]
            if not safe("cast", p, a, r["file"], root):
                continue
            b = (root / r["file"]).read_bytes()
            assert sha(b) == h
            z.writestr(h, b)
            seen.add(h)
            jobs.append(dict(kind="cast", h=h, p=p, a=a))
        pics = list(picture())
        pics.sort(key=lambda r: r["review"] != "program_or_source")
        print(len(jobs), len(pics))
        for r in pics[:400]:
            f = r["input"]["image"]
            h = Path(f).stem
            z.writestr(h, (T / f).read_bytes())
            jobs.append(
                dict(kind="picture", h=h, p=r["input"]["prompt"] + "\n只输出最简答案。")
            )
        z.writestr("jobs", dump(jobs))
