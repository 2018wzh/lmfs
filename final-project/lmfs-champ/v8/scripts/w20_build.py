from w20 import *
from PIL import Image, ImageOps
import io, itertools, numpy as np
from collections import defaultdict


def store(b):
    h = sha(b)
    f = "w20_images/" + h + (".png" if b.startswith(b"\x89PNG") else ".jpg")
    (D / f).write_bytes(b)
    return f


def save(name, a):
    assert len(a) == len({(r["image"], r["prompt"]) for r in a})
    for r in a:
        r.update(
            bank52_leakage_hits=0,
            id="w20_" + sha((r["image"] + r["prompt"]).encode())[:22],
            final=r["target"],
            image_sha256=Path(r["image"]).stem,
        )
    assert not check_file_leakage(name, a, idx)["bank52_leakage_hits"]
    (D / name).write_bytes("".join(dump(r) + "\n" for r in a).encode())
    print(name, len(a), flush=True)


def box(i):
    y, x = divmod(i - 1, 3)
    return x * 128, y * 128, x * 128 + 128, y * 128 + 128


def cast():
    used = defaultdict(set)
    for r in refs("cast"):
        used[r["original_sha256"]].add(tuple(sorted(r["visible_cells"])))
    src = []
    ims = []
    features = []
    for r, root in originals():
        h = r["sha256"]
        if h not in used or "gender" not in r:
            continue
        if not safe("cast", "[CAST]\n角色识别", "A", r["file"], root):
            continue
        b = (root / r["file"]).read_bytes()
        assert sha(b) == h
        im = Image.open(io.BytesIO(b)).convert("RGBA")
        base = Image.new("RGB", im.size, "white")
        base.paste(im, mask=im.getchannel("A"))
        im = ImageOps.pad(
            base, (384, 384), method=Image.Resampling.LANCZOS, color="white"
        )
        src.append(r)
        ims.append(im)
        features.append(
            [
                np.asarray(
                    im.crop(box(i)).resize((8, 8), Image.Resampling.BOX), dtype="f"
                ).flatten()
                for i in range(1, 10)
            ]
        )
    X = np.array(features)
    out = []
    seen = set()
    for j, r in enumerate(src):
        h = r["sha256"]
        name = r["character"]
        d = np.abs(X - X[j]).mean(axis=2)
        score = (X[j] < 240).mean(axis=1)
        cells = [i + 1 for i in np.argsort(-score).tolist() if score[i] > 0.08]
        choices = [
            pair
            for pair in itertools.combinations(sorted(cells), 2)
            if pair not in used[h]
        ]
        choices.sort(
            key=lambda pair: -(sum(score[i - 1] for i in pair) + rng.random() * 0.55)
        )
        triples = set()
        for pair in choices[:5]:
            rest = [
                i
                for i in cells
                if i not in pair and tuple(sorted((*pair, i))) not in triples
            ]
            if not rest:
                continue
            triple = (*pair, rest[0])
            triples.add(tuple(sorted(triple)))
            for view in (pair, triple):
                im = Image.new("RGB", (384, 384), "#142236")
                for i in view:
                    im.paste(ims[j].crop(box(i)), box(i))
                buf = io.BytesIO()
                im.save(buf, "PNG", compress_level=2)
                b = buf.getvalue()
                if sha(b) in seen:
                    continue
                pool = []
                for k in np.argsort(d[:, np.array(view) - 1].mean(axis=1)):
                    q = src[k]
                    n = q["character"]
                    if (
                        n != name
                        and n not in pool
                        and q["gender"] == r["gender"]
                        and q["work"] == r["work"]
                    ):
                        pool.append(n)
                names = pool[:8]
                rng.shuffle(names)
                pos = len(out) % 9
                names.insert(pos, name)
                p = pp.build_cast_prompt(
                    "仅依据九宫格中当前公开的"
                    + ("两" if len(view) == 2 else "三")
                    + "格判断图中角色。",
                    names,
                )
                f = store(b)
                if not safe("cast", p, abc[pos], f, D):
                    continue
                seen.add(sha(b))
                x = row(
                    "cast",
                    "cast_extra_jewelsavior",
                    p,
                    abc[pos],
                    original_sha256=h,
                    character=name,
                    visible_cells=view,
                    work=r["work"],
                    selection="same_gender_visible_rgb_l1",
                )
                x["image"] = f
                out.append(x)
    assert len(out) >= 2000, len(out)
    save("cast_multimask_v2.jsonl", out)


if __name__ == "__main__":
    cast()
