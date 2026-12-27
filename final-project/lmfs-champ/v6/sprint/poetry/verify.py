"""Offline, standard-library verification for one unpacked pool or the paired trial."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import sys

KINDS = dict(poem=1220, math=160, cast=160, arc=130, code=114, picture=110, object=74, riddle=80)
MODES = dict(title=1, fragment=2, name=1)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def image_path(root, rel):
    path = PurePosixPath(rel)
    require(path.parts and path.parts[0] == "images" and ".." not in path.parts
            and path.as_posix() == rel and path.suffix == ".png" and not any(c in rel for c in "\\:\r\n"),
            "invalid image path")
    f = root / rel
    require(f.resolve().is_relative_to(root.resolve() / "images") and not f.is_symlink(),
            "image escaped root")
    return f


def cue(row):
    fragment = row["prompt"].partition("“")[2].partition("”")[0]
    require(len(fragment) >= 4, "missing fragment")
    return fragment


def dataset_digest(train_bytes, images):
    # Mirrors train.train_lora.load_rows without importing the model stack.
    h = sha256(b"train.jsonl\0" + sha256(train_bytes).digest())
    for rel, digest in sorted(images.items()):
        h.update(rel.encode() + b"\0" + bytes.fromhex(digest))
    return h.hexdigest()


def summarize(rows):
    require(len(rows) == len({r["id"] for r in rows}) == 2048, "wrong size or duplicate ID")
    require(Counter(r["kind"] for r in rows) == KINDS, "wrong kind mix")
    groups = defaultdict(list)
    replay = []
    images = {}
    seen = set()
    for r in rows:
        meta = r["meta"]
        require(r["id"] and meta["split"] == "train" and r.get("split", "train") == "train"
                and meta["group_id"] and meta["source"], "invalid identity, split or provenance")
        key = (r["kind"], *(" ".join(r[k].split()).lower() for k in ("prompt", "target")))
        require(key not in seen, "duplicate prompt-target pair")
        seen.add(key)
        if r["image"]:
            digest = meta["image_sha256"]
            require(images.setdefault(r["image"], digest) == digest, "inconsistent image digest")
        if r["kind"] == "poem":
            require(meta["group_id"].startswith("public305:") and meta["source"] == "chinese-poetry:shijing"
                    and meta["protocol"] == "public305_recall_v1" and not r["image"]
                    and r["prefix"] == "[POEM]" and not set("_＿") & set(r["prompt"] + r["target"]),
                    "wrong poem provenance or masked training row")
            groups[meta["group_id"]].append(r)
        else:
            replay.append(r)
    require(len(groups) == 305 and len(replay) == 828, "wrong group count")
    texts, phrases = set(), []
    for gid, group in groups.items():
        require(Counter(r["meta"]["mode"] for r in group) == MODES, "wrong per-group recipe")
        text = next(r["target"] for r in group if r["meta"]["mode"] == "title")
        name = gid.removeprefix("public305:")
        texts.add(text)
        for r in group:
            mode = r["meta"]["mode"]
            require(r["target"] == (name if mode == "name" else text), "wrong training target")
            if mode == "title":
                require(name in r["prompt"], "wrong full-name prompt")
            else:
                fragment = cue(r)
                require(fragment in text, "cue outside group")
                phrases.append(fragment)
    require(len(texts) == 305 and sum(map(len, texts)) == 29646, "wrong corpus coverage")
    require(len(set(phrases)) == 915 and all(sum(f in t for t in texts) == 1 for f in phrases),
            "non-unique cue")
    require(len({(r["kind"], r["meta"]["group_id"]) for r in replay}) == 454, "replay group drift")
    return dict(rows=len(rows), kinds=KINDS, poem_groups=len(groups), per_group=MODES,
                cue_lengths=dict(sorted(Counter(map(len, phrases)).items())),
                replay_groups=454, replay_rows=len(replay), image_files=len(images),
                image_rows=sum(bool(r["image"]) for r in rows),
                replay_order_sha256=sha256("\n".join(r["id"] for r in replay).encode()).hexdigest()), images


def verify(folder):
    root = Path(folder).resolve()
    manifest = json.loads((root / "manifest.json").read_bytes())
    data = (root / "train.jsonl").read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    stats, images = summarize(rows)
    require(json.loads(json.dumps(stats)) == manifest["summary"], "summary mismatch")
    require(sha256(data).hexdigest() == manifest["train_sha256"], "training file changed")
    require(dataset_digest(data, images) == manifest["dataset_sha256"], "trainer fingerprint changed")
    for rel, digest in images.items():
        require(sha256(image_path(root, rel).read_bytes()).hexdigest() == digest, "wrong image bytes")
    files = {"train.jsonl", "manifest.json", "verify.py", *images}
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    require(actual == files | {"manifest.sha256"}, "missing or unexpected file")
    checks = "".join(sha256((root / f).read_bytes()).hexdigest() + "  " + f + "\n" for f in sorted(files))
    require(checks.encode() == (root / "manifest.sha256").read_bytes(), "checksum manifest mismatch")
    return rows


def paired(left, right):
    diff = 0
    for a, b in zip(left, right, strict=True):
        if a["kind"] != "poem" or a["meta"]["mode"] == "title":
            require(a == b, "replay or full-title slot changed")
        else:
            require(a["meta"] == b["meta"] and a["target"] == b["target"] and cue(a) != cue(b),
                    "paired target, order or cue mismatch")
            diff += 1
    require(diff == 915 and len({r["id"] for r in left} & {r["id"] for r in right}) == 1133,
            "unexpected overlap")
    cues = [{cue(r) for r in rows if r["kind"] == "poem" and r["meta"]["mode"] != "title"}
            for rows in (left, right)]
    require(cues[0].isdisjoint(cues[1]), "cue leakage between treatments")


if __name__ == "__main__":
    folders = sys.argv[1:] or [Path(__file__).parent]
    require(1 <= len(folders) <= 2, "expected one or two pool folders")
    checked = [verify(f) for f in folders]
    if len(checked) == 2:
        paired(*checked)
    print(json.dumps(dict(ok=True, pools=len(checked), rows_each=2048, paired=len(checked) == 2)))
