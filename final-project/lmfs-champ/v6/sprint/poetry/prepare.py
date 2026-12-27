"""Deterministic paired Gen2 training pools. Run with -B. No bank readers or model calls."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import combinations, permutations
import json
from pathlib import Path
import sys
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from verify import cue, dataset_digest, image_path, paired, require, summarize, verify

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
S1 = ROOT / "v5/s1"
SEED = "gen2-public305-paired-v1"
EXTRA = dict(math=50, cast=50, arc=30, code=14, picture=10, object=24)
INPUTS = {
    "v6/pools/p305/train.jsonl": "2bf02ba1befbfbbbb70468dc24a99db1ca4819c2f395796e67dcc57452107ee5",
    "v6/pools/p305t/train.jsonl": "03310bb235ea2aa6e980e983b78d2aba95de5ba93bb6c2394f11afdcf7c08af8",
    "v6/pools/p305/coverage.json": "3506ae7f6a1a5bbd0084f9531533d13632343827b8564fb8ed8d45d7b869f0af",
    "v5/evidence/b4/train.jsonl": "f8e17a24beb3d9bf6c817804d424a91be549ccaa4c8709c28f9b06e6467deadd",
    "v5/s1/train.jsonl": "fdd25d2bbd96da0e63737b289740716697a864e7f5f81bd2b6e8e8364c1c2a17",
}
GUARDS = {
    "v6/train_gate.py": "0d7d48ee2c94c826a9c4b3b652fdefa45bcfeccf1abb386a284044a887420b40",
    "contracts/validate_dataset.py": "3ec1bbfad02bf9e02bb779eec85aeb4b873fb597bdb31e29077c7e7cce6d2964",
    "contracts/leakage_index.json": "f2d6feac6d51c01df5cb5202733a6c4b9caf049f01f3d7acfdf52daa44afb2d1",
    "contracts/split_manifest.json": "166a7f93067eeb0ea26083f75edfd08020ca42cde0a1a1ed11551153ba275d2d",
    "datasets/v4_raw/bank52_exclusion_hashes.json": "001f64aa124ab63c575468adab94e92368c56f61ee6e36f6074cb16482b116fa",
}


def pin_inputs():
    require(__debug__, "train_gate requires enabled assertions")
    for path, expected in (INPUTS | GUARDS).items():
        require(sha256((ROOT / path).read_bytes()).hexdigest() == expected, "changed input " + path)
    for rel, prefix in (("v6/pools/p305", ()), ("v6/pools/p305t", ()), ("v5/s1", ("train",))):
        manifest = json.loads((ROOT / rel / "manifest.json").read_bytes())
        for key in prefix:
            manifest = manifest[key]
        require(manifest["sha256"] == INPUTS[rel + "/train.jsonl"], "source manifest mismatch")


def load(rel, expected):
    rows = [json.loads(line) for line in (ROOT / rel / "train.jsonl").read_bytes().splitlines()]
    require(len(rows) == len({r["id"] for r in rows}) == expected, "source size or ID mismatch")
    require(all(r["meta"]["split"] == "train" and r.get("split", "train") == "train"
                and r["meta"]["group_id"] and r["id"] for r in rows), "bad training identity")
    return rows


def rank(key):
    return sha256((SEED + "|" + key).encode()).digest()


def group(r):
    return r["kind"], r["meta"]["group_id"]


def replay():
    original = {r["id"]: r for r in load("v5/evidence/b4", 3200) if r["kind"] != "poem"}
    upstream = {r["id"]: r for r in load("v5/s1", 5408) if r["kind"] != "poem"}
    require(len(original) == 650 and all(upstream.get(i) == r for i, r in original.items()),
            "B4 replay no longer matches S1")
    permitted = {(group(r), r["meta"]["source"]) for r in original.values()}
    counts = Counter(group(r) for r in original.values())
    eligible = defaultdict(list)
    for rid, r in upstream.items():
        if rid not in original and (group(r), r["meta"]["source"]) in permitted:
            eligible[group(r)].append(r)
    extras = []
    for kind, n in EXTRA.items():
        groups = sorted((g for g in eligible if g[0] == kind), key=lambda g: (counts[g], rank(g[1])))
        require(len(groups) >= n, "insufficient same-source groups for " + kind)
        extras.extend(min(eligible[g], key=lambda r: rank(r["id"])) for g in groups[:n])
    require(len({group(r) for r in extras}) == 178, "expected 178 distinct replay groups")
    return list(original.values()) + extras


def poem_pairs():
    p = load("v6/pools/p305", 3072)
    t = load("v6/pools/p305t", 3072)
    by_id = {r["id"]: r for r in p}
    titles, fragments, names = {}, defaultdict(list), defaultdict(list)
    for r in p:
        if r["kind"] != "poem":
            continue
        gid = r["meta"]["group_id"]
        if r["meta"]["mode"] == "title":
            require(gid not in titles, "duplicate full title")
            titles[gid] = r
        else:
            require(r["meta"]["mode"] == "fragment", "bad cue mode")
            fragments[gid].append(r)
    for r in t:
        if r["kind"] == "poem" and r["meta"]["mode"] == "name":
            source = by_id[r["id"].removeprefix("title_")]
            require(group(r) == group(source) and cue(r) == cue(source), "P305T source mismatch")
            names[r["meta"]["group_id"]].append(r)
        else:
            require(by_id.get(r["id"]) == r, "modified P305T source")
    coverage = json.loads((ROOT / "v6/pools/p305/coverage.json").read_bytes())
    texts = {sha256(r["target"].encode()).hexdigest(): len(r["target"]) for r in titles.values()}
    require(len(titles) == len(texts) == len(coverage) == 305
            and texts == {r["full_text_hash"]: r["chars"] for r in coverage}, "coverage drift")
    for gid, title in titles.items():
        require(len(fragments[gid]) == 7 and len(names[gid]) == 4, "unbalanced source group")
        # Six distinct cues per pair. Minimize cue-length differences; use a seeded tie order.
        ordered = sorted(names[gid], key=lambda r: rank(r["id"]))
        a, b = min(combinations(ordered, 2), key=lambda x: abs(len(cue(x[0])) - len(cue(x[1]))))
        others = [r for r in fragments[gid] if cue(r) not in (cue(a), cue(b))]
        require(len(others) == 5, "missing or duplicated cue")
        others.sort(key=lambda r: rank(r["id"]))
        sizes = [len(cue(r)) for r in others]
        i, j, k, l = min(permutations(range(5), 4),
                         key=lambda q: abs(sizes[q[0]] - sizes[q[1]]) + abs(sizes[q[2]] - sizes[q[3]]))
        yield title, title
        yield a, b
        yield others[i], others[j]
        yield others[k], others[l]


def gate(rows):
    from train_gate import Checks
    guard = Checks()
    # The shared train gate consumes hashed prompts, n-grams, and images. Add its sibling
    # object-entity and private-clue fingerprints from the same pinned, redacted index.
    obj = json.loads((ROOT / "contracts/leakage_index.json").read_bytes())["object_index"]
    require(len(obj) > 0, "missing object fingerprints")
    guard.e[1].extend((i, k, set(a)) for i, k, a in obj)
    for index, row in enumerate(rows):
        require(guard.admit(row, S1), f"frozen, duplicate or invalid record at train offset {index}")
    require(len(guard.ids) == len(guard.pt) == len(rows), "gate coverage mismatch")


def build_files(tag, rows):
    summary, images = summarize(rows)
    files = {"verify.py": (OUT / "verify.py").read_bytes()}
    for rel, digest in images.items():
        data = image_path(S1, rel).read_bytes()
        require(sha256(data).hexdigest() == digest, "source image checksum mismatch")
        files[rel] = data
    gate(rows)
    data = b"".join((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for r in rows)
    info = dict(tag=tag, seed=SEED, regime="public305_known_text_not_title_holdout",
                split="train", summary=summary, input_sha256=INPUTS, gate_sha256=GUARDS,
                replay=dict(b4_original=650, s1_same_group_and_source=EXTRA),
                treatment="alternate disjoint fragments, fixed title, targets, replay and slot order",
                gate=dict(checked=len(rows), rejected=0, object_index=True, evaluation_records=0),
                train_sha256=sha256(data).hexdigest(), dataset_sha256=dataset_digest(data, images))
    files["train.jsonl"] = data
    files["manifest.json"] = (json.dumps(info, indent=2, sort_keys=True) + "\n").encode()
    files["manifest.sha256"] = "".join(sha256(b).hexdigest() + "  " + n + "\n"
                                        for n, b in sorted(files.items())).encode()
    return files


def pack(tag, files):
    stream = BytesIO()
    with ZipFile(stream, "w", ZIP_STORED) as z:
        for name, data in sorted(files.items()):
            entry = ZipInfo(tag + "/" + name, (1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, data)
    return stream.getvalue()


def ensure(path, data, readonly):
    if not readonly and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    require(path.read_bytes() == data, "changed output " + path.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="rebuild in memory and compare all bytes")
    args = parser.parse_args()
    pin_inputs()
    sys.path.insert(0, str(ROOT / "v6"))
    pairs = list(poem_pairs()) + [(r, r) for r in replay()]
    pairs.sort(key=lambda pair: rank("slot|" + pair[0]["id"]))
    left, right = map(list, zip(*pairs))
    paired(left, right)
    for tag, rows in (("gen2_a", left), ("gen2_b", right)):
        files = build_files(tag, rows)
        for name, data in files.items():
            ensure(OUT / tag / name, data, args.verify)
        require(verify(OUT / tag) == rows, "independent verification failed")
        archive = pack(tag, files)
        ensure(OUT / (tag + ".zip"), archive, args.verify)
        with ZipFile(BytesIO(archive)) as z:
            require(z.testzip() is None and z.namelist() == [tag + "/" + f for f in sorted(files)],
                    "incomplete archive")
        print(json.dumps(dict(pool=tag, zip_bytes=len(archive), zip_sha256=sha256(archive).hexdigest(),
                              train_sha256=sha256(files["train.jsonl"]).hexdigest(),
                              summary=json.loads(files["manifest.json"])["summary"])), flush=True)


if __name__ == "__main__":
    main()
