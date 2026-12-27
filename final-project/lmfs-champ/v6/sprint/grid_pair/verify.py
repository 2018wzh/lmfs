"""Offline verification. Use --gen2-a /path/to/gen2_a to restore a delta package."""
from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
ARMS = ("readable", "matrix")
KINDS = {"math", "cast", "picture", "poem", "object", "arc", "code", "riddle"}
GEN2 = "397535cbec7c845af7984f895cf70308105d69545c25e1e193873675fa705b11"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return sha256(data).hexdigest()


def image_path(root, relative):
    parts = PurePosixPath(relative).parts
    require(len(parts) >= 3 and parts[0] == "images" and ".." not in parts
            and "/".join(parts) == relative and relative.endswith(".png")
            and not any(c in relative for c in "\\:\r\n"), "unsafe image path")
    p = root / relative
    require(p.resolve().is_relative_to(root.resolve() / "images") and not p.is_symlink(),
            "unexpected image link")
    return p


def put(path, data):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    require(path.is_file() and not path.is_symlink() and path.read_bytes() == data,
            "refusing to overwrite " + path.name)


def summarize(data):
    rows = [json.loads(line) for line in data.splitlines()]
    kinds = Counter(r["kind"] for r in rows)
    require(set(kinds) == KINDS and len(rows) == len({r["id"] for r in rows}) == 768,
            "wrong count, subject mix or repeated ID")
    images, pairs, groups, families = {}, set(), Counter(), Counter()
    replay = sha256()
    for r in rows:
        m = r["meta"]
        require(r["id"] and m["source"] and m["group_id"] and m["split"] == "train"
                and r.get("split", "train") == "train", "invalid train provenance")
        require(r["prompt"].startswith(r["prefix"]) and r["target"].strip(), "empty training value")
        key = (r["kind"], *(" ".join(r[t].split()).lower() for t in ("prompt", "target")))
        require(key not in pairs, "duplicate prompt and target")
        pairs.add(key)
        if r["image"]:
            require(r["image"] not in images, "repeated image path")
            images[r["image"]] = m["image_sha256"]
        if r["kind"] == "math":
            require(r["prefix"] == "[CALC]" and m["source"] == "v6_original" and "answer" not in m
                    and r["id"] == m["image_sha256"][:24]
                    and r["image"] == "images/paired_calc/" + r["id"] + ".png", "bad CALC identity")
            groups[(m["family"], m["group_id"])] += 1
            families[m["family"]] += 1
        else:
            replay.update(json.dumps(r, ensure_ascii=False, sort_keys=True).encode() + b"\n")
    require(set(groups.values()) == {2}, "incomplete transformed image group")
    require(len(set(images.values())) == len(images), "duplicate image bytes")
    digest = sha256(b"train.jsonl\0" + sha256(data).digest())
    for rel, checksum in sorted(images.items()):
        digest.update(rel.encode() + b"\0" + bytes.fromhex(checksum))
    stats = dict(rows=len(rows), kinds=kinds, images=len(images), complete_groups=len(groups),
                 families=families, replay_sha256=replay.hexdigest(), train_sha256=sha(data),
                 dataset_sha256=digest.hexdigest())
    return rows, images, stats


def check_pair(left, right):
    """This function is also embedded in the portable offline verifier."""
    import ast

    families = Counter()
    for x, y in zip(left, right, strict=True):
        if x["kind"] != "math":
            require(x == y, "different replay content or order")
            continue
        family = x["meta"]["family"]
        families[family] += 1
        require(dict(x, target=y["target"]) == y, "misaligned CALC pair")
        if family == "angular":
            require(x == y, "angle control changed")
            continue
        require(x["target"] != y["target"], "missing treatment")
        first = ast.parse(y["target"]).body[0]
        require(isinstance(first, ast.Assign) and len(first.targets) == 1
                and isinstance(first.targets[0], ast.Name) and first.targets[0].id == "grid",
                "missing observation matrix")
        grid = ast.literal_eval(first.value)
        require(type(grid) is list and grid and type(grid[0]) is list and grid[0]
                and all(type(row) is list and len(row) == len(grid[0])
                        and all(type(n) is int for n in row) for row in grid), "invalid matrix")
        original = ast.parse(x["target"]).body
        if family == "percent":
            shape = original[1].value.right
            require((len(grid), len(grid[0])) == (shape.left.value, shape.right.value)
                    and set(n for row in grid for n in row) == {0, 1}
                    and sum(map(sum, grid)) == original[0].value.value, "wrong blue-cell matrix")
        else:
            require(grid == ast.literal_eval(original[0].value), "changed observations")
    require(families == {"angular": 84, "percent": 48, "stack": 88, "route": 88},
            "incorrect math coverage")


def checksum_file(entries):
    return "".join(h + "  " + path + "\n" for path, h in sorted(entries.items())).encode()


def verify(root, base=None):
    entries = {"verify.py": sha((root / "verify.py").read_bytes())}
    arms = []
    pending = []
    if base is not None:
        origin = (base / "train.jsonl").read_bytes()
        require(sha(origin) == GEN2, "gen2_a identity mismatch")
        replay = {r["id"]: r for r in map(json.loads, origin.splitlines())}
    for tag in ARMS:
        d = root / tag
        manifest_bytes = (d / "manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        data = (d / "train.jsonl").read_bytes()
        rows, images, stats = summarize(data)
        require(manifest["arm"] == tag and manifest["split"] == "train"
                and all(manifest[k] == v for k, v in stats.items()), "manifest drift")
        require(manifest["gate"]["checked"] == len(rows) and not manifest["gate"]["rejected"],
                "missing admission checks")
        entries[tag + "/manifest.json"] = sha(manifest_bytes)
        entries[tag + "/train.jsonl"] = stats["train_sha256"]
        if base is not None:
            require(all(r == replay.get(r["id"]) for r in rows if r["kind"] != "math"),
                    "replay differs from gen2_a")
        for rel, expected in images.items():
            entries[tag + "/" + rel] = expected
            dest = image_path(d, rel)
            if not dest.exists() and base is not None:
                src = image_path(root / ARMS[0] if rel.startswith("images/paired_calc/") else base, rel)
                require(src.is_file() and sha(src.read_bytes()) == expected, "missing or changed source image")
                pending.append((src, dest))
        arms.append((rows, images, stats))
    require(checksum_file(entries) == (root / "manifest.sha256").read_bytes(), "file list mismatch")
    check_pair(arms[0][0], arms[1][0])
    require(arms[0][1] == arms[1][1], "image map mismatch")
    for src, dest in pending:
        put(dest, src.read_bytes())
    for tag in ARMS:
        d = root / tag
        expected_files = set(arms[0][1]) | {"train.jsonl", "manifest.json"}
        require({p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()} == expected_files,
                "incomplete pool or extra files")
        for rel, expected in arms[0][1].items():
            require(sha(image_path(d, rel).read_bytes()) == expected, "incorrect image")
    return {tag: arm[2] for tag, arm in zip(ARMS, arms)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gen2-a", type=Path, help="verified gen2_a root containing train.jsonl and images/")
    args = parser.parse_args()
    print(json.dumps(verify(HERE, args.gen2_a), sort_keys=True))
