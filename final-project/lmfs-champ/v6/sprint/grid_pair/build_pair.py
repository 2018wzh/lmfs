"""Build the original-script vs explicit-grid trial. Only local train inputs are used."""
from collections import Counter, defaultdict
from fractions import Fraction
import inspect
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from PIL import Image

HERE = Path(__file__).resolve().parent
SPRINT = HERE.parent
TEMPLATE = SPRINT / "teaching_pair"
sys.path.insert(0, str(TEMPLATE))
from prepare import BASE, ROOT, PINS, SEED, gate, rank, replay, sandbox, short
from verify import checksum_file, image_path, put, require, sha, summarize

ARMS = ("readable", "matrix")
SOURCES = {k: v for k, v in PINS.items() if k.startswith(("runtime/", "poetry/", "short_math/build"))}
SOURCES.update({
    "teaching_pair/prepare.py": "e46ca640300f87dcb1a26fb562d84f68ae83fe613f8a8585bf492fb771b418cd",
    "teaching_pair/verify.py": "874c8d4bbfcfd18057a52b1193b031521efef9ba6d90d99498d1d683538e96b4",
    "../new_geometry.py": "fa3dc5e647f589a9f2f798fbc48fb55c11e8967f09611a920bd6b2cb3cd28337",
})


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


def verifier():
    """Specialize the frozen teaching_pair verifier without changing the original."""
    source = (TEMPLATE / "verify.py").read_text("utf8")
    start, end = source.index("def check_pair("), source.index("def checksum_file(")
    text = source[:start] + inspect.getsource(check_pair) + "\n\n" + source[end:]
    return text.replace('ARMS = ("compact", "qwen4")', 'ARMS = ("readable", "matrix")').encode()


def observations(row):
    family = row["meta"]["family"]
    facts = short.facts(row)
    if family == "angular":
        return facts
    if family == "route":
        return facts[0]
    if family == "stack":
        h, w = len(facts), len(facts[0])
        with Image.open(short.DATA / row["image"]) as im:
            for i, line in enumerate(facts):
                for j, n in enumerate(line):
                    p = (int(220 + (j - w / 2) * 86) + 7, int(168 + (i - h / 2) * 86) + 7)
                    require(im.getpixel(p) == (246 - n * 13, 249 - n * 7, 250), "stack color mismatch")
        return facts
    blue, h, w = facts
    pitch = min(49, 255 // h, 433 // w)
    palette = {(62, 144, 210): 1, (249, 249, 248): 0}
    with Image.open(short.DATA / row["image"]) as im:
        grid = [[palette[im.getpixel((round(250 + (j + .5 - w / 2) * pitch),
                                       round(165 + (i + .5 - h / 2) * pitch)))]
                 for j in range(w)] for i in range(h)]
    require(sum(map(sum, grid)) == blue, "pixel count mismatch")
    return grid


def render(row, data, arm):
    family = row["meta"]["family"]
    if family == "angular":
        return f"result = 180 - {data[0]} - {data[1]}"
    first, body = row["target"].split("\n", 1)
    if arm == "readable":
        if family == "percent":
            first = f"blue = {sum(map(sum, data))}"
        else:
            first = first.partition("=")[0] + "=" + json.dumps(data, separators=(",", ":"))
        return first + "\n" + body
    # Preserve route and stack arithmetic. Only the observation layout and name change.
    grid = "grid = [\n" + ",\n".join("    " + json.dumps(r, separators=(",", ":")) for r in data) + "\n]\n"
    if family == "percent":
        return grid + "blue = sum(map(sum, grid))\nresult = 100 * blue / (len(grid) * len(grid[0]))"
    return grid + re.sub(r"\b(?:g|heights)\b", "grid", body)


def variants(family, data):
    if family == "angular":
        a, b = data
        return (a + 1, b - 1), (a + 1, b), -1
    changed = [r[:] for r in data]
    if family == "percent":
        # Exchanging a filled and an empty cell leaves the percentage invariant.
        coords = [(i, j) for i, line in enumerate(data) for j in range(len(line))]
        p, q = (next((i, j) for i, j in coords if data[i][j] == n) for n in (0, 1))
        stable = [r[:] for r in data]
        stable[p[0]][p[1]], stable[q[0]][q[1]] = 1, 0
        changed[p[0]][p[1]] = 1
        return stable, changed, Fraction(100, len(data) * len(data[0]))
    changed[0][0] += 1
    stable = [list(r) for r in zip(*data)] if family == "route" else [r + [0] for r in data]
    return stable, changed, 1


def reference(row, data):
    family = row["meta"]["family"]
    if family == "route":
        data = (data, "largest" in row["prompt"])
    if family == "percent":
        data = (sum(map(sum, data)), len(data), len(data[0]))
    return short.reference(family, data)


def math_pairs():
    rows = short.training_rows()
    tok = short.tokenizer()
    groups, sizes = defaultdict(list), defaultdict(list)
    pairs = []
    with sandbox.SandboxPool(1) as pool:
        for row in rows:
            family = row["meta"]["family"]
            data = observations(row)
            stable, changed, delta = variants(family, data)
            expected = Fraction(str(row["meta"]["answer"]))
            tests = [(data, expected), (stable, expected), (changed, expected + delta)]
            require(all(reference(row, x) == y for x, y in tests), "independent reference mismatch")
            groups[row["meta"]["group_id"]].append((expected, delta))
            item = dict(row, image="images/paired_calc/" + row["image"],
                        meta={k: x for k, x in row["meta"].items() if k != "answer"})
            pair = []
            for arm in ARMS:
                code = render(row, data, arm)
                require(arm != "readable" or code == row["target"], "original script drift")
                n = len(tok.encode(code, add_special_tokens=False).ids)
                require(n + 1 <= 160, "token overflow in " + family)
                sizes[arm].append(n)
                for x, y in tests:
                    require(short.execute(pool, render(row, x, arm)) == y, "sandbox mismatch")
                pair.append(dict(item, target=code))
            pairs.append(tuple(pair))
    require(len(groups) == 154 and all(len(g) == 2 and g[1][0] - g[0][0] == g[0][1]
                                        for g in groups.values()), "wrong transformed pair delta")
    report = dict(originals=308, complete_groups=154, changed_targets=224, angle_controls=84,
                  invariant_checks_per_arm=308, changed_checks_per_arm=308, executions=1848,
                  token_limit_including_eos=160, target_tokens={
                      k: dict(min=min(a), max=max(a), total=sum(a), mean=round(sum(a)/len(a), 3))
                      for k, a in sizes.items()})
    return pairs, report


def main():
    require(__debug__ and Path(sandbox.__file__).resolve() == SPRINT / "runtime/harness/sandbox.py",
            "enable assertions and use the pinned runtime")
    for path, digest in SOURCES.items():
        require(sha((SPRINT / path).read_bytes()) == digest, "changed training dependency " + path)
    guards = json.loads((BASE / "manifest.json").read_bytes())["gate_sha256"]
    for path, digest in guards.items():
        require(sha((ROOT / path).read_bytes()) == digest, "changed training gate")
    pairs, report = math_pairs()
    print(json.dumps(report, sort_keys=True), flush=True)
    pairs.extend((r, r) for r in replay(460))
    pairs.sort(key=lambda pair: rank("slot|" + pair[0]["id"]))
    pools = list(zip(*pairs))
    check_pair(*pools)
    files = {"verify.py": verifier()}
    entries = {}
    for arm, rows in zip(ARMS, pools):
        gate(rows)
        data = b"".join((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                        for r in rows)
        _, images, stats = summarize(data)
        manifest = dict(arm=arm, split="train", seed=SEED, **stats, screening=report,
                        input_sha256=SOURCES, records_sha256=short.RECORDS_HASH, tokenizer_sha256=short.TOKENIZER_HASH,
                        gate_sha256=guards, gate=dict(checked=len(rows), rejected=0, object_index=True,
                                                     evaluation_records=0))
        files[arm + "/train.jsonl"] = data
        files[arm + "/manifest.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
        for rel, digest in images.items():
            entries[arm + "/" + rel] = digest
            if rel.startswith("images/paired_calc/"):
                if arm == ARMS[0]:
                    files[arm + "/" + rel] = (short.DATA / Path(rel).name).read_bytes()
            else:
                require(sha(image_path(BASE, rel).read_bytes()) == digest, "changed replay image")
    entries.update({name: sha(data) for name, data in files.items()})
    files["manifest.sha256"] = checksum_file(entries)
    for name, data in files.items():
        put(HERE / name, data)
    subprocess.run([sys.executable, "-B", str(HERE / "verify.py"), "--gen2-a", str(BASE)], check=True)
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for name, data in sorted(files.items()):
            entry = ZipInfo("grid_pair/" + name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, data, compress_type=ZIP_DEFLATED)
    archive = buf.getvalue()
    put(HERE / "grid_pair.zip", archive)
    print(json.dumps(dict(zip_sha256=sha(archive), zip_bytes=len(archive))))


if __name__ == "__main__":
    main()
