"""Offline audit of the exact B2 package. No model inference and no training split assigned."""

from pathlib import Path
from collections import Counter
import hashlib, json, sys, re, zipfile, tempfile
from PIL import Image
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
V5 = HERE.parent
ROOT = V5.parent
sys.path[:0] = [str(ROOT), str(V5)]
from pool import vd, hit, exclusions, PINNED, pp, row
from harness.sandbox import SandboxPool
from harness.arc_cpu_solver import solve_arc_cpu

SHA256 = "aa09d42bcff647430f95cdbcbab8146ede6d2cb08adb568fe0e1373ef71a6cbe"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def nbr(i, j):
    return {(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)}


def blocks(cells):
    left = set(cells)
    while left:
        block = {left.pop()}
        edge = block
        while edge:
            edge = set().union(*(nbr(*p) for p in edge)) & left
            left -= edge
            block |= edge
        yield block


def reference(n, g, wrong=False):
    """Reconstruct both rules from the natural-language specification, never from the label."""
    h, w = len(g), len(g[0])
    if n <= 6:
        H = h // 2 if n in (2, 4) else h
        W = w // 3 if n == 3 else w if n in (2, 4) else w // 2

        def cell(i, j):
            a = g[i][j]
            if n == 1:
                r = g[i][W + 1 :]
                return a if (r[j] if wrong else sum(r[max(0, j - 1) : j + 2])) else 0
            if n == 2:
                b = g[-1 - i][j]
                if a and b:
                    return 0 if wrong or a == b else 8
                return max(a, b)
            if n == 3:
                b, c = g[i][W + 1 + j], g[i][2 * W + 2 + j]
                if not c:
                    return a if b else 0
                return (a or b) if wrong or not (a and b) else 0
            if n == 4:
                cnt = sum(r[j] != 0 for r in g[H + 1 :])
                return 8 if a and (cnt if wrong else cnt % 2) else a
            if n == 5:
                hor = 0 < j < W - 1 and g[i][j - 1] and g[i][j + 1]
                vert = 0 < i < H - 1 and g[i - 1][j] and g[i + 1][j]
                return a or (g[i][W + 1 + j] if hor or (vert and not wrong) else 0)
            return 0 if a else (g[i][W + 1 + j] if wrong else g[j][W + 1 + i])

        return [[cell(i, j) for j in range(W)] for i in range(H)]
    if n <= 12:
        out = [r[:] for r in g]
        colored = {(i, j): v for i, r in enumerate(g) for j, v in enumerate(r) if v}
        for c in set(colored.values()) - ({5} if n == 9 else set()):
            points = {p for p, v in colored.items() if v == c}
            for block in blocks(points):
                rows, cols = (set(t) for t in zip(*block))
                ink = set()
                if n == 7 and len(block) == 1:
                    i, j = next(iter(block))
                    if wrong or any((i + u, j + v) in points for u in (-1, 1) for v in (-1, 1)):
                        ink = block
                if n == 8:
                    for i, j in block:
                        ns = nbr(i, j) & block
                        if len(ns) == 1:
                            u, v = ns.pop()
                            if wrong or any(r != i and s != j for r, s in nbr(u, v) & block):
                                ink.add((i, j))
                if n == 9:
                    marks = {p for t in block for p in nbr(*t) if colored.get(p) == 5}
                    if len(marks) == 1 or (wrong and marks):
                        ink = block
                if n == 10:
                    assert len(rows) == 1
                    if wrong or len(block) % 2:
                        ink = {sorted(block)[(len(block) - 1) // 2]}
                if n == 11 and len(block) == 3 and (wrong or min(len(rows), len(cols)) > 1):
                    ink = block
                if n == 12 and (wrong or len(block) == 4):
                    for i, j in block:
                        sq = {(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)}
                        if sq <= block:
                            ink |= sq
                for i, j in ink:
                    out[i][j] = 8
        return out

    def recolor(i, j, v):
        if v == 0:
            return 0
        if n == 13:
            return next((b for a, b, t in zip(*g[:3]) if a == v and (wrong or t == 9)), v)
        if n == 14:
            return g[0][j] if wrong else Counter(r[j] for r in g[:3]).most_common(1)[0][0]
        if n == 15:
            for _ in range(1 if wrong else 2):
                if v in g[0]:
                    v = g[1][g[0].index(v)]
            return v
        if n == 16:
            return g[i][0] if v == 9 or wrong else g[0][j]
        if n == 17:
            k = g[0].index(9)
            return g[1][0 if wrong else (k + 1) % w] if g[1][k] == v else v
        return g[0][j if wrong else max(k for k in range(j + 1) if g[1][k] == 9)]

    top = 4 if n in (13, 14) else 2 if n == 16 else 3
    return [[recolor(i, j, g[i][j]) for j in range(2 if n == 16 else 0, w)] for i in range(top, h)]


def math_value(n, grid, side):
    blue = {(i, j) for i, r in enumerate(grid) for j, v in enumerate(r) if v}
    h, w = len(grid), len(grid[0])
    if n == 2:
        holes = list(blocks({(i, j) for i in range(h) for j in range(w)} - blue))
        assert len(holes) == 2 and len(holes[0]) != len(holes[1])
        blue |= max(holes, key=len)
    if n == 3:
        blue |= {(i, 2 * w - 1 - j) for i, j in blue}
    if n == 4:
        blue |= {(h + j, h - 1 - i) for i, j in blue}
    if n == 5:
        blue = {p for p in blue if len(nbr(*p) & blue) != 1}
        return side * sum(len(nbr(*p) & blue) for p in blue) // 2
    boundary = sum(len(nbr(*p) - blue) for p in blue)
    return side * (boundary + (2 * len(list(blocks(blue))) if n == 6 else 0))


def calc(n, d):
    body = "g='" + " ".join("".join(map(str, row)) for row in d["grid"]) + "'.split()\n"
    if n == 3:
        body += "g=[r+r[::-1] for r in g]\n"
    if n == 4:
        body += "g=g+list(zip(*g[::-1]))\n"
    body += (
        "s={i+j*1j for i,r in enumerate(g) for j,x in enumerate(r) if x=='"
        + ("0" if n == 2 else "1")
        + "'}\nd=1,-1,1j,-1j\n"
    )
    if n in (2, 6):
        h, w = len(d["grid"]), len(d["grid"][0])
        flat = " ".join("".join(map(str, row)) for row in d["grid"])
        target = 0 if n == 2 else 1
        body = f"s={{i for i,x in enumerate('{flat}') if x=='{target}'}}\nd=1,-1,{w+1},-{w+1}\nb=[]\nwhile s:\n q=[s.pop()]\n for x in q:a={{x+t for t in d}}&s;q+=a;s-=a\n b+=[q]\n"
        if n == 2:
            body = (
                body.replace(
                    body.splitlines()[0],
                    "s=" + str({i for i, x in enumerate(flat) if x == "0"}).replace(", ", ","),
                )
                + "s=min(b,key=len)\n"
            )
            term = f"2*({w}+{h})+sum(x+t not in s for x in s for t in d)"
        else:
            term = "sum(2+sum(x+t not in q for x in q for t in d) for q in b)"
        return body + f"result={d['side_cm']}*({term})"
    if n == 5:
        body += "s={x for x in s if sum(x+t in s for t in d)!=1}\n"
        term = "sum(x+t in s for x in s for t in (1,1j))"
    else:
        term = "sum(x+t not in s for x in s for t in d)"
    return body + "result=" + str(d["side_cm"]) + "*(" + term + ")"


def audit(path):
    assert __debug__ and sha(path.read_bytes()) == SHA256
    for fn in ("harness/arc_cpu_solver.py", "harness/sandbox.py"):
        assert (ROOT / fn).read_bytes() == (V5 / "evidence/candidate_v5_B4E2" / fn).read_bytes()
    f = ROOT / "contracts/leakage_index.json"
    idx = json.loads(f.read_text("utf8"))
    assert idx["version"] == 3 and set(idx["sources"]) == {"local", "remote"}
    assert idx["manifest_sha256"] == sha((ROOT / "contracts/split_manifest.json").read_bytes())
    ph, ih = set(idx["prompt_hashes"]), set(idx["image_hashes"])
    ng = [(i, k, set(s)) for i, k, s in idx["ngram_index"]]
    assert ph and ih and ng
    bank = ROOT / "datasets/v4_raw/bank52_exclusion_hashes.json"
    assert sha(bank.read_bytes()) == PINNED["v4_raw/bank52_exclusion_hashes.json"]
    ex = exclusions(json.loads(bank.read_text("utf8")))
    tok = Tokenizer.from_file(str(V5 / "evidence/candidate_v5_B4E2/model/tokenizer.json"))

    def tokens(code):
        return len(tok.encode(code, add_special_tokens=False).ids) + 1

    prior_images = set()
    prior_pics = {}
    prior_pt = set()
    for source in [
        "",
        "pictures",
        "symbols",
        "geometry",
        "cast",
        "s1",
        "s2",
        "s3",
        "rules",
        "extra60",
        "b4",
        "b5",
        "replay",
        "q4_text",
    ]:
        for split in ["train", "dev", "check"]:
            data = V5 / source / (split + ".jsonl")
            if not data.exists():
                continue
            for line in data.read_text("utf8").splitlines():
                r = json.loads(line)
                prior_pt.add((r["prompt"], r["target"]))
                if r.get("image"):
                    prior_images.add(r["meta"].get("image_sha256"))
                if r["kind"] == "picture":
                    prior_pics.setdefault(vd.normalize_entity(r["target"]), set()).add(split)
    group_count = Counter()
    pictures = {}
    result = {
        "source_sha256": SHA256,
        "status": "review_only",
        "arc": [],
        "math": [],
        "picture": [],
        "flags": [],
    }
    seen, pt, pix = set(), set(), set()
    checked = Counter()
    compact = []
    with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory() as temp, SandboxPool(1) as sb:
        root = Path(temp)
        entries = z.namelist()
        assert len(entries) == len(set(entries)) == 19 and z.testzip() is None
        data = [json.loads(l) for l in z.read("items.jsonl").decode("utf-8-sig").splitlines()]
        assert len(data) == len({r["id"] for r in data}) == 30
        assert Counter(r["kind"] for r in data) == dict(arc=18, picture=6, math=6)
        for entry in entries:
            if entry == "items.jsonl":
                continue
            assert re.fullmatch(r"images/lm5b2_(picture|math)_0[1-6](_variant)?\.png", entry)
            raw = z.read(entry)
            sig = vd.pixel_hash(raw)
            assert sha(raw) not in prior_images and sig not in pix
            assert sig not in ih and sha(raw) not in ih
            pix.add(sig)
            (root / entry).parent.mkdir(exist_ok=True)
            (root / entry).write_bytes(raw)
        for r in data:
            kind, m, rid = r["kind"], r["meta"], r["id"]
            n = int(rid[-2:])
            group_count[r["group_id"]] += 1

            def screen(prompt, target, image=""):
                rec = row(kind, r["group_id"], prompt, target, image, origin_id=rid)
                errors = vd.validate_record(rec, 1, root, ph, ng, seen, pt, eval_image_hashes=ih)
                if errors or (prompt, target) in prior_pt or hit(rec, ex):
                    result["flags"].append([rid, rec["prefix"], "schema_or_overlap"])
                checked[rec["prefix"]] += 1

            if kind == "arc":
                train = m["examples"]
                other = m["private_checks"]
                cases = train + other + [dict(input=m["test_input"], output=r["answer"])]
                assert len({str(c["input"]) for c in cases}) == len(cases) == 9
                for item in cases:
                    assert reference(n, item["input"]) == item["output"], rid
                    for g in item["input"], item["output"]:
                        if pp.grid_to_compact(g).replace("\n", "") in ex["arc_grids"]:
                            result["flags"].append([rid, "grid", "overlap"])
                fails = [j for j, t in enumerate(train, 1) if reference(n, t["input"], True) != t["output"]]
                assert fails and fails[0] == m["counterexample"], (rid, fails)
                c = m["program"]
                ran = sb.run_arc_program(
                    c, [(i["input"], i["output"]) for i in train + other], m["test_input"]
                )
                assert ran["status"] == "done" and ran["test_output"] == r["answer"] and tokens(c) <= 256
                body = "根据输入输出示例推断变换规律。\n--Training Examples--\n"
                for j, t in enumerate(train):
                    body += f"--Example {j}--\nINPUT:\n{json.dumps(t['input'])}\nOUTPUT:\n{json.dumps(t['output'])}\n"
                body += "--Test Input--\n" + json.dumps(m["test_input"])
                screen(pp.build_arc_program_prompt(body), c)
                screen(pp.build_arc_grid_prompt(body), pp.grid_to_compact(r["answer"]))
                cpu = {}
                for cost in (50, 5000):
                    ans = solve_arc_cpu(
                        [(t["input"], t["output"]) for t in train], m["test_input"], budget_ms=cost
                    )
                    cpu[str(cost)] = (
                        "abstain" if ans is None else "correct" if ans["output"] == r["answer"] else "wrong"
                    )
                result[kind].append(
                    dict(
                        id=rid,
                        public=len(train),
                        extra=len(other),
                        test=1,
                        tokens=tokens(c),
                        family=m["family"],
                        first_counterexample=fails[0],
                        cpu_by_budget_ms=cpu,
                        wrong_rule_also_solves_test=reference(n, m["test_input"], True) == r["answer"],
                    )
                )
            elif kind == "math":
                assert (
                    sum(
                        a != b
                        for v, w in zip(m["grid"], m["variant"]["grid"], strict=True)
                        for a, b in zip(v, w, strict=True)
                    )
                    == 1
                )
                for d in (dict(m, image=r["image"], answer=r["answer"]), m["variant"]):
                    code = calc(n, d)
                    x, y = map(int, re.search(r"自\((\d+),(\d+)\)", d["scene"]).groups())
                    im = Image.open(root / d["image"]).convert("RGB")
                    cells = [
                        [
                            {(32, 121, 173): 1, (255, 255, 255): 0}[
                                im.getpixel((x + 39 + 78 * j, y + 39 + 78 * i))
                            ]
                            for j in range(len(rr))
                        ]
                        for i, rr in enumerate(d["grid"])
                    ]
                    answer = d["answer"]
                    assert cells == d["grid"] and math_value(n, cells, d["side_cm"]) == answer
                    for c in d["calc"], code:
                        res = sb.eval_math_calc(c)
                        assert res["status"] == "done" and res["result"] == answer
                    assert tokens(code) <= 160
                    screen("[MATH]\n" + r["prompt"], str(answer), d["image"])
                    screen(pp.build_math_calc_prompt(r["prompt"]), code, d["image"])
                    result[kind].append(
                        dict(
                            image=d["image"],
                            old=tokens(d["calc"]),
                            short=tokens(code),
                            answer=answer,
                            cells=sum(map(len, cells)),
                        )
                    )
                    compact.append(dict(group_id=r["group_id"], image=d["image"], target=code))
            else:
                labels = {vd.normalize_entity(x) for x in [r["answer"], *r["aliases"]]}
                if labels & ex["picture_answers"]:
                    result["flags"].append([rid, "alias", "overlap"])
                history = set().union(*(prior_pics.get(x, set()) for x in labels))
                if history & {"dev", "check"}:
                    result["flags"].append([rid, "old_diagnostic_label", "quarantine_pair"])
                screen(pp.build_picture_prompt(r["prompt"]), r["answer"], r["image"])
                pictures.setdefault(r["group_id"], []).append(r)
                result[kind].append(
                    dict(id=rid, group=r["group_id"], previous_answer_splits=sorted(history))
                )
        assert len(pictures) == 3 and all(
            len(pair) == 2
            and pair[0]["answer"] != pair[1]["answer"]
            and pair[0]["prompt"] == pair[1]["prompt"]
            for pair in pictures.values()
        )
    result.update(images=len(pix), source_groups=len(group_count), screened=checked)
    (HERE / "math_short.jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in compact), "utf8"
    )
    (HERE / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf8")
    print("Screened", checked, "Flags", result["flags"])
    print("First counterexamples", Counter(r["first_counterexample"] for r in result["arc"]))
    print("Weak tests", [r["id"] for r in result["arc"] if r["wrong_rule_also_solves_test"]])
    print(
        "Old picture labels",
        [(r["id"], r["previous_answer_splits"]) for r in result["picture"] if r["previous_answer_splits"]],
    )
    print("Math", sum(d["cells"] for d in result["math"]), [d["short"] for d in result["math"]])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Re-run without optimization for assertions")
    audit(Path(sys.argv[1]))
