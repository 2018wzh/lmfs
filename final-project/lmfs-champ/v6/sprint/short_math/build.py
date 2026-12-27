"""Rebuild and execute compact CALC targets using only original training facts.

No model or bank is loaded. Labels are checked only after constructing a program.
Run with -B, and pass --check for a read-only comparison against frozen outputs.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from PIL import Image
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent / "runtime"
V6 = HERE.parents[1]
DATA = V6 / "diagrams"
RECORDS_HASH = "ce9125cebfaa3f96ece4c47c5bf344eab4e75391cea9cd67126918293587c660"
TOKENIZER_HASH = "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4"
COUNTS = {"angular": 84, "percent": 48, "stack": 88, "route": 88}

sys.path.insert(0, str(RUNTIME))
from harness import sandbox


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tokenizer():
    path = V6.parent / "v5/evidence/candidate_v5_B4E2/model/tokenizer.json"
    if path.is_file():
        raw = path.read_bytes()
    else:
        with zipfile.ZipFile(V6.parents[1] / "LMFS_V6_p305t_title_runtime_evidence.zip") as z:
            raw = z.read("runtime/model/tokenizer.json")
    assert digest(raw) == TOKENIZER_HASH
    tok = Tokenizer.from_str(raw.decode("utf8"))
    assert len(tok.encode("<|im_end|>", add_special_tokens=False).ids) == 1
    return tok


def training_rows():
    raw = (DATA / "records.jsonl").read_bytes()
    assert digest(raw) == RECORDS_HASH
    rows = [json.loads(line) for line in raw.splitlines()]
    assert Counter(r["meta"]["family"] for r in rows) == COUNTS
    assert len({r["id"] for r in rows}) == len(rows) == 308
    for r in rows:
        meta = r["meta"]
        assert meta["split"] == "train" and meta["source"] == "v6_original"
        assert r["kind"] == "math" and r["prefix"] == "[CALC]"
        assert r["id"] == meta["image_sha256"][:24] and r["image"] == r["id"] + ".png"
        assert digest((DATA / r["image"]).read_bytes()) == meta["image_sha256"]
    return rows


def facts(row):
    """Recover only parameters written by new_geometry.py, never the answer field."""
    family = row["meta"]["family"]
    body = ast.parse(row["target"]).body
    first = body[0].value
    if family == "angular":
        return (first.left.right.value, first.right.value)
    if family == "percent":
        shape = body[1].value.right
        h, w = shape.left.value, shape.right.value
        # The renderer supplies the dimensions, grid center, pitch and palette.
        size = min(49, 255 // h, 433 // w)
        with Image.open(DATA / row["image"]) as im:
            blue = sum(im.getpixel((round(250 + (j + .5 - w / 2) * size),
                                    round(165 + (i + .5 - h / 2) * size))) == (62, 144, 210)
                       for i in range(h) for j in range(w))
        assert blue == first.value
        return blue, h, w
    grid = ast.literal_eval(first)
    assert grid and grid[0] and all(len(r) == len(grid[0]) for r in grid)
    assert all(type(x) is int for r in grid for x in r)
    if family == "stack":
        return grid
    assert family == "route"
    biggest = "largest" in row["prompt"]
    assert biggest != ("smallest" in row["prompt"])
    return grid, biggest


def single_digits(grid):
    return all(type(x) is int and 0 <= x <= 9 for r in grid for x in r)


def compact(family, data):
    """Use literals for observations only. A common rule computes each result."""
    if family == "angular":
        return "result=180-sum(" + json.dumps(list(data), separators=(",", ":")) + ")"
    if family == "percent":
        blue, h, w = data
        return f"result=100*{blue}/({h}*{w})"
    if family == "stack":
        if single_digits(data):
            heights = "".join(str(x) for row in data for x in row)
            return f"result=sum(map(int,'{heights}'))"
        return "result=sum(map(sum," + json.dumps(data, separators=(",", ":")) + "))"
    if family != "route":
        raise ValueError(family)
    grid, biggest = data
    op = "max" if biggest else "min"
    if single_digits(grid):
        packed = " ".join("".join(map(str, row)) for row in grid)
        rows, values = f"'{packed}'.split()", "map(int,r)"
    else:
        rows, values = json.dumps(grid, separators=(",", ":")), "r"
    # d is the previous row. t is the prefix of this row. The empty list of
    # predecessors occurs exactly once, at the top-left cell.
    return (f"d=[]\nfor r in {rows}:\n t=[]\n for j,x in enumerate({values}):\n"
            f"  t.append(x+{op}(t[-1:]+d[j:j+1] or [0]))\n d=t\nresult=d[-1]")


def cap(family, data):
    """Total response budget including one end token, based only on input shape."""
    if family in ("angular", "percent"):
        return 16
    if family == "stack":
        return 24 if single_digits(data) and sum(map(len, data)) <= 12 else 160
    if family == "route":
        grid, _ = data
        if single_digits(grid) and len(grid) == len(grid[0]):
            return {3: 72, 4: 80, 5: 96}.get(len(grid), 160)
    return 160


def reference(family, data):
    """Cross-check using complementary area, explicit layers and path enumeration."""
    if family == "angular":
        return 180 - sum(data)
    if family == "percent":
        blue, h, w = data
        return 100 - Fraction(100 * (h * w - blue), h * w)
    if family == "stack":
        return sum(1 for r in data for height in r for _ in range(height))
    assert family == "route"
    grid, biggest = data
    h, w = len(grid), len(grid[0])
    steps = range(h + w - 2)
    paths = []
    for down in combinations(steps, h - 1):
        i = j = 0
        total = grid[0][0]
        for s in steps:
            if s in down:
                i += 1
            else:
                j += 1
            total += grid[i][j]
        paths.append(total)
    return (max if biggest else min)(paths)


def variants(family, data):
    """Return an invariant input, a changed input, and its exact expected delta."""
    if family == "angular":
        a, b = data
        return (a // 2, a - a // 2, b), (a + 1, b), -1
    if family == "percent":
        blue, h, w = data
        assert blue < h * w
        return (2 * blue, h, 2 * w), (blue + 1, h, w), Fraction(100, h * w)
    if family == "stack":
        changed = [r[:] for r in data]
        changed[0][0] += 10
        return [r + [0] for r in data], changed, 10
    grid, biggest = data
    changed = [r[:] for r in grid]
    changed[-1][-1] += 10
    return ([list(r) for r in zip(*grid)], biggest), (changed, biggest), 10


def execute(pool, source):
    assert sandbox.check_ast_compliance(source) is None
    nodes = list(ast.walk(ast.parse(source)))
    assert any(isinstance(n, (ast.BinOp, ast.Call)) for n in nodes)
    assert not any(isinstance(n, (ast.While, ast.Try, ast.ClassDef, ast.With))
                   or isinstance(n, ast.Name) and n.id.startswith("_") for n in nodes)
    result = pool.eval_math_calc(source, timeout_s=1.5)
    assert result["status"] == "done", result["status"]
    return Fraction(str(result["result"]))


def summarize(checks):
    n = len(checks)
    out = dict(n=n, original_executed=sum(r["original_status"] == "done" for r in checks),
               compact_executed=sum(r["compact_status"] == "done" for r in checks),
               labels_matched=sum(r["label_match"] for r in checks),
               invariant_ok=sum(r["invariant_ok"] for r in checks),
               changed_ok=sum(r["changed_ok"] for r in checks),
               changed_inputs=len({r["changed_hash"] for r in checks}))
    for name in ("original", "compact"):
        sizes = sorted(r[name + "_tokens"] for r in checks)
        out[name] = dict(code_tokens=sum(sizes), min=sizes[0], max=sizes[-1],
                         p95=sizes[(95*n-1)//100], mean=round(sum(sizes)/n, 2),
                         within_160=sum(s <= 160 for s in sizes),
                         within_160_including_stop=sum(s + 1 <= 160 for s in sizes))
    out["caps"] = dict(sorted(Counter(r["cap"] for r in checks).items()))
    out["within_cap_including_stop"] = sum(r["compact_tokens"] + 1 <= r["cap"] for r in checks)
    out["allocated_tokens"] = sum(r["cap"] for r in checks)
    out["fixed_160_tokens"] = 160 * n
    return out


def lines(rows):
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                   for r in rows).encode("utf8")


def build():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled for dataset verification")
    assert Path(sandbox.__file__).resolve() == RUNTIME / "harness/sandbox.py"
    rows, tok = training_rows(), tokenizer()
    checks, targets, groups = [], [], defaultdict(list)
    with sandbox.SandboxPool(1) as pool:
        for row in rows:
            family = row["meta"]["family"]
            data = facts({"target": row["target"], "prompt": row["prompt"],
                          "image": row["image"], "meta": {"family": family}})
            code = compact(family, data)
            budget = cap(family, data)
            old_len, length = (len(tok.encode(s, add_special_tokens=False).ids)
                               for s in (row["target"], code))
            assert length + 1 <= budget <= 160
            unchanged, changed, delta = variants(family, data)
            changed_code = compact(family, changed)
            assert changed_code != code and delta != 0
            original = execute(pool, row["target"])
            short = execute(pool, code)
            invariant = execute(pool, compact(family, unchanged))
            perturbed = execute(pool, changed_code)
            label_ok = original == short == reference(family, data) == Fraction(str(row["meta"]["answer"]))
            invariant_ok = invariant == short == reference(family, unchanged)
            changed_ok = perturbed == short + delta == reference(family, changed)
            assert label_ok and invariant_ok and changed_ok, row["id"]
            group = row["meta"]["group_id"]
            groups[group].append((short, data))
            checks.append(dict(id=row["id"], family=family, group=group, cap=budget,
                               original_tokens=old_len, compact_tokens=length,
                               compact_hash=digest(code.encode()), changed_hash=digest(changed_code.encode()),
                               original_status="done", compact_status="done", label_match=label_ok,
                               invariant_ok=invariant_ok, changed_ok=changed_ok))
            meta = dict(row["meta"], program_source="generator_facts_compact_v1",
                        target_tokens=length, max_output_tokens=budget)
            targets.append(dict(row, target=code, meta=meta))
    assert len(groups) == 154
    for group, members in groups.items():
        (first, data), (second, _) = members
        family = group.split(":")[1]
        delta = -1 if family == "angular" else Fraction(100, data[1]*data[2]) if family == "percent" else 1
        assert second - first == delta
    train, audit = lines(targets), lines(checks)
    report = dict(scope="308 original training records with known generator facts. No image model or test set.",
                  records_sha256=RECORDS_HASH, tokenizer_sha256=TOKENIZER_HASH,
                  sandbox_sha256=digest(Path(sandbox.__file__).read_bytes()),
                  train_sha256=digest(train), checks_sha256=digest(audit),
                  image_root_from_output="../../diagrams", end_tokens=1,
                  paired_delta_ok=len(groups), executions=4*len(rows), overall=summarize(checks),
                  families={f: summarize([r for r in checks if r["family"] == f]) for f in COUNTS})
    return {"train.jsonl": train, "checks.jsonl": audit,
            "summary.json": (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf8")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify outputs without writing files")
    args = parser.parse_args()
    files = build()
    for name, content in files.items():
        path = HERE / name
        if args.check:
            assert path.read_bytes() == content, f"{name} does not match the recomputation"
        else:
            path.write_bytes(content)
    print(json.dumps(json.loads(files["summary.json"])["overall"]))


if __name__ == "__main__":
    main()
