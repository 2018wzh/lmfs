"""Build a train-only, slot-matched compact vs Qwen4 Python dataset and a delta ZIP."""
import ast
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from verify import ARMS, GEN2, HERE, KINDS, check_pair, checksum_file, image_path, put, require, sha, summarize, verify

SPRINT = HERE.parent
V6 = SPRINT.parent
ROOT = V6.parent
BASE = SPRINT / "poetry/gen2_a"
SEED = "paired-calc-qwen4-v1"
PINS = {
    "short_math/train.jsonl": "31a54c76011cb3caaad36fc3c2ba6c2858872b32a00e5835982ba893033c47c8",
    "short_math/build.py": "1d2cab30d6e5301554d37ef0fb802505dfdaa06973227ae7ca75e08c82cc877f",
    "budget_v2_outputs.jsonl": "ae1c3a493fea609ae090a14e24d5d933a8e322a3f2ee628d681023a1f902d6c3",
    "poetry/gen2_a/train.jsonl": GEN2,
    "poetry/gen2_a/manifest.json": "748ee2d0f7ba40b0ed623a318f32859312463fadadc6851cf48618ae2ca7562a",
    "runtime/harness/sandbox.py": "359fb27e777c8812752fe9b1afbbda65567581f9d2d67264c9f5f5b45fa5d3a8",
    "runtime/contracts/prompt_protocol.py": "0a804d5648cae2dc8429df2682b38631ef6207494ed1f31c8b8a2de7f2362473",
}
sys.path[:0] = [str(SPRINT / "runtime"), str(SPRINT), str(V6)]
from short_math import build as short
from contracts.prompt_protocol import strip_markdown_fences
from harness import sandbox


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def rank(value):
    return sha256((SEED + "|" + value).encode()).digest()


def mutations(tree, family, facts):
    """Perturb a real observation. Never use a gold value to choose the replacement."""
    nodes = list(ast.walk(tree))
    if family in ("angular", "percent"):
        choices = set(facts) if family == "angular" else {facts[0]}
        delta = -1 if family == "angular" else 100 / (facts[1] * facts[2])
        for n in nodes:
            if isinstance(n, ast.Constant) and type(n.value) is int and n.value in choices:
                n.value += 1
                yield ast.unparse(tree), delta
                n.value -= 1
        if family == "percent":
            for n in nodes:
                if isinstance(n, ast.List) and len(n.elts) == facts[1] and all(
                    isinstance(r, ast.List) and len(r.elts) == facts[2] for r in n.elts
                ):
                    for cell in ast.walk(n):
                        if isinstance(cell, ast.Constant) and cell.value == 0:
                            cell.value = 1
                            yield ast.unparse(tree), delta
                            return
        return
    grid = facts[0] if family == "route" else facts
    packed = (" " if family == "route" else "").join("".join(map(str, row)) for row in grid)
    for n in nodes:
        if isinstance(n, ast.Constant) and n.value == packed:
            step = 1 if packed[0] != "9" else -1
            n.value = str(int(packed[0]) + step) + packed[1:]
            yield ast.unparse(tree), step
            return
        if isinstance(n, ast.List) and n.elts and isinstance(n.elts[0], ast.List):
            try:
                values = ast.literal_eval(n)
            except (ValueError, TypeError):
                continue
            if values == grid:
                cell = n.elts[0].elts[0]
                cell.value += 1
                yield ast.unparse(tree), 1
                return


def execute(pool, code):
    if not code or sandbox.check_ast_compliance(code):
        return None
    result = pool.eval_math_calc(code, timeout_s=1.5)
    if result["status"] != "done":
        return None
    try:
        value = Decimal(str(result["result"]))
        return value if value.is_finite() else None
    except ArithmeticError:
        return None


def eligible(pool, code, tok, row, facts):
    if not code or sandbox.check_ast_compliance(code):
        return "syntax_or_ast", 0
    tree = ast.parse(code)
    nodes = list(ast.walk(tree))
    if any(isinstance(n, (ast.While, ast.Try, ast.With, ast.ClassDef))
           or isinstance(n, ast.Name) and n.id.startswith("_") for n in nodes):
        return "restricted_ast", 0
    if not any(isinstance(n, ast.BinOp) or (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                                           and n.func.id == "sum") for n in nodes):
        return "no_calculation", 0
    value = execute(pool, code)
    if value is None or value != Decimal(str(row["meta"]["answer"])):
        return "wrong_or_unexecutable", 0
    count = len(tok.encode(code, add_special_tokens=False).ids)
    if count + 1 > 160:
        return "over_160_with_eos", count
    for altered, delta in mutations(tree, row["meta"]["family"], facts):
        changed = execute(pool, altered)
        if changed is not None and math.isclose(float(changed - value), delta, abs_tol=1e-8, rel_tol=1e-8):
            return "pass", count
    return "no_verified_input_response", count


def paired_calc():
    orig = short.training_rows()
    tok = short.tokenizer()
    compact = read(SPRINT / "short_math/train.jsonl")
    jobs = [j for j in read(SPRINT / "budget_v2_outputs.jsonl") if j["budget"] == -2]
    teacher = {j["id"]: j for j in jobs}
    require(len(jobs) == len(teacher) == len(compact) == len(orig) == 308, "source coverage mismatch")
    groups = defaultdict(list)
    counts, sizes, finishes = Counter(), {}, Counter()
    with sandbox.SandboxPool(1) as pool:
        for row, left in zip(orig, compact, strict=True):
            info = row["meta"]
            rid = row["id"]
            job = teacher[rid]
            require(all(row[k] == left[k] for k in ("id", "image", "kind", "prefix", "prompt"))
                    and info.items() <= left["meta"].items() and job["image_sha256"] == info["image_sha256"]
                    and job["reasoning"] == 0 and job["arm"] == "program", "training identity mismatch")
            facts = short.facts(row)
            code = left["target"]
            require(code == short.compact(info["family"], facts), "changed compact target")
            baseline, n = eligible(pool, code, tok, row, facts)
            require(baseline == "pass" and n == left["meta"]["target_tokens"], "compact control failed")
            direct = strip_markdown_fences(job["answer"]).strip()
            status, m = eligible(pool, direct, tok, row, facts)
            counts[status] += 1
            if status != "pass":
                continue
            require(code != direct, "identical treatment")
            meta = {k: x for k, x in info.items() if k != "answer"}
            sample = dict(row, image="images/paired_calc/" + row["image"], meta=meta)
            groups[meta["group_id"]].append((dict(sample, target=code), dict(sample, target=direct)))
            sizes[rid] = (n, m)
    pairs = [p for group in groups.values() if len(group) == 2 for p in group]
    require(pairs and len(pairs) % 2 == 0, "no complete groups")
    tokens = {}
    for i, tag in enumerate(ARMS):
        ns = [sizes[p[0]["id"]][i] for p in pairs]
        tokens[tag] = dict(min=min(ns), max=max(ns), total=sum(ns), mean=round(sum(ns) / len(ns), 3))
    finishes.update(teacher[p[0]["id"]]["finish"] for p in pairs)
    return pairs, dict(teacher=counts, retained=len(pairs), singletons=counts["pass"] - len(pairs),
                       token_limit_including_eos=160, target_tokens=tokens, retained_finish=finishes)


def replay(count):
    """Max-min allocation across the seven other subjects, spreading each over groups."""
    by_kind = defaultdict(list)
    for row in read(BASE / "train.jsonl"):
        require(row["meta"]["split"] == "train", "wrong replay split")
        if row["kind"] != "math":
            by_kind[row["kind"]].append(row)
    require(set(by_kind) == KINDS - {"math"}, "missing replay subject")
    for kind, batch in by_kind.items():
        seen = Counter()
        ordered = []
        for r in sorted(batch, key=lambda r: rank(r["id"])):
            g = r["meta"]["group_id"]
            ordered.append((seen[g], rank(r["id"]), r))
            seen[g] += 1
        by_kind[kind] = [r for _, _, r in sorted(ordered, reverse=True)]
    chosen, images = [], set()
    while len(chosen) < count:
        start = len(chosen)
        for kind in sorted(by_kind, key=rank):
            while by_kind[kind]:
                row = by_kind[kind].pop()
                if row["image"]:
                    digest = row["meta"]["image_sha256"]
                    if digest in images:
                        continue
                    images.add(digest)
                chosen.append(row)
                break
            if len(chosen) == count:
                break
        require(len(chosen) > start, "not enough distinct replay rows")
    return chosen


def gate(rows):
    from train_gate import Checks
    guard = Checks()
    obj = json.loads((ROOT / "contracts/leakage_index.json").read_bytes())["object_index"]
    require(obj, "missing redacted object index")
    guard.e[1].extend((i, k, set(a)) for i, k, a in obj)
    for index, row in enumerate(rows):
        original = row["kind"] == "math"
        data = dict(row, image=row["id"] + ".png") if original else row
        require(guard.admit(data, short.DATA if original else BASE), f"admission rejected offset {index}")
    require(len(guard.ids) == len(guard.pt) == len(rows), "gate coverage")


def main():
    require(__debug__, "enable train-gate assertions")
    require(Path(sandbox.__file__).resolve() == SPRINT / "runtime/harness/sandbox.py", "wrong sandbox")
    for key, expected in PINS.items():
        require(sha((SPRINT / key).read_bytes()) == expected, "changed input " + key)
    checks = json.loads((BASE / "manifest.json").read_bytes())["gate_sha256"]
    for key, expected in checks.items():
        require(sha((ROOT / key).read_bytes()) == expected, "changed fingerprint index or gate")
    pairs, report = paired_calc()
    print(json.dumps(report, sort_keys=True), flush=True)
    pairs.extend((r, r) for r in replay(768 - len(pairs)))
    pairs.sort(key=lambda pair: rank("slot|" + pair[0]["id"]))
    pools = list(map(list, zip(*pairs)))
    check_pair(*pools)
    files = {"verify.py": (HERE / "verify.py").read_bytes()}
    entries = {}
    for tag, rows in zip(ARMS, pools):
        data = b"".join((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                        for r in rows)
        _, images, stats = summarize(data)
        gate(rows)
        manifest = dict(arm=tag, split="train", seed=SEED, **stats, screening=report,
                        input_sha256=PINS, records_sha256=short.RECORDS_HASH, tokenizer_sha256=short.TOKENIZER_HASH,
                        gate_sha256=checks, gate=dict(checked=len(rows), rejected=0, object_index=True,
                                                      evaluation_records=0))
        files[tag + "/train.jsonl"] = data
        files[tag + "/manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        for rel, digest in images.items():
            entries[tag + "/" + rel] = digest
            if rel.startswith("images/paired_calc/"):
                if tag == ARMS[0]:
                    files[tag + "/" + rel] = (short.DATA / Path(rel).name).read_bytes()
            else:
                require(sha(image_path(BASE, rel).read_bytes()) == digest, "changed replay image")
    entries.update({name: sha(raw) for name, raw in files.items()})
    files["manifest.sha256"] = checksum_file(entries)
    for name, raw in files.items():
        put(HERE / name, raw)
    stats = verify(HERE, BASE)
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for name, raw in sorted(files.items()):
            entry = ZipInfo("teaching_pair/" + name, (1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, raw, compress_type=ZIP_DEFLATED)
    archive = buf.getvalue()
    put(HERE / "teaching_pair.zip", archive)
    print(json.dumps(dict(stats=stats, zip_sha256=sha(archive), zip_bytes=len(archive)), sort_keys=True))


if __name__ == "__main__":
    main()
