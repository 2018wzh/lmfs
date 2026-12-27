"""Offline ARC audit. The proposal rule sees public examples and recorded votes only."""
import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path


def examples(prompt):
    decoder = json.JSONDecoder()
    pairs = []
    for marker in re.finditer(r"--Example \d+--\s*INPUT:\s*", prompt):
        x, used = decoder.raw_decode(prompt[marker.end():])
        tail = prompt[marker.end() + used:]
        output = re.match(r"\s*OUTPUT:\s*", tail)
        y, _ = decoder.raw_decode(tail[output.end():])
        pairs.append((x, y))
    return pairs


def grid(text):
    s = text.strip()
    try:
        rows = (json.loads(s) if s.startswith("[") else
                [[int(c) for c in line.strip()] for line in s.splitlines() if line.strip()])
        if (rows and rows[0] and all(len(row) == len(rows[0]) for row in rows)
                and all(type(c) is int and 0 <= c <= 9 for row in rows for c in row)):
            return tuple(tuple(row) for row in rows)
    except (ValueError, TypeError, IndexError):
        pass
    return None


def colors(g):
    return {c for row in g for c in row}


def compatible(pairs, candidate):
    counts = {len(colors(y)) for _, y in pairs}
    n = len(colors(candidate))
    if len(counts) == 1:
        return n in counts
    return 1 in counts or n > 1


def propose(pairs, vote_counts):
    """Frozen before grading. Abstain unless exactly one alternative fits."""
    if len(pairs) < 2 or len(vote_counts) < 2:
        return None
    ranked = sorted(((grid(s), count) for s, count in vote_counts.items()),
                    key=lambda item: item[1], reverse=True)
    if any(g is None for g, _ in ranked):
        return None
    winner, n = ranked[0]
    if n < 2 or n == ranked[1][1] or compatible(pairs, winner):
        return None
    alternatives = [g for g, _ in ranked[1:] if compatible(pairs, g)]
    if len(alternatives) == 1:
        return alternatives[0]
    return None


def export(data, path):
    changes = {}
    for qid, item in data.items():
        pairs = examples(item["prompt"])
        for tag, record in item["runs"].items():
            suggested = propose(pairs, record["verify"].get("vote_counts", {}))
            if suggested is not None:
                changes.setdefault(qid, {})[tag] = suggested
    with path.open("x", encoding="utf8") as f:
        json.dump(changes, f, separators=(",", ":"))
    print(json.dumps({"ids": sorted(changes), "changes": sum(map(len, changes.values()))}))


def orbit(g):
    # The request log lacks orientation labels. Equal canonical forms are necessary
    # for agreement, but are not sufficient without the actual inverse transforms.
    variants = []
    for _ in range(4):
        variants.extend((g, g[::-1]))
        g = tuple(zip(*g[::-1]))
    return min(variants)


def cell(node):
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Subscript)
            and isinstance(node.value.value, ast.Name)
            and not isinstance(node.slice, ast.Slice) and not isinstance(node.value.slice, ast.Slice)):
        return node.value.value.id
    return None


def color_bound(node, names):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return {node.value}
    if cell(node) in names:
        return {"input"}
    if isinstance(node, ast.IfExp):
        a, b = color_bound(node.body, names), color_bound(node.orelse, names)
        if a is not None and b is not None:
            return a | b
    return None


def palette_screen(fn, pairs):
    """Static necessary condition for copies and constant-filled grids with cell writes."""
    nodes = list(ast.walk(fn))
    if (not isinstance(fn.body[-1], ast.Return) or not isinstance(fn.body[-1].value, ast.Name)
            or sum(isinstance(n, ast.Return) for n in nodes) != 1):
        return "unknown"
    inp, out = fn.args.args[0].arg, fn.body[-1].value.id
    names = {inp, out}
    if inp == out:
        return "unknown"
    pure = set("range len list set min max abs reversed zip enumerate sum any all sorted int".split())
    if any(isinstance(n, (ast.Attribute, ast.Delete, ast.AugAssign, ast.NamedExpr, ast.Try,
                          ast.Lambda, ast.ClassDef, ast.With, ast.AnnAssign)) for n in nodes):
        return "unknown"
    if any(isinstance(n, ast.Call) and (not isinstance(n.func, ast.Name) or n.func.id not in pure)
           for n in nodes):
        return "unknown"
    if any(isinstance(n, ast.Name) and n.id == inp and not isinstance(n.ctx, ast.Load) for n in nodes):
        return "unknown"
    definitions = [n for n in fn.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                   and isinstance(n.targets[0], ast.Name) and n.targets[0].id == out]
    if len(definitions) != 1 or sum(isinstance(n, ast.Name) and n.id == out
                                    and isinstance(n.ctx, ast.Store) for n in nodes) != 1:
        return "unknown"
    init = definitions[0].value
    if not isinstance(init, ast.ListComp) or len(init.generators) != 1:
        return "unknown"
    c, expr = init.generators[0], init.elt
    copied = (not c.ifs and isinstance(c.iter, ast.Name) and c.iter.id == inp
              and isinstance(c.target, ast.Name) and isinstance(expr, ast.Subscript)
              and isinstance(expr.value, ast.Name) and expr.value.id == c.target.id
              and isinstance(expr.slice, ast.Slice)
              and expr.slice.lower is expr.slice.upper is expr.slice.step is None)
    if copied:
        allowed = set()
    elif (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult)
          and isinstance(expr.left, ast.List) and len(expr.left.elts) == 1
          and isinstance(expr.left.elts[0], ast.Constant) and type(expr.left.elts[0].value) is int):
        allowed = {expr.left.elts[0].value}
    else:
        return "unknown"
    # Over-approximate all possible writes regardless of branch predicates.
    stores = {n for n in nodes if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store)}
    for n in nodes:
        if isinstance(n, ast.Assign):
            for target in n.targets:
                if target in stores and cell(target) == out:
                    bound = color_bound(n.value, names)
                    if bound is None:
                        return "unknown"
                    stores.remove(target)
                    allowed |= bound
    if stores:
        return "unknown"
    for x, y in pairs:
        if copied and (len(x), len(x[0])) != (len(y), len(y[0])):
            return "impossible"
        needs = ({b for left, right in zip(x, y) for a, b in zip(left, right) if a != b}
                 if copied else colors(y))
        if needs - allowed - (colors(x) if "input" in allowed else set()):
            return "impossible"
    return "undecided"


def audit(data):
    counts, loo, screens, cases = Counter(), Counter(), Counter(), Counter()
    for qid, item in data.items():
        pairs = examples(item["prompt"])
        for i, (_, held) in enumerate(pairs):
            rest = pairs[:i] + pairs[i+1:]
            n = {len(colors(y)) for _, y in rest}
            rule = "fixed" if len(n) == 1 else "multiple" if min(n) > 1 else "none"
            loo[rule + ("_ok" if compatible(rest, held) else "_miss")] += 1
        if not all(r["final_grade"] == "wrong" for r in item["runs"].values()):
            counts["control_rejected"] += sum(r["final_grade"] == "correct" and
                not compatible(pairs, grid(r["final"])) for r in item["runs"].values())
            continue
        counts["ids"] += 1
        rejected = set()
        union = set()
        for tag, r in item["runs"].items():
            fast, final = grid(r["fast"]), grid(r["final"])
            assert fast and final and r["fast_grade"] == "wrong"
            counts["runs"] += 1
            counts["bad_fast_property"] += not compatible(pairs, fast)
            counts["bad_final_property"] += not compatible(pairs, final)
            programs, views = [], []
            for req in r["requests"]:
                text = req["text"].strip()
                if req["stage"] == "fast":
                    continue
                if re.fullmatch(r"[\d\s]+", text):
                    view = grid(text)
                    if view:
                        views.append(view)
                    else:
                        counts["ragged"] += 1
                        counts["ragged_length"] += req["finish_reason"] == "length"
                    continue
                assert "def " in text and req["max_tokens"] == 256
                if text.startswith(chr(96) * 3):
                    text = "\n".join(text.splitlines()[1:-1])
                try:
                    tree = ast.parse(text)
                except (SyntaxError, ValueError):
                    raise SystemExit("Unexpected program syntax") from None
                assert len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
                f = tree.body[0]
                assert f.name == "transform" and len(f.args.args) == 1 and not f.args.kwonlyargs
                assert not f.decorator_list and not f.args.vararg
                assert not any(isinstance(n, (ast.Import, ast.ImportFrom)) or
                    (isinstance(n, ast.Attribute) and n.attr.startswith("_")) for n in ast.walk(f))
                programs.append(ast.dump(tree))
                result = palette_screen(f, pairs)
                screens[result] += 1
                if result == "impossible":
                    cases[qid] += 1
            counts["programs"] += len(programs)
            counts["distinct_in_run"] += len(set(programs))
            counts["duplicate_runs"] += len(programs) != len(set(programs))
            counts["program_count_" + str(len(programs))] += 1
            union.update(programs)
            counts["views"] += len(views)
            tally = r["verify"].get("vote_counts", {})
            if tally:
                counts["d4"] += 1
                assert sum(tally.values()) == len(views)
                assert {orbit(grid(s)) for s in tally} == {orbit(g) for g in views}
                assert final in {grid(s) for s in tally}
            elif not r["verify"].get("rule"):
                assert fast == final
                counts["retained"] += 1
                counts["retained_views"] += len(views)
                if views:
                    assert len({orbit(g) for g in views}) == len(views)
                    counts["all_distinct"] += 1
                    counts["eight_distinct"] += len(views) == 8
            if not compatible(pairs, final):
                rejected.add(tag)
        counts["distinct_in_question"] += len(union)
        counts["reject_all"] += len(rejected) == len(item["runs"])
    print(json.dumps(dict(stats=counts, leave_one_out=loo, static=screens, contradicted=cases),
                     sort_keys=True))


if __name__ == "__main__":
    source = Path(sys.argv[1]).resolve(strict=True)
    data = json.loads(source.read_bytes())
    if sys.argv[2:] == ["--export"]:
        if source.name != "arc.json" or Path(__file__).resolve().parents[5] in source.parents:
            raise SystemExit("Use a separate audit directory outside the workspace")
        export(data, source.with_name("arc_proposals.json"))
    else:
        audit(data)
