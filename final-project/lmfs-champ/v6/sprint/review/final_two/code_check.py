"""Offline audit of the designated code.json export. No student code is executed.

Only use this on the fixed post-hoc export. Per-ID checks describe coverage and
cannot be used as runtime decisions. The output contains counts and anonymous IDs.
"""
import argparse
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import warnings

TAGS = ("mb_tuning2", "mb_tuning", "shared_retest", "mb_shared_4")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(text):
    if not text or len(text) > 16000:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None


def programs(r):
    # Labels are inferred from the recorded stage, cap and preserved batch order.
    first = [q for q in r["requests"] if q["stage"] == "fast" and q["max_tokens"] == 384]
    six = [q for q in r["requests"] if q["stage"] == "branch" and q["max_tokens"] == 512]
    require(len(first) == 1 and len(six) == 6, "ambiguous generation order")
    return {"FAST": r["fast"], **{f"C{i}": q["text"] for i, q in enumerate(six)}}


def select(r, eligible_first):
    """Replay only the two ranking orders on the observed masks, with valid fast and no Gold."""
    evidence = r["verify"]
    tests = evidence["tests_used"]
    require(tests["gold"] == tests["silver"] == 0, "outside this policy replay")
    groups = evidence["clusters"]
    if not groups:
        require(evidence["replace_reason"] == "budget_exhausted", "unexpected empty matrix")
        return "FAST"
    require(not evidence["diagnostics"]["retryable"], "unexpected incomplete matrix")
    old, = [c for c in groups if c["contains_c0"]]
    accepted = []
    for c in groups:
        mask = c["pass_mask"]
        require(len(mask) == tests["bronze"] and sum(mask) == c["bronze_pass"]
                and c["size"] == len(c["members"])
                and c["score"] == round(c["size"] ** .5 * sum(mask), 6), "mask mismatch")
        if (sum(mask) >= sum(old["pass_mask"]) + 2
                and all(not a or b for a, b in zip(old["pass_mask"], mask))):
            accepted.append(c)
    if eligible_first and accepted:
        return max(accepted, key=lambda c: (c["bronze_pass"], c["score"]))["source"]
    return groups[0]["source"] if groups[0] in accepted else "FAST"


def literal(node):
    """Read only primitive AST fields of the observed assertions. Reject all expressions."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, str, bool, type(None)):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List)):
        values = [literal(item) for item in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else values
    if (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant) and type(node.operand.value) is int):
        return -node.operand.value
    raise ValueError("unsupported literal")


def cases(r):
    f = next(x for x in parse(r["fast"]).body if isinstance(x, ast.FunctionDef))
    by_input, conflicts = {}, set()
    for req in r["requests"]:
        if req["max_tokens"] != 256:
            continue
        for line in req["text"].splitlines():
            if not line.strip().startswith("assert "):
                continue
            tree = parse(line.strip())
            if not tree or len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
                continue
            expr = tree.body[0].test
            if not isinstance(expr, ast.Compare) or len(expr.ops) != 1 or not isinstance(expr.ops[0], ast.Eq):
                continue
            call, output = expr.left, expr.comparators[0]
            if isinstance(output, ast.Call):
                call, output = output, call
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == f.name and len(call.args) == len(f.args.args) and not call.keywords):
                continue
            try:
                value = ([literal(x) for x in call.args], literal(output))
            except ValueError:
                continue
            key = ast.dump(call)
            if by_input.setdefault(key, value) != value:
                conflicts.add(key)
    result = [v for k, v in by_input.items() if k not in conflicts]
    require(len(result) == r["verify"]["tests_used"]["bronze"], "unmatched test count")
    return result


def coverage(qid, batch):
    """Necessary-condition counts only. Do not infer hidden grades from generated checks."""
    out = Counter(rows=len(batch))
    for args, expected in batch:
        x = args[0]
        if qid == "bank-11-12":
            out["nondegenerate"] += bool(x and len(x) > 1 and min(map(len, x)) > 1)
        elif qid == "bank-19-12":
            out["imbalanced_counts"] += x.count("[") != x.count("]")
        elif qid == "bank-26-11":
            out["second_arg_abs_gt_5"] += abs(args[1]) > 5
        elif qid == "bank-32-12":
            out["non_ascii_class_discriminator"] += any(
                not c.isascii() and (c.isupper() or c.islower() or c.isdigit()) for c in x)
        elif qid == "bank-35-12":
            y = args[1]
            out["renamed_pattern"] += (x != y and len(x) == len(y)
                                       and len(set(x)) == len(set(y)) == len(set(zip(x, y))))
        elif qid == "bank-40-12":
            out["negative_expected"] += expected < 0
        elif qid == "bank-42-11":
            out["outside_count_range"] += not 0 <= args[1] < x
        elif qid == "bank-45-11":
            out["square_and_rows_available"] += (0 <= args[1] < len(x)
                                                 and all(len(z) == len(x) for z in x))
        elif qid == "bank-06-11":
            out["outside_domain"] += len(set(x)) != len(x) or not all(0 <= z <= len(x) for z in x)
    return out


def audit(data):
    require(len(data) == 56, "wrong export size")
    stats, changes, misses, detail = Counter(), [], [], {}
    for qid, q in data.items():
        require(re.fullmatch(r"bank-\d{2}-\d{2}", qid) and set(q["runs"]) == set(TAGS), "bad identity")
        runs = q["runs"]
        labels = defaultdict(set)
        for r in runs.values():
            for field in ("fast", "final"):
                labels[r[field]].add(r[field + "_grade"])
        require(all(v in ({"correct"}, {"wrong"}) for v in labels.values()), "inconsistent grades")
        focus = any(r["final_grade"] == "wrong" or r["fast"] != r["final"] for r in runs.values())
        if focus:
            seen, counts = set(), Counter()
        for tag in TAGS:
            r = runs[tag]
            slots = programs(r)
            regular, alt = select(r, False), select(r, True)
            actual = alt if tag in TAGS[:2] else regular
            require(slots[actual] == r["final"], "selection replay drift")
            stats["reproduced"] += 1
            if regular != alt:
                def status(key):
                    return next(iter(labels.get(slots[key], ())), "unknown")
                changes.append((qid, tag, regular, alt, status(regular), status(alt)))
            if r["final_grade"] == "wrong":
                stats["uncredited"] += 1
                matches = [key for key, value in slots.items() if labels.get(value) == {"correct"}]
                if matches:
                    misses.append((qid, tag, matches))
            if not focus:
                continue
            if qid == "bank-26-11":
                fn = next(node for node in parse(r["fast"]).body if isinstance(node, ast.FunctionDef))
                counts["fast_ends_with_unguarded_fallthrough"] += (
                    all(isinstance(stmt, ast.If) and not stmt.orelse for stmt in fn.body))
                counts["unparsed_second_greedy"] += parse(slots["C0"]) is None
            if qid == "bank-32-12":
                counts["C4_same_cluster_as_fast"] += any(
                    c["contains_c0"] and "C4" in c["members"] for c in r["verify"]["clusters"])
            for text in slots.values():
                tree = parse(text)
                stats["review_slots"] += 1
                if tree and tree.body:
                    seen.add(ast.dump(tree))
                    stats["nonempty_ast"] += 1
            batch = cases(r)
            counts.update(coverage(qid, batch))
            if qid == "bank-45-11" and r["final_grade"] == "wrong":
                for cluster in r["verify"]["clusters"]:
                    if cluster["source"] not in ("C0", actual):
                        continue
                    filtered = [hit for hit, (a, _) in zip(cluster["pass_mask"], batch)
                                if 0 <= a[1] < len(a[0]) and all(len(z) == len(a[0]) for z in a[0])]
                    require(len(filtered) == 3 and sum(filtered) == 1, "counterfactual mismatch")
                    counts["filtered_C0_or_winner_equal"] += 1
        if focus:
            counts["distinct_nonempty_ast"] = len(seen)
            detail[qid] = counts
    return dict(summary=stats, fixed_matrix_changes=changes, seen_correct_text_misses=misses,
                focus=detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="Designated post-hoc code.json only")
    args = parser.parse_args()
    require(args.export.name == "code.json" and args.export.is_file(), "wrong input")
    report = audit(json.loads(args.export.read_bytes()))
    print(json.dumps(report, sort_keys=True, indent=2))
