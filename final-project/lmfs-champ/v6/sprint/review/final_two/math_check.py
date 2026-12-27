"""Read-only audit of ONE approved post-hoc export. No student code is run."""
import argparse
import ast
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[1] / "runtime"
ROOT = HERE.parents[4]
EXPORT = "3f099a970a0bbf3288cb546f6706fae3623d097d6e1ff61b3888cd3def28087d"
CLASSIFIER = "5ca57cce785a14ccada10a60837741b68672a80c13dd18e2bb550bdbe9bd620c"
TAGS = ("mb_tuning2", "mb_tuning", "shared_retest", "mb_shared_4")


def checked_classifier():
    # Only the shipped rule function is called. No serving client is constructed.
    name = "harness/fact_calc.py"
    source = (RUNTIME / name).read_bytes()
    assert sha256(source).hexdigest() == CLASSIFIER
    for arm in ("shared_v2", "shared_final"):
        with ZipFile(ROOT / f"LMFS_V7_{arm}_runtime_evidence.zip") as z:
            assert z.read("runtime/" + name) == source
    sys.path.insert(0, str(RUNTIME))
    from harness import fact_calc
    assert Path(fact_calc.__file__).resolve() == RUNTIME / name
    return fact_calc.classify


def grid_literal(text):
    # A complete array can precede an interrupted program. Parse only JSON digits.
    match = re.search(r"\[\s*\[[\d,\s\[\]]+?\]\s*\]", text)
    if match:
        try:
            return json.dumps(json.loads(match.group()), separators=(",", ":"))
        except (ValueError, RecursionError):
            pass
    return None


def static_features(text):
    text = re.sub(r"^`{3}(?:python|py)?\s*", "", text.strip()).removesuffix("`" * 3).strip()
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return {"unparsed"}
    nodes = list(ast.walk(tree))
    kinds = set()
    for n in nodes:
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("sum", "abs", "round"):
            kinds.add(n.func.id)
        if isinstance(n, ast.Attribute) and n.attr == "pi":
            kinds.add("pi")
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Subscript):
            kinds.add("double_index")
    return kinds


def check(path):
    if not __debug__:
        raise RuntimeError("Assertions are required")
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == EXPORT
    data = json.loads(raw)
    assert len(data) == 56 and all(re.fullmatch(r"bank-\d\d-\d\d", k) for k in data)
    classify = checked_classifier()
    rates = Counter()
    epsilon, changed_agreement, all_tables = [], [], {}
    for key, item in sorted(data.items()):
        assert set(item["runs"]) == set(TAGS)
        rates["prompts"] += 1
        rates["eligible"] += int(classify(item["prompt"]) is not None)
        grids, shapes = [], Counter()
        for tag in TAGS:
            run = item["runs"][tag]
            assert [r["stage"] for r in run["requests"]] == ["fast"] + ["calc"] * 4
            for r in run["requests"][1:]:
                text = r["text"]
                assert len(text) <= 12000
                rates["scripts"] += 1
                shapes.update(static_features(text))
                shapes["capped"] += int(r["finish_reason"] == "length")
                grid = grid_literal(text)
                if grid:
                    grids.append(grid)
            # Only compare pre-recorded outputs. Never derive a numerical answer.
            assert all(re.fullmatch(r"[+-]?\d+(?:\.\d+)?", run[k]) for k in ("fast", "final"))
            fast, final = Decimal(run["fast"]), Decimal(run["final"])
            if 0 < abs(final - final.to_integral_value()) < Decimal("1e-9"):
                epsilon.append((key, tag, run["final_grade"]))
            verify = run["verify"]
            if verify["pre_vote_decision"] == "fast_plus_multi_calc_agree" and fast != final:
                changed_agreement.append((key, tag, run["fast_grade"], run["final_grade"]))
        if key in ("bank-20-10", "bank-23-09", "bank-35-09", "bank-38-10", "bank-45-09"):
            all_tables[key] = dict(shapes, complete_arrays=len(grids), distinct_arrays=len(set(grids)))
    return dict(summary=rates, near_integer_finals=epsilon, changed_fast_agreement=changed_agreement,
                structural_checks=all_tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("approved_export", type=Path)
    print(json.dumps(check(parser.parse_args().approved_export), indent=2))
