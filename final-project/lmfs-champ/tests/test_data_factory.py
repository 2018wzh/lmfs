"""Unit tests for data_factory/ (W8 reverse ARC + sandbox-verified Code)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from contracts.prompt_protocol import ANSWER_TRIGGER, compact_to_grid
from contracts.validate_dataset import validate_record
from data_factory.common import (
    QEngineClient,
    has_banned_arc_wrapper,
    has_banned_code_pattern,
    is_degenerate_arc_io,
    normalize_ast_skeleton,
)
from data_factory.synth_arc_reverse import (
    RULE_FAMILIES,
    make_arc_records,
    validate_arc_candidate,
)
from data_factory.synth_code_reinforce import (
    make_code_record,
    validate_code_candidate,
)


def test_ast_skeleton_dedup_ignores_var_names_and_docstrings():
    c1 = '''
def add_one(items):
    """Docstring A."""
    out = []
    for x in items:
        out.append(x + 1)
    return out
'''
    c2 = '''
def inc_all(arr):
    # different comment
    res = []
    for elem in arr:
        res.append(elem + 1)
    return res
'''
    c3 = '''
def double_all(arr):
    res = []
    for elem in arr:
        res.append(elem * 2)
    return res
'''
    _, h1 = normalize_ast_skeleton(c1)
    _, h2 = normalize_ast_skeleton(c2)
    _, h3 = normalize_ast_skeleton(c3)
    assert h1 == h2
    assert h1 != h3


def test_banned_arc_wrappers_rejected():
    bad1 = "def first(g):\n    return g\ndef transform(grid):\n    return first(grid)\n"
    bad2 = "def transform(grid):\n    def second(x):\n        return x\n    return second(grid)\n"
    good = "def transform(grid):\n    return [row[::-1] for row in grid]\n"
    assert has_banned_arc_wrapper(bad1) is not None
    assert has_banned_arc_wrapper(bad2) is not None
    assert has_banned_arc_wrapper(good) is None


def test_banned_code_patterns_rejected():
    assert has_banned_code_pattern("def f(pos):\n    hits=set(pos)\n    return len(hits)\n") is not None
    assert has_banned_code_pattern("def f(pos):\n    hits = set(pos)\n    return len(hits)\n") is not None
    assert has_banned_code_pattern("```python\ndef f(x):\n    return x\n```") is not None
    assert has_banned_code_pattern("<think>hi</think>\ndef f(x):\n    return x\n") is not None
    assert has_banned_code_pattern("def f(x):\n    temp_unused = 123\n    return x\n") is not None
    assert has_banned_code_pattern("def f(xs):\n    total = sum(xs)\n    return total\n") is None


def test_rule_families_count():
    assert len(RULE_FAMILIES) == 12
    assert len({name for name, _ in RULE_FAMILIES}) == 12


def test_qengine_client_clamps_concurrency():
    client = QEngineClient(concurrency=10)
    assert client.concurrency == 2
    client2 = QEngineClient(concurrency=0)
    assert client2.concurrency == 1


def test_arc_reverse_sandbox_and_contract_validation(tmp_path: Path):
    transform_code = """
def transform(grid):
    return [row[::-1] for row in grid]
"""
    make_input_code = """
def make_input(rng):
    h = rng.randint(3, 5)
    w = rng.randint(3, 5)
    g = [[rng.randint(0, 4) for _ in range(w)] for _ in range(h)]
    g[0][0] = 1
    g[0][-1] = 2
    return g
"""
    validated, err = validate_arc_candidate(transform_code, make_input_code, seed=42, n_pairs=4)
    assert err is None
    assert validated is not None
    assert len(validated["train_pairs"]) == 3

    recs, rec_err = make_arc_records(
        validated,
        sample_id="w8_arc_test_0",
        family="symmetry_mirror_complete",
        description="Flip each row horizontally.",
        emit_grid=True,
    )
    assert rec_err is None
    assert len(recs) == 2
    prog_rec, grid_rec = recs
    assert prog_rec["prefix"] == "[PROGRAM]"
    assert grid_rec["prefix"] == "[GRID]"
    assert compact_to_grid(grid_rec["target"]) == validated["test_pair"][1]

    seen_ids: set[str] = set()
    seen_pt: set[str] = set()
    for i, rec in enumerate(recs, 1):
        errs = validate_record(rec, i, tmp_path, set(), [], seen_ids, seen_pt, check_sandbox=False)
        assert errs == [], f"Unexpected contract errors: {errs}"

    # Reject duplicate AST skeleton
    _, dup_err = validate_arc_candidate(
        "def transform(g):\n    return [r[::-1] for r in g]\n",
        make_input_code,
        seed=99,
        n_pairs=4,
        seen_skeletons={validated["skeleton_hash"]},
    )
    assert dup_err == "duplicate_ast_skeleton"


def test_arc_degeneracy_rejections():
    g1 = [[1, 0, 0], [0, 2, 0], [0, 0, 3]]
    assert is_degenerate_arc_io([(g1, g1)]) == "identity_transform"
    assert is_degenerate_arc_io([(g1, [[0, 0, 0], [0, 0, 0], [0, 0, 0]])]) == "single_color_degenerate_output"

    id_res, id_err = validate_arc_candidate(
        "def transform(grid):\n    return [row[:] for row in grid]\n",
        "def make_input(rng):\n    return [[rng.randint(1, 3) for _ in range(3)] for _ in range(3)]\n",
        seed=7,
        n_pairs=4,
    )
    assert id_res is None
    assert id_err == "identity_transform"

    mut_res, mut_err = validate_arc_candidate(
        "def transform(grid):\n    grid[0][0] = 9\n    return grid\n",
        "def make_input(rng):\n    return [[rng.randint(0, 3) for _ in range(3)] for _ in range(3)]\n",
        seed=8,
        n_pairs=4,
    )
    assert mut_res is None
    assert mut_err is not None and "transform_mutated_input" in mut_err


def test_code_factory_sandbox_and_contract_validation(tmp_path: Path):
    desc = "给定整数列表 nums，返回第二大的严格不同整数；如果不同整数不足两个，返回 None。"
    sig = "def second_distinct_max(nums):"
    code = """def second_distinct_max(nums):
    vals = sorted(set(nums), reverse=True)
    if len(vals) < 2:
        return None
    return vals[1]"""
    tests = [
        "assert second_distinct_max([1, 2, 3, 4]) == 3",
        "assert second_distinct_max([5, 5, 5]) == None",
        "assert second_distinct_max([]) == None",
        "assert second_distinct_max([7]) == None",
        "assert second_distinct_max([4, 4, 2, 1]) == 2",
        "assert second_distinct_max([-1, -5, -3, -1]) == -3",
    ]
    validated, err = validate_code_candidate(desc, sig, code, tests)
    assert err is None
    assert validated is not None

    rec, rec_err = make_code_record(
        validated,
        sample_id="w8_code_test_0",
        family="second_distinct_vs_sorted_neg2",
        variant="sibling_A",
    )
    assert rec_err is None
    assert rec is not None
    assert rec["prefix"] == "[CODE]"
    assert rec["prompt"].endswith(ANSWER_TRIGGER)

    errs = validate_record(rec, 1, tmp_path, set(), [], set(), set(), check_sandbox=True)
    assert errs == [], f"Unexpected contract/sandbox errors: {errs}"

    # Failing assert rejected
    bad_tests = list(tests[:-1]) + ["assert second_distinct_max([1, 2, 3]) == 999"]
    res, bad_err = validate_code_candidate(desc, sig, code, bad_tests)
    assert res is None
    assert bad_err is not None and bad_err.startswith("tests_failed:")

    # Too few tests rejected
    _, few_err = validate_code_candidate(desc, sig, code, tests[:4])
    assert few_err is not None and few_err.startswith("too_few_valid_asserts:")

    # Trailing assert in target code rejected
    _, trail_err = validate_code_candidate(
        desc,
        sig,
        code + "\nassert second_distinct_max([1, 2]) == 1\n",
        tests,
    )
    assert trail_err == "disallowed_toplevel_Assert"
