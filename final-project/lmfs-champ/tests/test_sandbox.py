import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.sandbox import SandboxPool, ALLOWED_MODULES, check_ast_compliance


@pytest.fixture(scope="module")
def pool():
    with SandboxPool(2) as instance:
        yield instance


def test_allowed_modules(pool):
    assert len(ALLOWED_MODULES) == 19
    r = pool.verify_code("import math\ndef f(x): return math.sqrt(x)", "assert f(9) == 3")
    assert r["passed"] == 1


@pytest.mark.parametrize("code", ["import os", "from math import *", "from math import _foo",
                                  "def f(): return (1).__class__", "import math.foo"])
def test_ast(pool, code):
    assert check_ast_compliance(code)
    assert pool.verify_code(code, "assert 1 == 1")["status"] == "rejected"


def test_dunder_add(pool):
    assert check_ast_compliance("def f(): return (1).__add__(2)") is None
    assert pool.verify_code("def f(): return (1).__add__(2)", "assert f() == 3")["passed"] == 1


def test_failure(pool):
    result = pool.verify_code("def f(x): return x", [{"test": "assert f(2) == 3"}])
    assert result["passed"] == 0 and result["error_type"] == "AssertionError"
    assert result["first_failure"]["actual"] == "2"


def test_timeout_and_recovery():
    with SandboxPool(1) as pool:
        assert pool.verify_code("while True: pass", "assert 1 == 1", .15)["status"] == "timeout"
        assert pool.verify_code("def f(): return 1", "assert f() == 1")["passed"] == 1


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux RLIMIT_AS")
def test_rlimit(pool):
    result = pool.verify_code("def f(): return bytearray(300 << 20)", "assert f() == 1")
    assert result["error_type"] == "MemoryError"
    assert pool.verify_code("def f(): return 2", "assert f() == 2")["passed"] == 1


def test_arc(pool):
    code = "def transform(grid): return [[x+1 for x in row] for row in grid]"
    assert pool.run_arc_program(code, [([[1]], [[2]])], [[3]])["test_output"] == [[4]]
    assert pool.run_arc_program(code, [([[1]], [[0]])], [[3]])["status"] == "failed"
    assert pool.run_arc_program("def transform(grid): return [[True]]", [], [[3]])["status"] == "failed"


def test_calc(pool):
    assert pool.eval_math_calc("from fractions import Fraction\nFraction(1, 3)")["result"] == "1/3"
    assert pool.eval_math_calc("result = 2**8")["result"] == 256
    assert pool.eval_math_calc("print(42)")["result"] == "42"


def test_runtime_guard(pool):
    assert pool.verify_code("def f(): return open('x')", "assert f() == 1")["error_type"] == "NameError"


def test_real_cards(pool):
    path = ROOT.parent / "final-project-arena/dev_questions/cards.json"
    if not path.exists():
        path = ROOT / "w3a_bench/cards.json"
    cards = json.loads(path.read_text(encoding="utf-8"))
    codes = [card for card in cards if card["kind"] == "code"]
    assert codes
    for card in codes:
        reference = card["reference"]
        source = "\n".join(line for line in reference.splitlines() if not line.startswith("assert "))
        result = pool.verify_code(source, reference)
        assert result["passed"] == result["total"] > 0, result

def test_crash_and_recovery():
    with SandboxPool(1) as pool:
        worker = pool._workers.get_nowait()
        pid = worker.process.pid
        worker.process.kill()
        worker.process.wait()
        pool._workers.put(worker)
        assert pool.verify_code("def f(): return 1", "assert f() == 1")["status"] == "crashed"
        assert pool.verify_code("def f(): return 1", "assert f() == 1")["passed"] == 1
        replacement = pool._workers.get_nowait()
        assert replacement.process.pid != pid
        pool._workers.put(replacement)


def test_warm_worker_reuse():
    with SandboxPool(1) as pool:
        worker = pool._workers.get_nowait()
        pool._workers.put(worker)
        for _ in range(3):
            assert pool.verify_code("def f(): return 1", "assert f() == 1")["passed"] == 1
        current = pool._workers.get_nowait()
        assert current is worker
        pool._workers.put(current)


def test_verify_code_matrix(pool):
    assert pool.verify_code_matrix([], ["assert 1 == 1"]) == []
    no_tests = pool.verify_code_matrix(["def f(x): return x"], [])
    assert len(no_tests) == 1 and no_tests[0]["error_type"] == "NoTests"

    codes = [
        "def f(x): return x + 1",
        "def f(x): return x * 2",
        "import os\ndef f(x): return 0",
    ]
    tests = ["assert f(1) == 2", "assert f(2) == 3"]
    matrix = pool.verify_code_matrix(codes, tests, timeout_s=2.0, total_timeout_s=4.0)
    assert len(matrix) == 3
    assert matrix[0]["status"] == "done" and matrix[0]["passed"] == 2 and matrix[0]["total"] == 2
    assert len(matrix[0]["cases"]) == 2
    assert all(c["passed"] for c in matrix[0]["cases"])
    assert matrix[1]["status"] == "done" and matrix[1]["passed"] == 1 and matrix[1]["total"] == 2
    assert matrix[1]["cases"][0]["passed"] is True and matrix[1]["cases"][1]["passed"] is False
    assert matrix[1]["first_failure"]["actual"] == "4"
    assert matrix[2]["status"] == "rejected" and matrix[2]["passed"] == 0 and matrix[2]["total"] == 2

    with SandboxPool(1) as tpool:
        timed = tpool.verify_code_matrix(
            ["while True: pass", "def f(x): return x + 1"],
            ["assert f(1) == 2"],
            timeout_s=0.15,
            total_timeout_s=0.25,
        )
        assert timed[0]["status"] == "timeout"
        assert timed[0]["error_type"] == "TimeoutError"
        assert timed[0]["cases"] == []
        assert timed[0]["passed"] == 0 and timed[0]["total"] == 1


def test_eval_arc_program_detailed(pool):
    sparse_expected = [
        [0, 0, 0, 0],
        [0, 1, 2, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]
    train_pairs = [
        ([[0, 0], [0, 1]], [[0, 0], [0, 2]]),
        ([[0, 0, 0, 0], [0, 1, 2, 0], [0, 0, 0, 0], [0, 0, 0, 0]], sparse_expected),
    ]
    # All-zero output on sparse foreground must get LOW fg_accuracy (0.0) and NOT short-circuit.
    all_zero = "def transform(grid): return [[0]*len(row) for row in grid]"
    res_zero = pool.eval_arc_program_detailed(all_zero, train_pairs, [[1]])
    assert res_zero["status"] == "failed"
    assert res_zero["passed"] == 0 and res_zero["total"] == 2
    assert res_zero["test_output"] is None
    assert len(res_zero["pairs"]) == 2
    assert res_zero["pairs"][0]["shape_match"] is True
    assert res_zero["pairs"][0]["fg_accuracy"] == 0.0
    assert res_zero["pairs"][1]["fg_accuracy"] == 0.0
    assert res_zero["pairs"][1]["color_diff"] == {"0": 2, "1": -1, "2": -1}

    # Shape mismatch gives shape_match=False and fg_accuracy=0.0.
    bad_shape = "def transform(grid): return [[0]]"
    res_shape = pool.eval_arc_program_detailed(bad_shape, train_pairs, [[1]])
    assert res_shape["pairs"][0]["shape_match"] is False
    assert res_shape["pairs"][0]["actual_shape"] == [1, 1]
    assert res_shape["pairs"][0]["expected_shape"] == [2, 2]
    assert res_shape["pairs"][0]["fg_accuracy"] == 0.0

    # All-pass returns test_output.
    ok_code = "def transform(grid): return [[2 if x == 1 else x for x in row] for row in grid]"
    ok_pairs = [([[1, 0]], [[2, 0]]), ([[0, 1]], [[0, 2]])]
    res_ok = pool.eval_arc_program_detailed(ok_code, ok_pairs, [[1, 1]])
    assert res_ok["status"] == "done" and res_ok["passed"] == 2 and res_ok["total"] == 2
    assert res_ok["test_output"] == [[2, 2]]
    assert all(p["exact_match"] and p["fg_accuracy"] == 1.0 for p in res_ok["pairs"])

    # Invalid test_output on passing train pairs marks status failed and sets test_output None.
    bad_test = "def transform(grid): return [[2]] if len(grid[0]) == 1 else [[True]]"
    res_bad_test = pool.eval_arc_program_detailed(bad_test, [([[1]], [[2]])], [[1, 2]])
    assert res_bad_test["status"] == "failed" and res_bad_test["test_output"] is None
    assert "error" in res_bad_test

    # Backward compatibility: default run_arc_program still short-circuits with first_failure.
    compat = pool.run_arc_program(all_zero, train_pairs, [[1]])
    assert compat["status"] == "failed" and compat["first_failure"] == 0 and "pairs" not in compat
