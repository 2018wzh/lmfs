"""Reproduce P305T math decisions with synthetic responses and no inference.

Run python -B probe_math.py with the archived runtime on PYTHONPATH.
Assertions describe the frozen implementation, including its failure cases.
"""
import asyncio
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

from harness.math_fusion import canonical_ast_signature
from harness.session import QuestionSession
from harness.solvers import MathSolver


class Synthetic:
    """Only fixed fixtures are available. No generated code is executed."""

    def __init__(self, rows):
        self.rows = dict(rows)
        self.calls = 0

    async def generate(self, request):
        return SimpleNamespace(text="9.5")

    async def generate_many(self, requests, **kwargs):
        assert [(r.temperature, r.max_tokens) for r in requests] == [
            (t, 160) for t in (0.0, 0.2, 0.4, 0.6)
        ]
        return [SimpleNamespace(text=k) for k in self.rows] + [None] * (4 - len(self.rows))

    def eval_math_calc(self, code, timeout_s):
        self.calls += 1
        return {"status": "done", "result": self.rows[code]}


async def trace(rows):
    fixture = Synthetic(rows)
    solver = MathSolver(sandbox=fixture, math_multi_calc=True)
    session = QuestionSession("synthetic", "math", fixture, solver=solver,
                              state={"prompt": "Synthetic probe"}, deadline_s=10)
    fast = await solver.fast(session)
    assert fast.valid and fast.confidence == 0.70
    session.record_candidate(fast)
    extra = await solver.verify(session)
    session.record_candidate(extra, protect_valid=True)
    best = session.best_candidate()
    return {
        "executed": fixture.calls,
        "guards": [e["guard_flag"] for e in session.math_numeric_evidence if e["guard_flag"]],
        "cluster_sizes": [c["distinct_asts"] for c in extra.meta["clusters"]],
        "conflict": extra.meta["conflict"],
        "decision": extra.meta["verify_decision"],
        "verify_confidence": extra.confidence,
        "final_is_fast": best is fast,
        "verify_final_differ": extra.answer != best.answer,
    }


async def main():
    a, b = ("result=5", 5), ("result=6", 6)
    c, d = ("result=2+3", 5), ("result=3+3", 6)
    report = {}
    for size, rows in ((1, [a, b]), (2, [a, b, c, d])):
        t = await trace(rows)
        assert t["cluster_sizes"] == [size, size] and t["conflict"]
        assert t["decision"] == "split_2_2_top" and t["verify_confidence"] == 0.55
        assert t["final_is_fast"] and t["verify_final_differ"]
        report[f"tie_{size}_{size}"] = t

    annotated = ("result=5 # round(1)", 5)
    assert canonical_ast_signature(a[0]) == canonical_ast_signature(annotated[0])
    first = await trace([annotated, a])
    last = await trace([a, annotated])
    assert first["executed"] == last["executed"] == 1
    assert first["guards"] == ["reject_precision_loss"] and first["final_is_fast"]
    assert not last["guards"] and not last["final_is_fast"]
    report.update(comment_first=first, comment_last=last)

    pair = await trace([a, c])
    assert pair["cluster_sizes"] == [2] and not pair["conflict"] and not pair["final_is_fast"]
    report["two_calcs_disagree_with_fast"] = pair
    print(json.dumps(report, separators=(",", ":")))


if __name__ == "__main__":
    with patch.dict(os.environ, V6_MATH_SINGLE="guard", V6_MATH_VIEWS="1", V6_NUMERIC_VOTE="0"):
        asyncio.run(main())
