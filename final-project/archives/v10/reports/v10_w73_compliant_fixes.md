# Worker-73 · V10 Track 1
The existing runtime_v10 copy contained all 43 baseline files plus prior V10 edits. Preserved and completed it in place. Frozen trees untouched.

Each feature requires V10_DEFAULT=1 and its own flag set to 1. Unset flags stay off.
- V10_MATH_CLEAN=1 — exact arithmetic prompt, 448-token CALC ceiling subject to context and deadlines, sandbox float cleanup, closed numeric corrections.
- V10_PIC_EXTRACT=1 — dedicated final answer and explicit core entity extraction.
- V10_CAST_TOP2=1 — margin <0.12, ≥2.5 s left, two parallel visual orders must agree to switch.
- V10_RIDDLE_TIR=1 — ≥3 s left, direct answer or sandboxed model Python.
- V10_ARC_PURE_PROGRAM=1 — [SIZE] and transform(grid), require every training pair and valid test output, retain D4/color voting fallback.

## Complete file delta against runtime_v9_clean
- contracts/prompt_protocol.py
- harness/arc_search.py, harness/flexible.py, harness/hybrid_decision.py
- harness/math_fusion.py, harness/math_guard.py, harness/native_gate.py, harness/native_turn.py
- harness/solvers.py, harness/tie_review.py, harness/v9.py, harness/v10.py
- pytest.ini, tests/test_v10_compliant_fixes.py

## Verification
pytest -q in runtime_v10 passed 38 tests with 0 failures. Synthetic model replies and real local sandbox runs. No L40 timing or accuracy claims.
W67 static self-audit found 0 red and 0 yellow items. No deleted solver files/imports or unscored fallback. Retained object_policy and checks_v8 contain cleaned public-context and validation helpers.
V8_ARENA_P0=0 is enforced even under environment override. No added answer tables, retrieval, Dev fitting or independent CPU solvers.
