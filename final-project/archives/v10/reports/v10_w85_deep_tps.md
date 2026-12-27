# Worker-85 | V10 answer-turn depth
Changed under runtime_v10/
- harness/arc_search.py, harness/sandbox.py, harness/solvers.py
- harness/math_fusion.py, harness/hybrid_decision.py, harness/code_codet.py
- harness/session.py, harness/v10.py, tests/test_v10_deep_tps.py

All switches require V10_DEFAULT=1 and own-turn verification. Enabled preview Fast has a 4.3 s cap.
- V10_ARC_PROG_REPAIR=1 requires V10_ARC_PURE_PROGRAM=1. At ≥3200 ms, repair the best of 3 once (≤2.5 s generation). Require all train pairs and a valid test grid.
- V10_ARC_DEEP_TTA=1 allows 12 views at ≥3500 ms or 16 at ≥5500 ms after program failure. Deduplicate prompts and vote on inverse-normalized grids.
- V10_MATH_DEEP_CALC=1 requires V10_MATH_CLEAN=1. Allow 576 tokens at ≥5500 ms and six Fraction branches at ≥6500 ms.
- One Math judge at ≥2200 ms only for a top tie or zero numeric CALCs. Preserve a unique majority.
- V10_CODE_DEEP_DEBUG=1 allows two rounds with ≥5000 ms before each. Require a strict passing-set superset and no crashes.
- Generated Code tests trigger repair only with agreement from two distinct test prompts.

pytest -q in runtime_v10/ passed 87 tests, 0 failures (31 new tests).
Local review found 0 Red / 0 Yellow under the listed rules. arc_cpu_solver=False remains enforced.
No new rule solver, 20Q table, visual/formula rule, opponent inference, RAG or Dev fitting.
Mocked model responses and real sandbox tests only. Live 4B TPS and latency were not measured.
