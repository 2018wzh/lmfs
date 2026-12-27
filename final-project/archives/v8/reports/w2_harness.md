# Worker 2 | V8 harness and P0 arena
Copied all 41 native85 files into v8/runtime. No writes to frozen V7.
New harness modules — v8, checks_v8, arc_dsl_v8, hybrid_decision.
Updated harness — solvers, math_fusion, exact_check, native_gate, native_turn, visual_recheck,
arc_search, code_codet, verse_title, verse_recall, pk_server, session, object_policy.
Updated serving/backend.py, launch.py and sprint_eval.py. Tests in v8/tests/{run_w2,test_v8}.py.
## CPU checks
From v8 run python -B tests/run_w2.py (pytest -q). 227 passed, 0 failed in 47.49 s.
180 legacy tests pinned to V8 runtime with V8_DEFAULT=0 and 47 V8 tests with flags enabled.
Separate native86-only suite passed 2/2 on its own runtime. Combined log in w2_regression.log.
ARC DSL checks all public training pairs before acceptance. Six synthetic 30×30 three-pair
no-match runs took 168.14–171.78 ms. The 180 ms deadline is cooperative.
## 5090 matched 2×2
Use a fresh staged Dev runner per cell. Overlay runtime/{contracts,harness,serving,sprint_eval.py}
on hash-checked evaluation dependencies, excluding caches. Keep device guards, model path, port and SPRINT_DEVICE_MIB.
Use sprint_eval.py --split dev --concurrency 2 --use-w7c-guards --enable-arc-cpu-solver.
Standalone launch.py retains L40 checks. Local runtime alone lacks the pinned Dev evaluator.
Cross MB and candidate weights with each policy. Repeat SPRINT_SEED=6101 then 6102 in each cell.
Source reports/w2_v7.env or reports/w2_v8.env in a fresh shell, or pass exports to the runner's child env.
Both include the selected z7ymbpick recipe, LMFS_SHARED=1 and LMFS_MAX_ACTIVE=4.
V8 uses the following exports. V7 sets every listed switch to 0. Individual switches override V8_DEFAULT.
export V8_DEFAULT=1 V8_MATH_V2=1 V8_CAST_STITCH_ORIG=1 V8_CAST_CLAHE=0 V8_PIC_V2=1
export V8_ARC_DSL_V2=1 V8_CODE_V2=1 V8_POEM_V2=1 V8_RIDDLE_V2=1 V8_FLEX_BUDGET=1
export V8_LORA_ROUTE=1 V8_ARENA_P0=1 V8_OBJECT_COMP=1
For MB or merged weights use V8_LORA_MAP='{}'. For unmerged candidate weights enable routing
in both policy cells after sourcing to hold the weight treatment fixed. Example with local adapter paths
export V8_LORA_ROUTE=1 V8_LORA_RANK=32 V8_LORA_MAP='{"math":"math-v8","picture":null}'
export V8_LORA_MODULES='{"math-v8":"/path/to/math-adapter"}'
Null or missing kinds use served base B. CLAHE requires OpenCV. No training or GPU evaluation run.
Arena accuracy and OTHER estimates use heuristic priors. The binary allowlist constrains emitted asks.
Live referee inappropriate rate, GPU cache/cancellation, parity, latency and score gains remain unverified.
