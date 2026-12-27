# W40 · V9 zero-training solvers · Official A800 37563 GPU 0
**Decision** — Keep V8 RC1 with `V9_DEFAULT=0`. No V9 flag demonstrated a strictly positive attributable gain.
All seven switches require `V9_DEFAULT=1` and can be disabled individually. No training or Dev-specific rules.
Full pytest **310 passed, 0 failed** including 41 V9 cases. Reran with D: temp after C: trace write failure.
All 50 runtime files matched SHA-256 on host. Regression tests passed with V9 disabled. No bitwise replay of W36.
Isolated activate_v8.sh, vLLM 0.35.0, CUDA_VISIBLE_DEVICES=0, utilization 0.21, concurrency 4.
base_mb + pic3=picture_v3_delta_r128 (Picture/Riddle) + cast-v8=cast_kl_siglip (Cast). Adapter hashes matched W36.

|Subject /56|W36 RC1 6101|V9 all 6101|Code only 6101|Code only 6102|
|---|---:|---:|---:|---:|
|ARC|27|26|26|27|
|Picture|46|41|45|45|
|Poem|52|52|52|51|
|Riddle|30|28|30|30|
|Math|36|36|37|35|
|Code|48|49|49|49|
|Cast|32|32|32|31|
|Object (unscored)|2|2|2|2|
|Total /160|111.071429|108.750000|111.250000|110.000000|
|MB stable /244|237|233|237|236|
|P95 ms|9348.451|5484.714|5460.290|5573.598|
|Peak MiB (200 ms samples)|17130|16758|16912|16778|

All V9 runs completed 448/448. TIMEOUT=0, EMPTY_OUTPUT=0, HTTP 400=0, calib_requests=0, locked_holdout_requests=0.
Disabled ARC_STAGGER, PIC_LEN_CHECK and RIDDLE_COT after losses, plus tied CAST_PAIRWISE, POEM_REV_ANCHOR and MATH_CALC_RETRY.
Only V9_CODE_DOCTEST remained for confirmation. It extracted additional tests on 0/56 prompts. Score changes cannot establish a parser gain.
Code-only mean 110.625 vs historical RC1 110.089286. Subject deltas are screening results, not isolated causal estimates.
Peak 16.516 GiB < 18.63 GiB. Shutdown logged a semaphore warning. Both servers exited, temporary banks removed, gjzwzh GPU 0 verified 0 MiB.
Evidence on host under /ai/lmfs2026/gjzwzh/v8/reports/w40/{all,selected,confirm,first}.
