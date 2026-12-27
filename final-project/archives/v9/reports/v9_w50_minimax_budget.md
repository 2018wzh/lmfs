# Worker 50 | V9 cross-adapter and budget screening
**Recommendation — leave all four flags off.** No gain over the stronger matched configurations.
Pytest **363/363 passed** in one isolated W50 run, including 18 W50 tests. Earlier timing-sensitive tests needed reruns.
L40 GPU 1 only, port 18091, vLLM 0.35.0, seed 6101, V9_DEFAULT=1. Each pair matched 56 unique Dev IDs.
Subject-only, no Dev fitting. Gains/losses count wrong→right / right→wrong. P95 uses rank 54 of final_ms. VRAM sampled every 250 ms.

| Subject / flag | Concurrency | Off→on /56 | Δ | Gains/losses | P95 ms off/on | Peak MiB off/on |
|---|---:|---:|---:|---:|---:|---:|
| Cast · V9_CAST_CROSS_ENS | 4 | 31→30 | −1 | 0/1 | 1035/1860 | 15450/15450 |
| ARC · V9_ARC_CROSS_BUDGET | 2 | 27→24 | −3 | 0/3 | 9307/9175 | 15422/15446 |
| Math · V9_MATH_HIGH_BUDGET | 4 | 29→27 | −2 | 2/4 | 9277/8023 | 15458/15444 |
| Code · V9_CODE_HIGH_BUDGET | 4 | 49→47 | −2 | 0/2 | 10702/16048 | 15152/15152 |

Cast (plain) used 3 orders per expert, 55% cast-v8 + 45% cast-b02, stitch off. ARC (color) kept ARC_COLOR_TTA on in both arms.
Both adapter pairs fixed max-loras=4 and used the 200 ms diagnostic cancellation preflight. ARC historical 28/56 did not reproduce.
ARC scheduled 8 paired views across base_mb and arc-v9 within 9.2 s. Of 36 D4 batches, 16 completed ≥12 views and 13 completed all 16.
Math (reserve) allowed 6 visual / 8 text CALCs, locked unanimous first 3 valid scripts and reserved 1 of 9 s for execution.
All 56 were visual. Of 336 slots, 167 valid, 88 missing, 64 duplicate, 17 without result. Zero whole-batch timeouts.
Code used base_mb, 8 candidates plus self-tests within 21 s. Ten one-round repairs were requested, none adopted.
Supplementary runs below use the same column order for score, gains/losses, P95 ms and peak MiB.
- Cast (cast), baseline stitch enabled, 31→30, 1/2, 1427/1850, 15440/15450.
- ARC (arc), concurrency 4 without legacy color TTA, 23→25, 2/0, 9079/9174, 15750/15592. At most 10 views completed.
- Math (math), before sandbox reserve, 32→23, 0/9, 9277/9002, 15472/15442. 24 whole-batch timeouts.
No empty finals or solver exceptions. Minimum free RAM at launch 159 GiB. Final GPU 1 at 17 MiB, 0% and port 18091 free.
Evidence under /sata/public/zhw/lmfs-v8/evals/w50/{plain,color,reserve,code,cast,arc,math}{0,1} and local reports/w50_evidence.
