# W65 Champion acceptance · Official A800 GPU 0 · Dev 28 · 2026-12-26 CST

**Keep W45 as the score leader.** W65 averaged 109.196429/160, down 2.50 from W45 and 0.89 from RC1.
Against W45, ARC gained 2 correct per seed on average. Picture lost 3.5 and Riddle lost 2.
At seed 6101, warm concurrency 1 gained 1.07 points and reduced P95 by 1,709 ms versus concurrency 4.

|Candidate|Seed|Concurrency|ARC|Picture|Poem|Riddle|Math|Code|Cast|Score /160|P95 ms|Peak MiB|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|V7|6101|4|25|36|52|29|32|48|30|103.928571|7651.858|17130|
|V8 RC1|Mean|4|26|45.5|51.5|30|34.5|48.5|32|110.089286|9361.569|17130|
|V9 W45|Mean|4|26|45.5|52|30|35.5|50|32.5|111.696429|5877.633|16778|
|V9 W65|6101|4|28|42|52|28|35|48|32|108.928571|5923.131|16750|
|V9 W65|6102|4|28|42|52|28|35|49|32|109.464286|6133.067|16750|
|**V9 W65**|**Mean**|4|28|42|52|28|35|48.5|32|**109.196429**|6028.099|16750|
|V9 W65 match|6101|1|28|42|52|28|35|49|33|110.000000|4214.120|16912|

Subjects show final correct /56. Mean rows average seeds 6101/6102 and their P95s, with maximum sampled memory. [Baseline data](v9_w64_a800_acceptance.md).
Each W65 run had 448 unique Dev calls (392 subject + 56 Object), Object 2/56, local_bank_sha256, loopback 127.0.0.1:28635 only. No judge connection.
All three summaries had calib_requests=0, locked_holdout_requests=0, TIMEOUT=0, EMPTY_OUTPUT=0 and HTTP 400=0. Detail rows had no blank finals. Server log had no HTTP 400.
One warm server used activate_v8.sh, vLLM 0.35.0, CUDA_VISIBLE_DEVICES=0, utilization 0.21, prefix caching off, graph capture confirmed, max LoRAs 2, rank 128.
base_mb + picture_v3_delta_r128 (pic3 for Picture/Riddle) + cast_kl_siglip (cast-v8), runtime_v9 over W33 evaluation dependencies.
On — V9_DEFAULT, V9_ARC_COLOR_TTA, V9_ARC_DSL_TURBO, V9_CODE_DIVERSE_CODET, V8_OBJECT_COMP, V8_OBJECT_ADAPTIVE.
Off — V9_MATH_SELF_REPAIR, V9_CODE_SELF_DEBUG, V9_PIC_TTA, V9_POEM_REV_VERIFY.
GPU 0 nvidia-smi PID memory summed by /proc owner gjzwzh across 5,278 samples peaked at **16,912 MiB (17.73 GB < 20.0 GB)**.
Shutdown warned of one semaphore. Account process list and GPU 0 PID check confirmed no remaining gjzwzh vLLM/eval and **0 MiB**. Temporary runner and banks removed.
Evidence on lmfs-final-gpu under /ai/lmfs2026/gjzwzh/v8/reports/w65/ includes p1,p2,m1/dev28 results, status, times, primary.csv, primary.log and go.sh.
