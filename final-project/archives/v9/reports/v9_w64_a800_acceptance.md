# W64 · Official A800 GPU 0 · Dev 28 acceptance · 2026-12-26 CST

**V9 Final selects 3-LoRA** among the two frozen candidates. It won both seeds by 0.178571/160 each.
Its concurrency-4 mean **110.357143** trails W45 by 1.339286 and exceeds V8 RC1 by 0.267857.
At concurrency 1, seed 6101 scored **110.892857**, with P95 **5,177.691 ms** (1,688.932 ms lower than concurrency 4).

|Config|Seed|Concurrency|ARC|Picture|Poem|Riddle|Math|Code|Cast|Total /160|P95 ms|Peak MiB|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|V7|6101|4|25|36|52|29|32|48|30|103.928571|7651.858|17130|
|V8 RC1|6101|4|27|46|52|30|36|48|32|111.071429|9348.451|17130|
|V8 RC1|6102|4|25|45|51|30|33|49|32|109.107143|9374.686|17130|
|V8 RC1|Mean|4|26|45.5|51.5|30|34.5|48.5|32|110.089286|—|—|
|V9 W45|6101|4|26|45|52|30|37|50|32|111.785714|5824.312|16778|
|V9 W45|6102|4|26|46|52|30|34|50|33|111.607143|5930.953|16778|
|V9 W45|Mean|4|26|45.5|52|30|35.5|50|32.5|111.696429|—|—|
|2-LoRA p1|6101|4|28|45|52|27|36|49|31|110.000000|6913.762|16758|
|2-LoRA p2|6102|4|28|45|52|27|34|49|33|110.357143|6727.529|16758|
|2-LoRA|Mean|4|28|45|52|27|35|49|32|110.178571|—|—|
|3-LoRA c1|6101|4|29|45|51|29|36|47|32|110.178571|6866.623|16760|
|3-LoRA c2|6102|4|28|45|52|29|34|49|32|110.535714|7106.356|16914|
|**V9 Final**|Mean|4|28.5|45|51.5|29|35|48|32|**110.357143**|—|—|
|**V9 Final m1**|6101|1|28|45|52|29|35|49|32|**110.892857**|5177.691|16924|

Each subject /56. Object excluded from score, included in 448 final latencies. Historical [W36](w36_a800_v8_rc1.md) and [W45](v9_w45_a800_tta.md). V7 is single-seed.
## Acceptance evidence
- Five runs × 448 unique Dev submissions = 2,240. Each had TIMEOUT=0, EMPTY_OUTPUT=0, HTTP 400=0, calib_requests=0, locked_holdout_requests=0. Both server logs had zero HTTP 400s.
- Local Dev 28 only, bank_sha256 snapshot, 127.0.0.1:28635. No judge connection. Single-concurrency run reused the warm challenger server.
- lmfs-final-gpu:37563, activate_v8.sh, vLLM 0.35.0, CUDA_VISIBLE_DEVICES=0, base_mb, runtime_v9 over temporary W33 evaluation dependencies.
- Utilization 0.21, prefix caching off, graph capture confirmed twice, max rank 128, max LoRAs 2/3. pic4 served Picture and initially Riddle. Only Riddle switched to riddle-v9.
- Cast used loras/cast_kl_siglip directly because checkpoint/ was absent. Adapter SHA-256 matched W36 (c3696d83…75b226bb).
- Enabled V9_DEFAULT, V9_ARC_COLOR_TTA, V9_ARC_DSL_TURBO, V9_MATH_SELF_REPAIR, V9_CODE_DIVERSE_CODET, V9_CODE_SELF_DEBUG, V8_OBJECT_COMP, V8_OBJECT_ADAPTIVE.
- GPU 0 PID ownership sampled via nvidia-smi and /proc, summed for gjzwzh. Peak 16,924 MiB = 17.75 GB < 20.0 GB. Windows end at each summary write.
- Both shutdowns warned of one semaphore. No gjzwzh server/eval remained. GPU 0 showed only other users, gjzwzh **0 MiB**. Temporary runner and Dev banks removed.
- Evidence in /ai/lmfs2026/gjzwzh/v8/reports/w64/ under p1,p2,c1,c2,m1 (dev28 details and summaries), status, go.sh, primary/challenger logs and CSVs.
