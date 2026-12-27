# Worker 31 · L40 GPU 0 · Dev 28 · seed 6101
Remote root `/sata/public/zhw/lmfs-v8/`. W25 fixed runtime, port 18090, Calib/Holdout requests 0/0.
## Picture delta for base_mb
Computed P305T + 2 BA (picture_v3_from_p305t/bf16) − MB in FP32 across 200 matrices. No other differences.
`loras/picture_v3_delta_r128/` has rank = alpha = 128. Global relative Frobenius error ||D − BA||F / ||D||F
was 0.11936003394616092 before rounding and **0.11938274630291522** with saved BF16 factors.
PEFT matched 400/400 factors exactly. vLLM routed both subjects to pic3. Peak 15,342 MiB, zero empty.
Picture **46/56** vs 45, Riddle **30/56** vs 30 for p305t_delta_r128. Passes the two-subject gate.
The 112-item check used the 200 ms cancellation preflight fallback. Full routing with pic3 remains untested.
## Static control · V8_PLAN §6.3
`merged_static_v8/` = MB + 0.55 Δpic3_r128 + 0.70 Δcast_kl_siglip_v2/checkpoint, including each alpha/r.
CPU FP32 accumulation, BF16 export. Reload matched 723 tensors, zero LoRA keys, no missing/unexpected keys.
Fixed token probe [100,200,300,400] retained top token 48799 with max probability-vector difference 0.
V8_LORA_ROUTE=0, V8_CAST_STITCH_MEAN=1. No --enable-lora, all eight routes logged None.
Each subject is /56. Object excluded from /160. P95 uses final_ms, peak sampled every 250 ms.
|Run|ARC|Picture|Poem|Riddle|Math|Code|Cast|Object|/160|MB stable /244|EMPTY_OUTPUT|P95 ms|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|W26 Multi-LoRA|24|45|52|30|25|48|33|2|106.2500|228|0|9527.55|15702|
|W31 static|24|39|48|28|29|47|32|3|102.3214|223|0|9492.87|15642|
Static loses 3.9286 points and 5 stable items. Keep as a single-model fallback. Peak 16.40 GB < 18 GB.
W26 used p305t_delta_r128 and cast_kl_siglip v1, so this comparison also changes the experts.
Evidence under `evals/w31/` in svd.log, diff.json, task.log, merge2.log, {rid,static}/{argv.json,routes.log,dev28,mem}.
Baseline from w26_l40_w25_wave2c.md. GPU 0 idle after exit (17 MiB, no compute PIDs), port released.
