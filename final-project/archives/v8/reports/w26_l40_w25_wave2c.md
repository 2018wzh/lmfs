# W26 · L40 GPU 1 · W25 runtime and Wave-2C
Runtime SHA-256 matched 49/49 files. Picture/Riddle → p305t_delta_r128, Cast → cast_kl_siglip/checkpoint + stitch mean, others → base_mb. Routes verified.
## Dev 28 · subjects /56 · Object excluded from /160
|Run|Seed|ARC|Picture|Poem|Riddle|Math|Code|Cast|Object|/160|MB stable /244|Empty|P95 ms|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|W21 final|6101|24|44|52|30|25|47|31|2|104.2857|228|1|6495.37|15472|
|W21 final|6102|25|44|50|30|23|48|31|2|103.7500|225|0|6494.33|15566|
|W25 fixed|6101|24|45|52|30|25|48|33|2|106.2500|228|0|9527.55|15702|
|W25 fixed|6102|26|45|51|30|27|48|32|2|106.7857|230|0|9482.09|15646|
Mean 106.5179 vs W21 104.0179 (+2.5000). P95 increased by 3.03 s and 2.99 s. Neither seed retained 244/244.
Each W25 run matched 448 unique W21 Dev IDs. Calib 0, Holdout 0, HTTP 400 0, EMPTY_OUTPUT 0. Peak sampled every 250 ms, below 20 GB.
W21 diagnostic runner allowed 200 ms cancellation preflight after 80 ms failed. Dev deadlines unchanged by runner. vLLM exited between jobs.
## Wave-2C
W4 2,400 + W20 14 Soft-KL and 2,602 hard-label masked views. All 5,016 rows flagged zero Bank52 leakage hits. W20 asset hashes verified.

Continued cast_kl_siglip/checkpoint (400 tensors), r32/α64, cosine 8e-6, accumulation 12, 418 steps, 5,016 unique IDs, finite losses. Training peak 12,844 MiB.
Choice CE + 0.5 × T² KL (T=1.5, teacher rows only) + 0.10 × SigLIP visible-pair cosine MSE on masked views, including all three pairs on three-tile grids.
Cast-only 6101 scored 33/56, 0 empty, P95 1412.86 ms, peak 15,436 MiB. Cleared >31, tied W25 incumbent on 6101. Dev IDs only.
Pinned the verified W25 archive after shared object_policy.py changed. Failed preflight and busy-host retries made no Dev submissions.
|Run|Seed|ARC|Picture|Poem|Riddle|Math|Code|Cast|Object|/160|MB stable /244|Empty|P95 ms|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Cast v2|6101|24|44|51|30|23|48|33|2|104.8214|225|0|9572.23|15762|
|Cast v2|6102|24|45|51|30|25|49|33|2|106.4286|229|0|9546.31|15818|
Both v2 runs matched 448 unique Dev IDs each, 0 Calib/Holdout, 0 HTTP 400. Mean 105.6250 (−0.8929 vs W25). Base-routed counts also varied.
REJECT · Stable retention fell by 3 and 1 vs W25. No BF16+zst export. L40 checkpoint retained at loras/cast_kl_siglip_v2/checkpoint.
W26 jobs serialized on GPU 1 after free -g and nvidia-smi checks. W28 started on GPU 0 during late training, so host-wide exclusivity failed.
Observed free RAM ≥187 GiB at checks. Final vLLM shutdown verified, both GPUs 17 MiB idle. Evidence in /sata/public/zhw/lmfs-v8/evals/w26/.
