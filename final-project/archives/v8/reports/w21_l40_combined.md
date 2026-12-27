# W21 · L40 Dev 28 · 2026-12-25 CST
20:53:45 uptime 3 min, RAM 240/251 GiB available, swap unused, GPUs 0/1 each 17 MiB idle. No stale zhw jobs found or killed.
W17 connect_agent.py and harness/pk_server.py hash-matched. Cast v2 unpacked to loras/cast_v2_serve. Frozen dirs unchanged.
GPU 1 only, serialized with RAM/GPU checks before launches. End 22:11 RAM 240 GiB available, both GPUs 17 MiB idle.
W2B, prefix caching on, CUDA graphs captured, nominal 16 GiB executor. Peak is whole GPU sampled every 250 ms, a sampled process upper bound.
6101 vs W9 101.4286 / 6407.46 ms → 100.3571 / 6453.91 ms. P95 rose 46.45 ms (+0.72%), no observed speedup. Last cache hit rate 3.8%.
Base 6101 wrapper failed at teardown after summary output. Rechecked all 448 unique rows against W9 audit.
## Cast only · 6101 · W12 stitch mean applied in isolated runners
|Adapter|Correct /56|P95 ms|Peak MiB|Empty|
|---|---:|---:|---:|---:|
|cast_v2|30|2399.78|15214|0|
|cast_kl_siglip/checkpoint|31|2152.46|15214|0|
KL won by one and tied base. All LoRA runs are diagnostic. Original 80 ms cancellation preflight failed with zero generated tokens. Used 200 ms for preflight only, unchanged Dev deadlines.
## Full Dev runs · each subject /56 · Object excluded from /160
|Route|Seed|ARC|Picture|Poem|Riddle|Math|Code|Cast|Object|/160|Stable /244|Empty|P95 ms|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Base|6101|23|34|52|28|27|47|31|2|100.3571|235|1|6453.91|15748|
|Base|6102|24|34|51|28|25|47|31|2|99.6429|234|1|6452.30|15402|
|All three + KL|6101|24|44|51|30|28|47|31|2|105.0000|226|1|6484.29|15450|
|All three + KL|6102|24|44|50|30|26|47|31|2|103.9286|224|1|6507.70|15848|
|Final|6101|24|44|52|30|25|47|31|2|104.2857|228|1|6495.37|15472|
|Final|6102|25|44|50|30|23|48|31|2|103.7500|225|0|6494.33|15566|
r128 vs base on both seeds gave Picture +10, Riddle +2, Poem −1. Final reruns routed only Picture/Riddle to r128, Cast to KL + stitch mean, all others to base, verified via routes.log.
Final mean 104.0179 (+4.0179). Base-routed counts also varied. All six full runs had 448 unique Dev rows, 0 Calib and 0 Holdout requests. Cast subsets used Dev only.
Gates failed. Neither final retained 244/244. One Code EMPTY_OUTPUT on 6101, none on 6102. All sampled peaks below 20 GB.
L40 evidence under /sata/public/zhw/lmfs-v8/evals/w21/{mb,mb2,v2,kl,all1,all2,subset2a,subset2b}.
Local BF16+zstd and config verified in v8/loras_from_l40/p305t_delta_r128/. No direct H800 transfer.
Raw weights SHA-256 670fb545705f65bb1e8d6a65512d0d756ac04b01c54a66da9159c22a631c43ff
