# W43 — V9 Phase 2B, L40 GPU 1, Dev 6101
**Keep ARC and Code by strict score. Reject Cast.** RC1 defaults unchanged. No training or Dev fitting.
Pytest **339 unique passed, 0 failed** (247 legacy + 159 local − 67 shared, including 19 W43 cases).
Each pair used 56 matching unique IDs, RC1 first, then one V9 switch. All other V9 features off.
Base_mb + pic3=picture_v3_delta_r128 + cast-v8=cast_kl_siglip/checkpoint. ARC and Code used base_mb.
Port 18091, concurrency 4, 8192 context. Free RAM before every launch ≥166 GiB.
All six used the same 200 ms diagnostic cancellation preflight after 80 ms retries failed.

|Subject|RC1 /56|V9 /56|Gains / losses|Net|EMPTY_OUTPUT RC1→V9|P95 ms RC1→V9|Peak MiB RC1→V9|
|---|---:|---:|---:|---:|---:|---:|---:|
|ARC|22|27|5 / 0|+5|0→0|8842.31→8893.68|15664→15720|
|Code|48|49|1 / 0|+1|0→0|10869.76→10860.66|15180→15160|
|Cast|32|30|0 / 2|−2|0→0|1496.30→1903.13|15472→15490|

P95 uses nearest-rank final_ms. GPU 1 memory sampled every 250 ms. No blank finals or EMPTY_OUTPUT tags.
ARC skipped bounded program generation after CPU rules and scheduled six color+D4 views, 79 color attempts.
All five gains switched from identical fast grids to votes. Color-only attribution remains unknown.
Code's sole gain came from differing fast answers. Both kept fast. Execution consensus selected once.
Cast used 65/35 probability fusion below 0.40 margin. 20 fused, 29 timed out, 7 protected.
Selected flags in ../status/w43/selected.env. Cast remains disabled and available for reproduction only.
Remote evidence under /sata/public/zhw/lmfs-v8/evals/w43/. Isolated runtime_w43/ retained.
GPU 1 idle after shutdown, 17 MiB, 0% utilization, no compute PIDs. Port 18091 clear.
