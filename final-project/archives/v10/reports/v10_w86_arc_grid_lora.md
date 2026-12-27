# W86 · arc_grid_v10 · 2026-12-27 13:35 CST
No promotion. The adapter tied base_mb and had higher P95.
L40 root /sata/public/zhw/lmfs-v8, GPU 0 only, port 18090, available RAM checked >=120 GiB.
data_v10_sft/v10_arc_direct_grid.jsonl · 1,974 rows, 145 family labels, 987 same-size and 987 changed-size.
594/600 v8ready/train/fast originals + 180 D4 variants + 1,200/2,513 size-program conversions.
Six excluded by grid signature (4 prompt, 2 target). Official ARC-AGI provenance unverified.
Runtime [GRID] prompt round-trip and compact rectangular integer grids verified. Every row passed bank52_leakage_hits == 0.
Pinned index SHA-256 001f64aa124ab63c575468adab94e92368c56f61ee6e36f6074cb16482b116fa
Local and remote data SHA-256 0405723765a889a57e133045f377970936697d8bd22aef59ab9f62278a4bd165
base_mb BF16 LoRA r32/alpha64, LR 5e-6 cosine, 13 warmup steps, KL 0.20, gradient checkpointing.
250 steps × 6 samples, 1,455.5 s step time, mean loss 0.5377, first/last 25 means 0.8000 → 0.5199.
Peak allocated/reserved 13.72/14.53 GB. Verified 400 BF16 tensors in w86/exports/arc_grid_v10/.
Dev 28 ARC only, identical 56 ordered IDs, routes verified, seed 6101, concurrency 4, context 8192.
arc_cpu_solver=False, V9_ARC_COLOR_TTA=1, V10_ARC_PURE_PROGRAM=1, calib=0, holdout=0.
| Arm | Correct | P95 final ms | Empty | Timeout |
|---|---:|---:|---:|---:|
| base_mb | 9/56 | 6231 | 0 | 0 |
| arc_grid_v10 | 9/56 | 7007 | 0 | 0 |
Only completed pair evals/w86c counted. Earlier unpaired baselines scored 10 and 9.
Shared GPU load may affect latency. Only the adapter needed the 450 ms cancellation preflight retry.
W86 processes exited and port 18090 was free. Other GPU workloads remained active.
