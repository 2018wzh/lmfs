# W76 · arc_pure_v10
L40 GPU 0 · base_mb · 2,513 training rows, SHA-256 verified, 0 rows with bank52 leakage flags.
LoRA r16/α32, BF16, gradient checkpointing, LR 3e-6 cosine, 13 warmup steps (5% rounded up), KL 0.25.
250 steps × 6 = 1,500 samples, 1,489.9 s step time. Mean loss 0.7385, first/last 25 means 1.0823 → 0.5614.
Initial run stopped at >16 GB (18,588 MiB observed). Fresh run peaked at 12.03 GB allocated, 12.50 GB reserved.
400 BF16 tensors verified in /sata/public/zhw/lmfs-v8/w76/exports/arc_pure_v10/.
Dev 28 ARC only, seed 6101, port 18090, concurrency 4, context 8192, arc_cpu_solver=False.
V9_DEFAULT=1 V9_ARC_COLOR_TTA=1 V10_DEFAULT=1 V10_ARC_PURE_PROGRAM=1.
Same 56 unique ARC IDs in order, routes None vs w76 verified. calib=0, holdout=0.
| Arm | Score /56 | P95 final ms (nearest rank) | Empty | Timeout |
|---|---:|---:|---:|---:|
| base_mb | 9 | 6509 | 0 | 0 |
| arc_pure_v10 | 9 | 9672 | 0 | 0 |
Both arms used the 200 ms diagnostic cancellation preflight. Concurrent GPU workloads confound latency.
Baseline cleanup hit the shared GPU idle check. The same Dev grader scored all 56 saved submissions offline.
Tie. No promotion, archive or promoted SHA-256.
After gating GPU 0 reached 17 MiB, 0%, port 18090 free. Another workload subsequently started.
