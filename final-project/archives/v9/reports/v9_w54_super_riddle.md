# Worker-54 | V9 Dev 28 gates
L40 GPU 1, port 18091, base_mb, seed 6101, V9_DEFAULT=1, concurrency 4. Calib=0, holdout=0.
Each pair matched 56 unique Dev IDs. A/B columns show control then treatment. P95 uses rank 54 in ms.

| Subject | A | B change | Score /56 A/B | Delta | P95 ms A/B | Empty A/B | Timeout A/B | Rescued / regressed |
|---|---|---|---|---:|---|---|---|---|
| ARC | V9_ARC_COLOR_TTA=1 | +V9_ARC_DSL_TURBO=1 | 26 / 28 | +2 | 8813.864 / 8809.067 | 0 / 0 | 0 / 0 | 2 / 0 |
| Math | default | +V9_MATH_SELF_REPAIR=1 | 29 / 30 | +1 | 9276.258 / 9276.556 | 0 / 0 | 0 / 0 | 4 / 3 |
| Code | V9_CODE_DIVERSE_CODET=1 | +V9_CODE_SELF_DEBUG=1 | 48 / 50 | +2 | 10733.698 / 20064.930 | 0 / 0 | 0 / 0 | 2 / 0 |
| Riddle | picture_v3_delta_r128 | replace with riddle_strong_v9 | 28 / 29 | +1 | 1651.514 / 1720.541 | 0 / 0 | 0 / 0 | 5 / 4 |

Riddle table uses the route-verified repeat. The initial run lacked route logs and also scored 28 / 29.
No promotion or archive. Candidate 29/56 fell one short of the stated incumbent 30/56 despite beating the rerun.
Training used v9_strong_riddle_4k.jsonl with 4,012 rows, all bank52_leakage_hits=0. Accumulation 8, 4,000 samples.
BF16 base_mb, gradient checkpointing, r=64, alpha=128, LR 2e-5, cosine, 25 warmup steps, KL 0.02.
All 500 losses and gradient norms finite. First / last loss 2.529001 / 1.464304. Sampled peak 11,906 MiB.
Verified 400 finite BF16 tensors at /sata/public/zhw/lmfs-v8/w54/exports/riddle_strong_v9/.
GPU 1 returned to 17 MiB and 0% utilization. Port 18091 free.
