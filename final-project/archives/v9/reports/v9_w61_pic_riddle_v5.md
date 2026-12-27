# Worker-61 · picture_riddle_v5_v9 · 2026-12-26 CST
**Retain V4.** V5 scored 71/112, below the 73/112 promotion threshold. No publication or archive.
Dev 28 only, calib=0, holdout=0. runtime_w59, base_mb, V9_DEFAULT=1, seed 6101, concurrency 4.
| Adapter | Picture TTA off | Picture TTA on | Riddle TTA off | Total TTA off | Empty / timeout |
|---|---:|---:|---:|---:|---:|
| V4 picture_v4_gen2_v9 | 45/56 | 45/56 | 27/56 | 72/112 | 0 / 0 |
| V5 picture_riddle_v5_v9 | 45/56 | 45/56 | 26/56 | 71/112 | 0 / 0 |

V4 TTA-off scores from Worker-60. Worker-61 ran V4 TTA-on and all V5 gates. TTA added zero points to both.
Exact W60 screened Picture pool (1,369 gen2 + 317 v8ready), 414 repeat draws. Strong Riddle sampled 900/4,012 without replacement (30%). bank52_leakage_hits=0.
Continued picture_v3_delta_r128, r=α=128, BF16, gradient checkpointing, cosine LR 4e-6, frozen V3 KL weight 0.15.
300 steps × 10 draws, 2,343.2 s, mean loss 1.01568, mean KL 0.320383, sampled peak 14,398 MiB.
Verified 400 BF16 tensors in /sata/public/zhw/lmfs-v8/w61/exports/picture_riddle_v5_v9/.
L40 GPU 0 only. Launch available 219/219/217/217/217 GiB. At 16:42:30 CST GPU 0 idle at 17 MiB, 0%, port 18090 free.
