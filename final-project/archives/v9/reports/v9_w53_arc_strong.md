# Worker 53 ARC gate
Retain arc_gpt_v9. Neither challenger exceeded 26/56. No promotion, archive or promotion SHA-256.
L40 GPU 0, port 18090, base_mb, runtime_w43, BF16, seed 6101, concurrency 4.
Dev 28 ARC only, identical 56 IDs, V9_DEFAULT=1 V9_ARC_COLOR_TTA=1, calib=0 holdout=0.

| Adapter | Score | Empty | Timeout | Final P95 (ms) |
|---|---:|---:|---:|---:|
| arc_gpt_v9 | 26/56 | 0 | 0 | 9522.674258 |
| arc_gpt_v9_xl | 25/56 | 0 | 0 | 9521.209955 |
| arc_strong_v9 | 23/56 | 0 | 0 | 9523.204957 |

L40 root /sata/public/zhw/lmfs-v8/
Verified BF16 exports w49/exports/arc_gpt_v9_xl/ and w53/exports/arc_strong_v9/.
Strong adapter_model.safetensors SHA-256 ac138511bc9d804566925687569f61c281be8d3dbfd9b76440464fc714f91203
w49/arc.jsonl matched W49 SHA-256. All 3,376 rows passed bank52_leakage_hits == 0.
Strong from base_mb, BF16, gradient checkpointing, r=64, alpha=128, KL=0.02.
Cosine LR 2e-5, warmup 25/500 steps, accumulation 6. All losses and gradient norms finite.
Mean loss per successive 100 steps 0.41559, 0.09358, 0.06412, 0.05643, 0.05296. Final 0.05157446.
Training peak sampled every 250 ms was 15,696 MiB. GPU 0 finished at 17 MiB, 0%, port 18090 free.
