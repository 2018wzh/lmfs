# Worker 55 | L40 GPU 0 | Dev 28

Neither candidate improved on base_mb. No promotions, archives or promoted SHA-256s.
Seed 6101, V9_DEFAULT=1, port 18090, concurrency 4. Matched 56 unique IDs per subject, calib=0, holdout=0.

| Subject | Model | Correct | Empty | Timeout | P95 final_ms (54th of 56) |
|---|---|---:|---:|---:|---:|
| Poem | base_mb | 49/56 | 0 | 0 | 5709.417 |
| Poem | poem_rev_v9 | 39/56 | 0 | 0 | 7278.858 |
| Math | base_mb | 31/56 | 0 | 0 | 9276.783 |
| Math | math_schema_v9 | 22/56 | 0 | 0 | 9278.185 |

The supplied poem incumbent was 52/56. The fresh baseline scored 49/56.
The first poem run logged adapter loading but missed route logging. A route-verified repeat scored 39/56, empty 0, timeout 0, P95 7277.517 ms.
The harness used its 200 ms cancellation preflight fallback for both poem arms and the math candidate. Scored deadlines were unchanged.

Both trained from base_mb with BF16, gradient checkpointing, accumulation 8, cosine decay and 5% warmup.
All losses and gradient norms were finite. Dataset hashes matched and every bank52_leakage_hits value was zero.

| Adapter | Rows | Steps | r/alpha | LR | KL | First to last step loss | Peak MiB sampled every 250 ms |
|---|---:|---:|---|---|---|---|---:|
| poem_rev_v9 | 10980 | 500 | 64/128 | 2e-5 | 0.02 | 2.594904 to 1.580310 | 11856 |
| math_schema_v9 | 2548 | 300 | 32/64 | 8e-6 | 0.10 | 1.574113 to 0.174668 | 15334 |

Verified BF16 exports remain under /sata/public/zhw/lmfs-v8/w55/exports/ in named subdirectories.
Final check showed GPU 0 at 17 MiB, 0% utilization and no listener on 18090.
