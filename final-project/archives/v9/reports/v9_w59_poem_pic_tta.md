# Worker 59 · V9 Poem and Picture

Local runtime pytest passed 531/531, including 20 new tests. Both flags require explicit opt-in and V9_DEFAULT=1.
L40 GPU 0 · 18090 · Dev 28 · seed 6101 · V9_DEFAULT=1 · calib=0 · holdout=0.
P95 is the 54th sorted final latency in milliseconds. Rescues and regressions compare final grades by ID.

| Task and model | Arm | Score | Rescued | Regressed | P95 ms | Empty | Timeout |
|---|---|---:|---:|---:|---:|---:|---:|
| Poem base_mb | control | 49/56 | — | — | 5628.39 | 0 | 0 |
| Poem base_mb | POEM_REV_VERIFY | 48/56 | 0 | 1 | 6324.76 | 0 | 0 |
| Picture picture_v3_delta_r128 | control | not run | — | — | — | — | — |
| Picture picture_v3_delta_r128 | PIC_TTA | not run | — | — | — | — | — |

**Poem DROP** from defaults. All 56 IDs matched. Both arms began with a single fast request on every question.
No reverse batch fired, so the observed loss cannot be attributed to verification. Its efficacy remains unmeasured.
**Picture DROP** from defaults pending evidence. Neither arm launched. Host free memory stayed below 120 GiB for over 12 minutes.
Stopped the waiting job at 111 GiB free. GPU 0 verified idle at 17 MiB and 0% utilization, port 18090 free.
Remote evidence lives under `/sata/public/zhw/lmfs-v8/evals/w59/`.
