# W87 · V10 Dev 28 · seed 6101 · concurrency 1
One warm L40 GPU 1 server on 18091 · vLLM 0.35.0 · base_mb · CUDA graphs · max sequences 8 · prefix caching off.
V10 Final flags with risk flags off, arc_cpu_solver=False, calib=holdout=0. Each pair matched all 56 IDs.
Runner used the V10 prompt hash, GPU 1 sampler and own_answer_turn=True throughout. Partial preflight excluded.
Paired columns show control → treatment. KEEP requires a score gain and zero treatment empties and timeouts.

| V10 flag | Correct /56 | Δ | Rescued | Regressed | P95 ms | Empty | Timeout | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| V10_ARC_PROG_REPAIR | 12 → 14 | +2 | 2 | 0 | 5721 → 9528 | 0 → 0 | 0 → 0 | KEEP |
| V10_ARC_DEEP_TTA | 12 → 15 | +3 | 3 | 0 | 5721 → 9471 | 0 → 0 | 0 → 0 | KEEP |
| Both ARC flags | 12 → 15 | +3 | 3 | 0 | 5721 → 9495 | 0 → 0 | 0 → 0 | KEEP |
| V10_MATH_DEEP_CALC | 33 → 29 | −4 | 2 | 6 | 7942 → 7525 | 0 → 0 | 0 → 0 | DROP |
| V10_CODE_DEEP_DEBUG | 49 → 49 | 0 | 1 | 1 | 8963 → 9086 | 0 → 0 | 0 → 0 | DROP |

Prefer ARC deep TTA alone. Both configurations solved the same 15 questions on this seed.
L40 evidence in /sata/public/zhw/lmfs-v8/w87/ · minimum available RAM at launch 219 GiB · zero backend errors.
Shutdown verified. W87 owns 0 MiB and port 18091 is free. Python reported one semaphore cleanup warning.
