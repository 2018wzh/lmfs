**Worker-42 completed. Neither candidate passed the strict export gate.**

| Track | Baseline | Candidate | Empty | Decision |
|---|---:|---:|---:|---|
| Riddle graceful parsing | 30/56 | 28/56 | 0 | Reject |
| Math Soft-KL | 29/56 | 29/56 | 0 | Reject |

- Math trained for 167 steps on 1,000 exact-verified trajectories with `bank52_leakage_hits == 0`.
- QEngine provided generated-token top-5 distributions covering 98.63% of solution tokens. Arbitrary-prefix teacher rescoring was unavailable.
- Peak training VRAM was 12,688 MiB.
- No weights exported. GPU 0 is idle at 17 MiB, and port 18090 is free.

[Worker-42 report](D:/Workspace/lmfs/lmfs-champ/v8/reports/v9_w42_mopd_math.md)