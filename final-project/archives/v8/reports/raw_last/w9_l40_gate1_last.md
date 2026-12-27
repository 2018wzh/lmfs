[W9 report](D:/Workspace/lmfs/lmfs-champ/v8/reports/w9_l40_gate1.md) written, 33 lines.

| Run | Score /160 | Stable /244 |
|---|---:|---:|
| Baseline | 101.43 | 235 |
| Four LoRAs | 99.64 | 228 |
| Gated subset composite | 102.14 | 235 |

**Recommendation:** retain base ARC. Picture and Riddle improved at 0.5 scale. Both full evaluations had one empty Code submission and zero Calib/Holdout requests.

Cast training completed all 2,400 rows and 300 steps. **Cast evaluation and arena W/D/L remain unverified** because L40 exhausted host memory and subsequent SSH checks timed out. A memory-guarded sequential retry was queued.

V8 disk usage was last measured at 28 GiB. Frozen directories were left unchanged.