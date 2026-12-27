**W65 acceptance completed. All 1,344 Dev calls passed the requested compliance checks.** W45 remains the score leader.

| Candidate | Score /160 | P95 ms | Peak MiB |
|---|---:|---:|---:|
| V7 | 103.93 | 7,652 | 17,130 |
| V8 RC1 mean | 110.09 | 9,362 | 17,130 |
| V9 W45 mean | **111.70** | 5,878 | 16,778 |
| W65 – 6101 | 108.93 | 5,923 | 16,750 |
| W65 – 6102 | 109.46 | 6,133 | 16,750 |
| **W65 mean** | **109.20** | **6,028** | **16,750** |
| W65 – 6101, concurrency 1 | 110.00 | 4,214 | 16,912 |

ARC improved to 28/56 on both seeds, but Picture and Riddle regressed to 42/56 and 28/56. W65 finished **2.50 points below W45**.

- All five requested violation counters were zero.
- Peak VRAM was **17.73 GB**, below 20 GB.
- Cleanup verified **0 MiB** for `gjzwzh`. Shutdown emitted one semaphore warning.

[Full 26-line report with seven-subject breakdown and compliance evidence](./lmfs-champ/v8/reports/v9_w65_champion_a800.md)