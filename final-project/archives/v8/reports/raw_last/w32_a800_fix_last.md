[W32 report](D:/Workspace/lmfs/lmfs-champ/v8/reports/w32_a800_fix.md) completed.

**Path A succeeded on vLLM 0.19.0.**

| Metric | Result |
|---|---:|
| Dev 28 score | 108.93/160 |
| TIMEOUT | 0 |
| EMPTY_OUTPUT | 0 |
| MB stable retention | 232/244 |
| P95 latency | 5,524.70 ms |
| Peak VRAM | 19,416 MiB |
| Calib / Holdout requests | 0 / 0 |
| Final GPU 0 usage by gjzwzh | 0 MiB |

Temporary Dev banks removed. Path B was unnecessary.

Two caveats remain. W29’s retained logs cannot establish the exact hang mechanism. Peak VRAM was 18.96 GiB, exceeding a strict decimal 20 GB limit. The report includes both caveats and the verified launch command.

