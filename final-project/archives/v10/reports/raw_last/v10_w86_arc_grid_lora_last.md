**Worker-86 completed at 13:35 CST. No promotion.**

| Model | ARC score | P95 | Empty | Timeout |
|---|---:|---:|---:|---:|
| `base_mb` | 9/56 | 6,231 ms | 0 | 0 |
| `arc_grid_v10` | 9/56 | 7,007 ms | 0 | 0 |

- **Dataset:** 1,974 verified rows, zero bank52 leakage, SHA-256 matched.
- **Training:** 250 steps completed, peak reserved VRAM 14.53 GB.
- **Export:** All 400 BF16 tensors verified.
- **Cleanup:** Worker processes exited and port 18090 is free. Other GPU workloads remain active.

The adapter tied the incumbent, so it remains in `w86/exports/arc_grid_v10/`. Shared GPU load may affect latency.

[Full report](D:/Workspace/lmfs/lmfs-champ/v8/reports/v10_w86_arc_grid_lora.md)

