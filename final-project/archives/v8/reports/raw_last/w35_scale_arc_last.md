**Worker-35 completed.** [Report · 21 lines](./lmfs-champ/v8/reports/w35_scale_arc.md)

- **Canonical Cast sync:** W33 stitch-mean branch merged. **269/269 pytest passed.**
- **ARC audit:** No confirmed W25 regression. ARC-specific P95 was 8.80 s. Missing per-question traces prevent attribution of the three-point gap. No throttle changes.
- **LoRA sweep:** All six runs completed with zero empty outputs.

| Scale | Cast | Picture | Riddle |
|---|---:|---:|---:|
| 0.85 | 31 | 42 | 29 |
| **1.00** | **31** | **46** | **30** |
| 1.15 | 31 | 44 | 29 |

All scores out of 56. The fresh Cast baseline fell below historical 33. **Neither scaled adapter qualified for promotion.**

L40 GPU 1 verified idle at 17 MiB, no compute processes, port 18091 released. Peak VRAM was 15,440 MiB. GPU 0 and frozen directories remained untouched.