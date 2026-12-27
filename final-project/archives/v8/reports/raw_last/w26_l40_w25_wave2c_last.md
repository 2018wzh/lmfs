**Worker-26 completed.** [27-line evaluation and training report](D:/Workspace/lmfs/lmfs-champ/v8/reports/w26_l40_w25_wave2c.md)

| Configuration | 6101 | 6102 | Mean /160 |
|---|---:|---:|---:|
| W21 | 104.29 | 103.75 | 104.02 |
| **W25 fixed** | **106.25** | **106.79** | **106.52** |
| Cast v2 | 104.82 | 106.43 | 105.63 |

- W25 improved by **2.50 points**, with zero empty outputs. P95 increased to approximately 9.5 seconds.
- Cast v2 completed 418 steps and scored 33/56, but failed stable retention. **No BF16+zst export.**
- All completed evaluations stayed below 20 GB VRAM, with zero Calib/Holdout requests.
- vLLM shut down. Both GPUs verified idle.

W26 jobs ran sequentially. Worker-28 independently started GPU 0 during late training, breaking host-wide exclusivity. Observed free RAM remained above 150 GiB.