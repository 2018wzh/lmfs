**Worker-90 completed.** Raw `Qwen3.5-4B-Base` measured on L40 GPU 1.

| Subject | Correct | Accuracy |
|---|---:|---:|
| ARC | 5/56 | 8.93% |
| Picture | 23/56 | 41.07% |
| Poem | 1/56 | 1.79% |
| Riddle | 6/56 | 10.71% |
| Math | 25/56 | 44.64% |
| Code | 45/56 | 80.36% |
| Cast | 24/56 | 42.86% |

**Total: 129/392 (32.91%) · 58.392857/160**  
Scored P95: 8,876.912 ms.

- Zero LoRAs, tuning disabled, seed 6101.
- Calib and Holdout requests both zero.
- GPU 1 cleanup verified, W90 usage **0 MiB**, port **18091 free**.
- Used native sampling and fixed 3 GiB KV cache due to host compatibility and shared GPU conditions. 28 pending-review answers received zero credit.

[Report (19 lines)](./lmfs-champ/v8/reports/v10_w90_qwen35_4b_base.md)