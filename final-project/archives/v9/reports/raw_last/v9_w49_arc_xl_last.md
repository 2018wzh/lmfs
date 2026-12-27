**Worker-49 training completed.** The paired gate remains blocked by the strict Dev isolation requirement.

| Metric | Result |
|---|---:|
| Synthetic ARC tasks | 1,957 |
| Compositional rule families | 140 |
| Exact grid verification | 7,828/7,828 |
| `bank52_leakage_hits` | 0 |
| Training pool | 3,376 |
| Training steps | 300/300 |
| Peak sampled VRAM | 14,436 MiB |
| Final GPU 0 state | 17 MiB, 0% |

Both datasets passed remote SHA-256 verification. The unpublished XL checkpoint contains 400 FP32 tensors.

**Gating and export:** W46’s historical score remains 28/56. Neither candidate was evaluated on GPU 0 because the existing evaluator reads Dev tasks. No BF16+zst export was promoted.

[Worker-49 report](./lmfs-champ/v8/reports/v9_w49_arc_xl.md) · [Verified dataset](./lmfs-champ/v8/data_v9_gpt_cot/v9_gpt_arc_xl.jsonl)

The paired evaluation requires authorization for an isolated evaluator to access Dev internally and return aggregate results only.