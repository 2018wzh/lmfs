**Worker-41 completed at 09:24 CST**, ahead of the 11:55 freeze.

| Track | Baseline | V9 candidate | Empty | Decision |
|---|---:|---:|---:|---|
| Cast | 31/56 | 31/56 | 0 | Reject |
| Riddle | 30/56 | 21/56 | 12 | Reject |

- Cast trained for 100 steps using a 3,701-row dataset.
- Riddle trained for 200 steps using 1,789 teacher-reviewed compact-CoT rows. Strict clue parsing was used during candidate evaluation.
- All serialized training datasets passed `bank52_leakage_hits == 0`.
- ECNU expenditure was zero.
- Both L40 GPUs are idle at 17 MiB and 0% utilization.

**No weights exported.** Retain the existing V8 RC1 adapters.

[Worker-41 report](D:/Workspace/lmfs/lmfs-champ/v8/reports/v9_w41_cot_distill.md)

