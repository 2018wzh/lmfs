Completed all eight ablation arms. [W87 report](./lmfs-champ/v8/reports/v10_w87_deep_tps_c1.md) contains the full metrics in 17 lines.

| Flag | Control → Treatment | Verdict |
|---|---:|---|
| ARC_PROG_REPAIR | 12 → 14 | **KEEP** |
| ARC_DEEP_TTA | 12 → 15 | **KEEP** |
| Both ARC flags | 12 → 15 | **KEEP** |
| MATH_DEEP_CALC | 33 → 29 | DROP |
| CODE_DEEP_DEBUG | 49 → 49 | DROP |

**Recommendation:** Enable ARC deep TTA alone. The combination solved the identical 15 questions.

All arms had zero empty answers, timeouts and backend errors. The isolated runner explicitly activated `own_answer_turn` to exercise the treatment flags.

Shutdown verified. W87 owns **0 MiB**, port **18091 is free**. Python reported one semaphore cleanup warning.