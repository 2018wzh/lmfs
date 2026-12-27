**Worker-80 complete.** All five paired Dev 28 ablations finished.

| Subject | Control | Treatment | Δ | Verdict |
|---|---:|---:|---:|---|
| Math | 29/56 | 33/56 | +4 | **KEEP** |
| Picture | 46/56 | 42/56 | −4 | DROP |
| Cast | 32/56 | 30/56 | −2 | DROP |
| Riddle | 30/56 | 25/56 | −5 | DROP |
| ARC | 12/56 | 13/56 | +1 | **KEEP** |

All ten arms had zero empty responses, timeouts, and backend errors. Calib and Holdout remained untouched.

**Cleanup verified:** port 18091 free, zero Worker-80 GPU processes. Shutdown emitted a semaphore cleanup warning.

[Full 15-line report](./lmfs-champ/v8/reports/v10_w80_flag_ablation.md) includes P95, rescued/regressed counts, and verdicts.

