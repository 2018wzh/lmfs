Implemented all four independently gated V10 upgrades in `runtime_v10/`. Frozen V5–V9 directories were untouched.

- **Tests:** 87 passed, 0 failed, including 31 new tests.
- **Compliance:** Local review found 0 Red / 0 Yellow. `arc_cpu_solver=False` remains enforced.
- **Timing:** Preview capped at 4.3 seconds for enabled paths. New depth runs only during own-turn verification.

Live 4B TPS and latency remain unmeasured.

[Worker-85 report](D:/Workspace/lmfs/lmfs-champ/v8/reports/v10_w85_deep_tps.md)