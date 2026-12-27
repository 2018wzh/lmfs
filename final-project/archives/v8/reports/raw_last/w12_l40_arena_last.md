[Worker-12 report](D:/Workspace/lmfs/lmfs-champ/v8/reports/w12_l40_arena.md) written, 37 lines.

**Critical finding:** The 101.43 baseline already had CUDA graphs enabled. Logs confirm `enforce_eager=False` and FULL graph capture. Prefix caching was disabled.

| Task | Status |
|---|---|
| Prefix-cache speed test | Queued behind Workers 9/10 |
| Combined winners | Blocked pending verified winners |
| `cast_v2` | Local SHA-256 verified |
| ARC CPU calibration | 3,616 training snapshots, logistic Brier 0.00456 |
| Paired arena | Preliminary CPU replay completed |

L40 had only 971 MiB available RAM, full swap, and subsequently became unreachable through all three SSH routes. The baseline waiter was last verified running. Both 3090 GPUs were occupied.

The replay remains a proxy evaluation with four simulated timeouts per pairing. **No speed recovery, combined score, or live arena advantage has been established.**

No workers were interrupted or frozen directories modified.