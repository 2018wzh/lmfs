Completed both tasks. [Worker-28 report](./lmfs-champ/v8/reports/w28_l40_gpu0_overnight.md) is saved in 24 lines.

### Task A — 20Q arena

| Arm | Conservative W/D/L | Aggressive W/D/L | Win rate |
|---|---|---|---:|
| V7 base_mb | 27/61/8 | 5/60/31 | **16.67%** |
| V8 base_mb | 19/67/10 | 9/73/14 | 14.58% |
| V8 object LoRA | 17/62/17 | 5/71/20 | 11.46% |

All 576 games completed with zero inappropriate verdicts and zero game timeouts.

### Task B — Riddle distillation

- **2,117 verified rows**, `bank52_leakage_hits == 0`.
- Training completed in 424 steps, peak 10,630 MiB.
- Dev 6101 scored **28/56**, tying base_mb and trailing p305t_delta_r128 (30/56).
- Strict gate failed. Full Dev and export were skipped. Remote checkpoint retained.

**GPU 0 is idle**, with 17 MiB used, no compute processes, and port 18090 released. GPU 1 and frozen directories were untouched.