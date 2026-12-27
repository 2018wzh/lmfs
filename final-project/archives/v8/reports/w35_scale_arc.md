# W35 · Cast sync, ARC audit and LoRA scales
Canonical Cast uses W33’s six-order mean only on opt-in, stitched, complete reviews with base disagreement.
Pytest 269/269 passed (247 W2 incl. flag off/on + 22 tempo/client).
## ARC · no demonstrated 26→29 recovery
W8 5090 seed 6101 MB scored 28, bundle and cast_v2 scored 29. W32 and W33 A800 both scored 26.
W33 reports/w33/dev_v41_summary.json shows 9 fast correct + 17 rescues, 0 regressions.
ARC fast/final P95 2.28/8.80 s vs global final 5.39 s. Only bank-49-01 retained (wrong→wrong, 12 repairs).
No details JSONL or throttle trace survived. Three net correct answers cannot identify three lost rows.
W33 arc_search.py matches canonical. D4 caps 4→2 on queue pressure or slow generation (≥2 s or TTFT ≥0.5 s).
No causal evidence against W25 or DSL V2. ARC P95 exceeds 6 s. No throttle change or Dev fitting.
## L40 GPU 1 · 18091 · Dev 6101
W31 evaluator with W26 pinned runtime and Cast stitch. Scaled B factors in FP32 then restored original dtype.
| Scale | Cast /56 | Picture /56 | Riddle /56 | Empty /168 |
|---|---:|---:|---:|---:|
| 0.85 | 31 | 42 | 29 | 0 |
| 1.00 | 31 | 46 | 30 | 0 |
| 1.15 | 31 | 44 | 29 | 0 |
Cast control fell short of historical 33. No strict gains. Keep cast_kl_siglip and picture_v3_delta_r128 at 1.0.
All six used the 200 ms cancellation preflight fallback. Calib/Holdout requests 0. Evidence at L40 /sata/public/zhw/lmfs-v8/evals/w35/.
W35 launcher initially rejected GPU 1 before startup. Corrected its private guard. Free RAM ≥180 GiB before each launch.
Peak sampled 15,440 MiB. GPU 1 idle at 17 MiB with no compute processes and port 18091 released.
