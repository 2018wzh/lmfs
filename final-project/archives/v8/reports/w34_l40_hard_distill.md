# Worker 34 · L40 GPU 0 · Dev 28 · seed 6101
Both gates failed. No SVD delta or BF16+zst export.
Training inputs only from the allowed sources. Pinned Bank52 audit on serialized files passed with bank52_leakage_hits == 0.
Both runs used r32, alpha 64, cosine decay, 3% warmup and frozen-parent KL. Each training ID appeared once.

## A · riddle_p305t_v2
856 short answers = 692 program-verified v8ready/train puzzles + 99 admitted B06 + 65 ECNU answer matches after deduplication.
ECNU explanations were excluded. No synthetic joke corpus. Two pre-step prefix failures resolved before training.
Frozen P305T, LR 6e-6, KL 0.15, 286 steps, peak 10,656 MiB.
Riddle 27/56, 0 empty vs supplied p305t_delta_r128 30/56 (−3). Skipped riddle_v2_delta_r128.

## B · math_hard_error_kl
1,500 v8ready/train/calculation image problems, 0 teammate math available. All [CALC] targets executed and matched reference values exactly.
Greedy base_mb (384 tokens) yielded 526 correct, 719 wrong numeric, 149 execution failures, 100 rejected, 4 timeouts, 2 invalid.
Seed 346101 sampled 600 numeric errors + 200 correct replay (25%) = 800. All targets reverified.
Frozen base_mb, LR 5e-6, KL 0.20, 200 steps, peak 13,952 MiB.
Consecutive Math-only runs on identical 56 IDs, GPU 0, port 18090, seed 6101.
base_mb 31/56 vs math_hard_error_kl 24/56 (−7), both 0 empty. Gained 1 and lost 8.

Calib and Holdout requests 0. GPU 0 finished at 17 MiB, 0% utilization, no compute PIDs. Port 18090 released.
Evidence under /sata/public/zhw/lmfs-v8/evals/w34/{ridpic,mathmb,mathadapter}/dev28 and local v8/status/w34.
