# Worker 28 · L40 GPU 0 · Wave 2C
## 20Q practice
48 unseen targets × both opening seats × two opponents per arm. All 576 keys unique. No Dev, Calib or Holdout games.
Base MB judged questions and played both opponents, switching to guesses on shared turns 15 and 5. Guesses used normalized exact aliases.
|Arm|Conservative W/D/L|Aggressive W/D/L|Total W/D/L|Wins / 192|Mean turns|Inappropriate|Game timeouts|
|---|---|---|---|---:|---:|---:|---:|
|base_mb + V7 adaptive_ef|27/61/8|5/60/31|32/121/39|16.67%|17.193|0|0|
|base_mb + V8_OBJECT_COMP|19/67/10|9/73/14|28/140/24|14.58%|18.016|0|0|
|base_mb + object LoRA + V8_OBJECT_COMP|17/62/17|5/71/20|22/133/37|11.46%|18.026|0|0|
V7 won most games. V8 base had the fewest losses. Adding object LoRA cost 6 wins and added 13 losses versus V8 base.
Peak 15,846 MiB. vLLM shutdown complete with one semaphore cleanup warning. Port 18090 released, GPU 0 idle at 17 MiB.
Evidence under /sata/public/zhw/lmfs-v8/evals/w28/ including games.jsonl and audit.py.

## ECNU-Max Riddle
Read-only snapshot status/w28_20261225_234516 at 23:45 CST. 2,092 overnight + 66 matched → 2,052 synthetic + 65 matched = 2,117 unique V8 short-answer rows.
bank52_leakage_hits == 0 on serialized data using the pinned Bank52 exclusion index. Uploaded SHA-256 verified.
Remote data_gen_v2/riddle_ecnu_v2.jsonl SHA-256 0a2581154317327d6608b87e9a71b92f07d38c894130423844180630c1d50b7c
LoRA r32 α64, LR 8e-6 cosine with 3% warmup, CE + 0.1 KL(frozen base_mb || adapter), 424 steps, accumulation 5, all 2,117 IDs once.
Peak training 10,630 MiB. Checkpoint retained on L40 at loras/riddle_ecnu_v2/checkpoint.
Dev 28 Riddle 6101 scored 28/56 correct, 28 flagged for review. Supplied baselines base_mb 28/56 and p305t_delta_r128 30/56.
First runner stopped before inference on a source hash assertion. rid2 passed the original check and filtered the in-memory run to Riddle.
56 unique submissions, Riddle → rid-v2, Calib 0, Holdout 0, HTTP 400 count 0. Peak 15,112 MiB. Evidence in evals/w28/rid2/dev28.
Gate failed (<31). Full Dev 6101 and 6102 skipped. No BF16+zst export or local adapter copy.
GPU 0 idle at 17 MiB with no compute PIDs and port 18090 released after evaluation.
