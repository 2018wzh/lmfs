# W12 · L40 and P0 arena · 2026-12-25
## Dev 28 · each subject /56
|Run|Math|ARC|Code|Cast|Poem|Picture|Riddle|Object|/160|Stable /244|P95 s|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|W9 L40 MB W2B 6101|29|24|47|31|52|34|28|2|101.43|235|6.407|15940|
|W8 5090 MB W2B reference|36|28|49|30|52|35|29|—|106.61|244|4.77|—|
W8’s table lists ARC 28 and Riddle 29. The supplied reference reverses them. 5090 P95 is user-supplied.
L40 `evals/l40_gate1/mb/dev28/dev_v41_vllm_server.log` shows vLLM 0.35.0, enforce_eager=False, FULL capture 3/3, 0.09 GiB, prefix caching off.
Observed executor budget 16,384 MiB. The 5.18-point gap and 1.64 s difference are cross-host observations. No attributable graph speedup.
W9 Cast exited with _queue.Empty and arena with a startup timeout. W10 r64 is waiting for host RAM before r128.
W12 prefix-on 6101 and combined 6101/6102 have no measured results yet. No verified rank or Cast winner.
The isolated runner checks profile, graph capture, prefix caching, peak <20 GB and Dev-only counters.
## Training-only calibration
3,616 v8ready/train ARC CPU DSL + consistency snapshots, 86 groups, five grouped folds. 193 proposals, 180 correct. Abstention counts as no solve.
Brier / ECE (10 bins) — length prior .05187 / .03330, logistic .00456 / .00886, LightGBM .00633 / .00802.
Logistic won on Brier. runtime/harness/calib_weights.json covers only this CPU path. Full-model calibration remains open.

## Paired CPU replay · preliminary, no live inference
28 sets of Dev traces × both seats per pairing. pk.Game rules, identical W9 MB fast/final trace per seat, exact ties to A.
V7 confidence proxy .55 per nonempty output. P0 applies the training estimate to completed CPU ARC candidates.
Binary 64-item oracle for 20Q, public splits, V7 adaptive_ef vs V8 OBJECT_COMP. Help only adds time. Shadow adds opponent time.
|Left vs right|W/D/L|Win %|Left pts|Margin|Brier|P95 ms|Timeouts|
|---|---|---:|---:|---:|---:|---:|---:|
|P0 vs Instant|28/0/28|50|66.43|+33.93|.2430|0|4|
|P0 vs V7|28/0/28|50|66.43|+33.93|.2430|0|4|
|P0 vs NoShadow|27/2/27|48.2|49.46|0|.2394|0|4|
|Instant vs V7|28/0/28|50|49.46|0|.2465|0|4|
|Instant vs NoShadow|28/0/28|50|32.50|−33.93|.2430|0|4|
|V7 vs NoShadow|28/0/28|50|32.50|−33.93|.2430|0|4|
Brier pools attempted non-object turns. P95 is simulated first buzz after preview, excluding network. One empty Code trace × two seats × two orders.
No independent retries or hint-conditioned outputs. Shared traces cannot establish a shadow benefit or live win rate.

## Queue
Verified local cast_v2 archive SHA256 660c189335553ff317645f76350db3aa8180c87db68474a833b08c856416a5f3. L40 installation unconfirmed.
W9 queued a retry. W12 baseline waiter PID 3674993 last verified 19:42 CST, checks W9/W10 and RAM for 720 × 30 s.
No combined launch until worker verification. Both 3090 GPUs occupied at 19:43 CST.
At 19:53 CST all three SSH routes failed or timed out. Last available L40 RAM 971 MiB. Run scripts/w12_pair.py --proxy for the table.