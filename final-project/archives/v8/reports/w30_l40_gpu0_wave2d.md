# Worker 30 · L40 GPU 0 · Wave 2D
Remote root /sata/public/zhw/lmfs-v8. Dev 28 seed 6101, Calib/Holdout requests 0/0.
## A · P305T minus MB
200 matrices, rank = alpha = 256. Relative Frobenius error 6.082067535269739% before rounding, 6.086573290918036% with BF16 factors (r128 ~11.75%).
vLLM rank 256 peaked at 15,352 MiB. Picture 44/56, Riddle 30/56 versus supplied r128 45/56, 30/56. Keep r128.
Evidence in reports/delta_256_diff.json and evals/w30/{svd.log,rid256}.
## B · picture_v3_from_p305t
1,369 unique IDs used once, zero bank52 hits, image hashes verified. Frozen P305T + r32 alpha 64, LR 6e-6 cosine, KL 0.15, 274 steps.
Picture 46/56 (+1), 10 review. Gate passed. Train/eval peaks 10,762/15,358 MiB. Evidence in evals/w30/{train.log,ridpic}.
Exported loras/picture_v3_from_p305t/bf16/ for P305T only. Score measured on checkpoint before BF16 conversion.
400 BF16 tensors. Zstd round-trip SHA-256 d566d926d0053234dd981e89a4a4befb3d634ce814e16e2bed74182f5535a508.
## C · 20Q practice, base_mb, W/D/L
Same Worker-28 targets × both seats × both opponents. Revision reused the 48 targets after inspecting first-run losses.
|Policy|Conservative|Aggressive|Total|Net|
|---|---|---|---|---:|
|V7 (W28)|27/61/8|5/60/31|32/121/39|-7|
|COMP (W28)|19/67/10|9/73/14|28/140/24|+4|
|Adaptive first|23/64/9|2/65/29|25/129/38|-13|
|Adaptive final|26/63/7|15/69/12|41/132/19|+22|
Enable V8_OBJECT_COMP=1 and V8_OBJECT_ADAPTIVE=1. Guard opening through shared turn 6, then use V7 patience unless pressured or confident.
Final 192 unique games, 0 inappropriate, 0 timeout actions, peak 15,896 MiB. Logs in evals/w30b/ (first run evals/w30/).
259 pytest passed. Local, remote and evaluated policy hashes match. Frozen directories and GPU 1 untouched.
Shutdown logged one semaphore cleanup warning. GPU 0 idle at 17 MiB, no compute PID, port 18090 free.
