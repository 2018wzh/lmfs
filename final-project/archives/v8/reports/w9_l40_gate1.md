# W9 · L40 Dev 28 · seed 6101
W2B, base_mb, physical GPU 1. Each subject /56. Object is separate from /160. P95 is final latency in ms.
|Run|ARC|Picture|Riddle|Poem|Math|Code|Cast|Object|/160|MB stable /244|P95|Peak MiB|Empty|
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
|Base|24|34|28|52|29|47|31|2|101.4286|235|6407.46|15940|1|
|Four LoRAs|23|33|26|52|28|47|31|1|99.6429|228|6483.49|15601|1|
|Gated¹|25|34|29|52|29|47|31|2|102.1429|235|5861.73|15547|0|
¹ No full-scale winner. Reran ARC, Picture, Riddle and Object on base (224 items). P95, peak and empties cover that subset.
Other cells, /160 and stable use the subset joined to unchanged baseline rows. The composite includes one empty Code answer.
Both full runs had 448 unique Dev items, zero Calib/Holdout requests and one empty on the same Code item. Zero-empty and 244/244 gates failed.
Four-LoRA route logs confirm all four adapters. Unrouted Math varied by one. The gated replay also varied on ARC and Riddle.

## Scale checks and Cast
|Scale|ARC /56|Picture /56|Riddle /56|Peak MiB|Empty|
|---|--:|--:|--:|--:|--:|
|0.5|22|35|30|15469|0|
|0.7|23|33|28|15621|0|
Only Picture and Riddle at 0.5 beat both base measurements. No combined win confirmed.
GPU 0 Cast trained on 2,400 unique v8ready rows, 300 steps, 1 epoch, cosine LR 1.2e-5, r32/α64, 200 modules.
Loss = choice CE + 0.5 × T² KL (full-image Qwen4-35B, T=1.5) + 0.10 × visible-pair cosine MSE (SigLIP SO400M/384).
800 views. Only two revealed cells per grid or both public horizontal crops entered the region loss.
Cast-only score unavailable. Sandbox startup timed out before submissions. Matched base 31/56, supplied reference 30/56.

## Paired arena · GPU 1
48 unseen practice targets × 2 opening seats × 2 opponents per arm. Opponents use base guesses from shared turn 15 or 5.
Local base_mb oracle for questions, exact normalized aliases for guesses. Practice protocol.
|Policy|W/D/L|Net score Δ|Mean first guess turn|Inappropriate / asks|
|---|---|---|---|---|
|V7 adaptive_ef|Unavailable|—|—|—|
|Object LoRA + V8_OBJECT_COMP|Unavailable|—|—|—|
Arena server startup timed out. Host RAM fell below 1 GiB available, swap full. Sequential retry queued, completion unverified.
L40 evidence under `/sata/public/zhw/lmfs-v8/evals/l40_gate1/` (mb, four4, gated, lite0.5, lite0.7, train.log, recover.log).
V8 disk usage last measured 28 GiB. No frozen directory edits.
