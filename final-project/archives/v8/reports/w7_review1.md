# Worker 7 · Review 1 · 2026-12-25 CST
Frozen Dev 28 only, 448 submissions per run, concurrency 2. Verified zero Calib and Holdout requests.
V8 runtime + reports/w2_{v7,v8}.env deployed to target5090 and L40, archive SHA-256 matched both.
## Fixed MB 2×2 and routed 6101 follow-up · points /160
|Weights + harness|6101|6102|Mean|
|---|---:|---:|---:|
|MB + V7 noon (GPU 4/5)|103.928571|105.000000|104.464286|
|MB + V7 cross (5/4)|104.285714|104.285714|104.285714|
|MB + V8 (5/5)|104.821429|104.821429|104.821429|
|MB + 3 LoRA + V8 (5)|100.714286|—|—|
|MB + 4 LoRA + V8 (5)|100.000000|—|—|
Fixed MB gain +0.357143 vs noon, +0.535714 vs cross. V8 both seeds on GPU 5, not a balanced slot replication.
## Correct /56 each · O excluded from points and stable sets
|Run|ARC|Picture|Poem|Riddle|Math|Code|Cast|O|MB /244|V7 /251|P95 ms|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Noon 6101|28|34|51|28|33|48|30|2|244|251|4753|15736|
|Noon 6102|27|34|51|28|34|50|30|2|244|251|4696|15810|
|Cross 6101|27|34|52|29|33|48|30|2|244|251|4756|15876|
|Cross 6102|28|34|51|28|34|48|30|2|243|250|4753|15658|
|V8 6101|28|35|51|28|33|49|30|2|243|250|4769|15502|
|V8 6102|28|35|52|27|33|49|30|2|243|250|4783|15574|
|3 LoRA 6101|29|35|46|28|33|43|31|2|231|238|5076|15702|
|4 LoRA 6101|29|35|46|28|31|43|31|2|227|234|5354|15690|
|4 LoRA Δ vs V8 6101|+1|0|−5|0|−2|−6|+1|0|−16|−16| | |
|Mean Δ vs noon|+0.5|+1|+0.5|−0.5|−0.5|0|0|0|−1|−1| | |
|Mean Δ vs cross|+0.5|+1|0|−1|−0.5|+1|0|0|0|0| | |
V8 fixed used w2_v8.env with routing off and empty map. Stable sets intersect both original seeds per baseline.
Both seeds lost bank-43-08 from both sets. RIDDLE_V2 rejected the correct raw answer via valid_short (solvers.py:692).
PIC_V2 also blanked bank-19-04 (V7 review). Two EMPTY_OUTPUT per seed, no HTTP 400. Hold promotion.
Math −0.5 is within baseline spread. MATH_V2 causation unproven without ablation.
3 LoRA = poem/code/cast. GPU 4 occupied by cast3 after math, guard exited before serving. Four-way retry GPU 5.
Four loaded (route=1, rank cap 64), −4.821429 vs fixed 6101. Peak sampled 16.452 GB <20 GB. GPU 5 released.
Both routed runs repeated the same two empty outputs. Do not promote the combined adapters.
Evidence under target5090 v8_work/w7/{mb,lora,lora4b}, w7report.py and w7replay.py.
17:57 CST · MB 379,980,414 bytes verified local + L40. All four BF16 zst exported on 5090.
Poem (W3) and code downloading to loras_from_5090. Cast/math queued. No L40 LoRA SHA verified yet.
PID 66384 checks SHA-256 and forwards weights + JSON sidecars to L40 lmfs-v8/loras. See status/w7transfer.log.
