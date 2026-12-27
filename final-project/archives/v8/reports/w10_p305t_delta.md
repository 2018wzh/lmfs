# W10 · P305T − MB on L40
CPU FP32 thin SVD of all 200 changed language matrices. All 523 other tensors of 723 matched bitwise (max |Δ| 0), including embeddings, norms and 297 visual tensors. LM head tied to embeddings.
Only the two team checkpoints supplied weights. Team training history is user-provided. SHA-256 below covers input and output safetensors.
- MB `707993b0f7cde77eccd86fa372526717f5af48f189c378472299bc2938197db1`
- P305T `5a345e74bd48757a00ee4744506b5aa747b448ab3fca1f9ff129fc0830eb1ab3`
- r64 `6fd1453206a466783a2f721da302cc4acc6e8978a73e14379f24f08318793684`
- r128 `670fb545705f65bb1e8d6a65512d0d756ac04b01c54a66da9159c22a631c43ff`

Global ‖Δ−BA‖F / ‖Δ‖F uses FP64 residuals of BF16 factors. Each adapter reloaded with 400 finite BF16 tensors, α = r.
|Rank|SVD tail|BF16 relative error|Files (bytes)|Allocated (bytes)|
|---:|---:|---:|---:|---:|
|64|0.45586176726762406|0.45586640193525435|243855228|243867648|
|128|0.11746548212188836|0.11748857852105193|487649734|487661568|

## W2B Dev 28 · seed 6101
Counts /56. Object carries zero weight. Stable = correct among 244 hashed IDs in `evals/l40_gate1/stable.json`.
|Run|Math|Arc|Code|Cast|Poem|Picture|Riddle|Object|/160|Stable|Peak MiB|EMPTY_OUTPUT|Calib/Holdout|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|MB supplied|36|29|49|30|52|35|28|—|106.61|—|—|—|—|
|Worker-9 MB archive|29|24|47|31|52|34|28|2|101.43|235|15940|1|0/0|

W10 pending. Worker-9 arena startup timed out. At 19:36 CST only 1 GiB RAM was available and swap was full.
GPU 1 queue waits for 16 GiB available RAM and checks idle state before launch. r128 requires r64 peak <20 GB.
No W10 scores, routing, retention or safety counters verified yet. cast_v2 absent from L40 loras at last check.
Evidence under /sata/public/zhw/lmfs-v8/{reports/w10.log,reports/w10_diff.json,evals/w10/}.
Subsequent SSH checks timed out even at 180 s and SFTP disconnected. Queue completion unknown. Worker-9 also reported a queued retry.
