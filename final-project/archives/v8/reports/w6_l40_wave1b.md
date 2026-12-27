# Worker-6 · L40 Wave-1B · 2026-12-25 CST

## P0 — retain A for text, numerical equivalence unverified
17:13:55–17:43:52, 1,797.114 s wall. V6 P305T trace2 stand-in, isolated rank-32 student, frozen parent as teacher.
Only completed optimizer actions count. Timers include loading, retries, queues, scoring, backward, synchronization and shutdown.
B required a vLLM adapter-version acknowledgement. Windows run to the next start or final shutdown.

| Trial | Actions | Wall s | Effective action tok/s | Max abs Δ logp / rollout vs serial | Max abs Δ loss / grad |
|---|---:|---:|---:|---|---|
| A initial incl. OOM and recovery | 7,163 | 600.492 | 11.929 | 0.245179 / 0.295256 | 0.000993 / 0.000606 |
| B 4→8→16 incl. video profile restart | 9,687 | 600.224 | 16.139 | 0.412405 / 0.780922 | 0.000128 / 0.020258 |
| A checkpointed retest | 26,227 | 596.399 | 43.976 | 0.226189 / 0.210392 | 0.000676 / 0.001039 |

T=1, 64-action cap. First-batch prompt boundaries and action masks passed. Same sampled actions and frozen batched teacher scores for serial student replay.
B falls below 50.572 tok/s (+15%). No switch. Text only (Object, ARC, Code, Riddle), unequal completed mixes, no image/classification or long-output qualification.
Logs under /sata/public/zhw/lmfs-v8/runs/{w6a,w6a2,w6a3,w6a4,w6b,w6re}. A recovery skipped the first 12 batches per GPU.

## Inputs and Wave-1B
SHA-256 matched for Object 2,807 and Cast KL 2,400. Cast excluded from SFT.
Verified encoded hashes, schedule IDs/groups/keys against diagnostic and recheck metadata, image digests, admitted leakage flags and P305T train split/hash.
CPU preparation sampled all 10 source/track combinations. No independent Dev/Holdout comparison.
GPU 0 ARC 2,400+600+426 → Riddle 800+200+100. GPU 1 Picture 1,300+325+96 P305T → Object 2,807.
BF16 base, PEFT defaults for trainable precision, 200 language linears, r/α 64/128 then 32/64. Chosen 1 epoch, LR 2e-5 cosine, accumulation 8.
Output loras/<subject>/checkpoint, periodic saves every 100 steps. Frozen trees read-only.
MB archive SHA-256 67fbe10bc8f6b46d5913e556adee7e5d9b20e6eed23a1034cb19fda8c6640c0e verified.
base_mb/model.safetensors SHA-256 707993b0f7cde77eccd86fa372526717f5af48f189c378472299bc2938197db1
Merge PASS, scale 0.8 BF16, zero residual LoRA, 3/3 argmax [11751,220,98116] before/after/reload.
17:59:05 snapshot, supervisor 3127757, V8 directory 11 GiB. Both jobs started 17:57:25.
GPU 0 ARC PID 3295626, step 19/429 loss 0.9660, compute ETA 18:28 → Riddle queued (138 steps, no PID).
GPU 1 Picture PID 3295628, step 25/216 loss 1.4679, compute ETA 18:10 → Object queued (351 steps, no PID).
Recent mean step times exclude checkpoint I/O. Same-card rates suggest Riddle ~18:38 and Object ~18:29, low confidence.
No checkpoint verified yet. Each successor waits for its predecessor's successful exit and adapter file.
