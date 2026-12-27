# W90 · Raw Qwen3.5-4B-Base · Official Dev 28 · L40 GPU 1 · 2026-12-27
**129/392 (32.9082%) · 58.392857/160** · Final P95 8,876.912 ms scored, 8,617.845 ms across 448 including unweighted Object.
235 wrong, 28 review (zero credit). 117 scored submissions tagged EMPTY_OUTPUT.

| Subject | Correct | Accuracy | Contribution /160 | P95 ms |
|---|---:|---:|---:|---:|
| ARC | 5/56 | 8.9286% | 1.785714 | 12968.612 |
| Picture | 23/56 | 41.0714% | 8.214286 | 927.223 |
| Poem | 1/56 | 1.7857% | 0.357143 | 4729.837 |
| Riddle | 6/56 | 10.7143% | 2.142857 | 1573.850 |
| Math | 25/56 | 44.6429% | 8.928571 | 3408.607 |
| Code | 45/56 | 80.3571% | 24.107143 | 3612.178 |
| Cast | 24/56 | 42.8571% | 12.857143 | 423.918 |

Seed 6101, concurrency 4, 448 unique Dev IDs verified, calib_requests=0, locked_holdout_requests=0.
Raw lmfs-v5/base, no LoRA, V8/V9/V10 defaults off, arc_cpu_solver=False. vLLM 0.35.0 BF16, 8192, prefix cache off.
Shared GPU, native sampler, 3 GiB KV cache, cancellation pretest at 500 ms. Available RAM before launch 224.7 GiB.
Cleanup verified · server 725910 and engine 727254 gone, W90 GPU 1 usage 0 MiB, port 18091 bind passed.
Evidence on L40 · /sata/public/zhw/lmfs-w90/out/dev_v41_{run,summary}.json and dev_v41_details.jsonl
