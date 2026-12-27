# W19 · 172 H800 GPU 3 · Dev 28 · 2026-12-25
Runtime 49/49 SHA-256 matched, including connect_agent.py and its tests. V8 venv pytest **240/240 passed** (232 historical + 8 connection).
CPU BF16 safe merge of MB × 0.8 onto ../final-retest/base-models/Qwen3.5-4B-Base → base_mb. MB archive SHA-256 matched.
Zero residual LoRA keys, clean reload, 3/3 argmax parity before merge, after merge and after reload [11751, 220, 98116]. cast_v2_serve PEFT load passed.
W2B defaults, V8_LORA_ROUTE=1, V8_LORA_MAP='{"cast":"cast_v2"}', V8_CAST_STITCH_MEAN=1. Isolated V8 runners used W12 scope and stitch patches.
vLLM 0.35.0, CUDA 13 venv compiler, prefix caching on, utilization 0.200885, 16,384 MiB budget, max LoRAs 8, rank 128, context 8192, concurrency 4.
Each seed covered 448 unique Dev submissions. Subjects show correct /56. Object has zero weight. Stable uses the L40 MB 244-ID reference.

| Seed | Math | ARC | Code | Cast | Poem | Picture | Riddle | Object | /160 | Stable /244 | EMPTY_OUTPUT | P95 ms | Peak process MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6101 | 33 | 28 | 47 | 31 | 51 | 35 | 29 | 2 | 104.642857 | 240 | 1 | 6001.382 | 17156 |
| 6102 | 34 | 27 | 48 | 31 | 51 | 35 | 29 | 2 | 105.178571 | 240 | 0 | 5921.605 | 17156 |

**Zero-empty target missed on 6101.** Code bank-26-11 had nonempty model text, fast AST fallthrough and no valid final submission.
Both seeds had 201 Cast calls routed to cast_v2, no other adapter routes, 0 HTTP 400, 0 Calib and 0 Holdout requests.
Both cancellation preflights were inconclusive (zero token delta, cancellation confirmed, zero running). The runner logged this and continued grading.
200 ms samples peaked at 17,165 MiB device-wide and 17,156 MiB per process (<20 GB). Both servers shut down. GPU 3 returned to 0 MiB and port 18623 was released.
Remote evidence under /ai/lmfs2026/wzhgjz/v8/w19/run{6101,6102}/ includes dev28 summaries, details, server logs, routes and memory samples.
