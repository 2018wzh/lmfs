# W37 · V8 RC1 live loopback · L40 GPU 0 · 2026-12-26
- Preflight 183 GiB free, GPU 17 MiB / 0%, port 18090 free. Runtime 49/49 SHA-256 matched, including connect_agent.py and W25 changes.
- base_mb BF16, pic3=picture_v3_delta_r128 (Picture/Riddle), cast-v8=cast_kl_siglip/checkpoint. Four slots, 8192 context.
- CUDA_VISIBLE_DEVICES=0, HF_HUB_OFFLINE=1, VLLM_NO_USAGE_STATS=1. HTTP and WebSockets bound to 127.0.0.1.
- V8_LORA_ROUTE, V8_CAST_STITCH_MEAN, V8_OBJECT_COMP, V8_OBJECT_ADAPTIVE and V8_ARENA_P0 enabled. Hybrid buzz, shadow and Smart Help enabled.
- Synthetic cards only. No training or Dev/Calib/Holdout/Blind16 access. No changes to frozen directories.

## HTTP stress
- 12 requests per level, 64 generated tokens, mixed text, vision, base and both LoRAs. Nearest-rank P95 includes request overhead.
- Concurrency 1 / 2 / 4 → 1.2517 / 1.3525 / 1.4390 s. 36/36 HTTP 200, zero hangs. Peak 14,888 MiB.
- Three individual in-flight stream closes drained to zero running/waiting. All 12 immediate reuse requests succeeded.
- Simultaneous 1/2/4 streams confirmed running after first output. Closing drained both counts to zero in 73/75/76 ms. 12/12 reuse HTTP 200, zero leaked slots.

## Live matches
- Official practice.pk.Game + dispatch, real lmfs.v1 sockets, persistent connect_agent.py vs scripted baseline. Same 16 mocks × 3, two per subject.
- Preview 2 s, default answer/code/help/buzz deadlines. Custom reference grading and practice.checks for code. Scores measure this fixture only.
- V8 W/D/L 3/0/0. Matches 1–3 each 115–20, 16/16 resolved, 14/16 V8 buzz wins, one legal help on Q14.
- Judge buzz_open → accepted V8 buzz P95 4.730 / 1.711 / 5.061 ms. Pooled 1.931 ms (42 accepted buzzes).
- 456/456 deliveries sent. Zero disconnects, crashes, protocol errors, timeouts or illegal help. Three distinct resume keys and codes, fresh scores and help counters.
- Excluded pilots preserved. One stale baseline buzz stalled the initial harness. A 75–30 run timed out on Q11/Q14 with malformed Code/Cast prompts.
- Fixed the baseline and mock prompt formats before the series. No V8 or deadline changes between attempts.
- 1,293 sampled established TCP socket rows were loopback only. No firewall isolation test. Arena and overall peak 14,896 MiB (14.55 GiB, 15.62 GB), sampled every 100 ms.
- Shutdown complete, no worker sessions or port listener, GPU 0 at 17 MiB / 0%. Python resource_tracker warned of one semaphore at shutdown.
- Evidence under /sata/public/zhw/lmfs-v8/w37/ including w37.sha, stress.log, cancel.log, game{0,1,2}.json, mem and sockets.
