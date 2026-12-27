# Worker 1 · LMFS V8 · 2026-12-25 CST

- Requested local/L40/3090 directories ready. Frozen V5–V7 read only.
- MB download PID 88572 (child 77196), 17:06:38 snapshot 48,824,320 / 379,980,414 bytes (12.85%). Long timeout 8000 s.
- Stage PID 62392 waits for SHA-256 67fbe10bc8f6b46d5913e556adee7e5d9b20e6eed23a1034cb19fda8c6640c0e then copies to L40 and verifies. See status/stage.log and stage.err.
- All five config/tokenizer files verified against 5090 at both destinations. MB rank 128 requires merge before rank-64 serving.
- L40 /sata/public/zhw/lmfs-v8/scripts/merge_mb_on_l40.sh executable. Shell/Python syntax, PEFT config/imports passed. Merge pending, no auto-run.
- CPU BF16 scale 0.8, safe merge, zero residual LoRA and three argmax checks before/after/reload required before publishing base_mb.
- ZIP SHA-256 local = L40 = 60f10f0ad3b800f4f28303c09eee6d7bee32934e2fdc36601fcb5ebcd3900454. Unpacked, 11,544 manifest checks passed.
- Supplemented missing reader scripts. scripts/read.sh runs check_reader.py v8ready against V6 model files pinned by V7 manifest. PASS 21 pairs, 10 tracks.

## L40 GPU 0 · 180 s · vLLM 0.35.0 · candidate_v6_p305t_trace2
- PASS 16.0 GiB budget (0.36045), eager, 4096 context, 8 sequences, one image, LoRA enabled 8 slots/rank 64. No adapters loaded. A100 untested.
- Peak 15,326 MiB (14.967 GiB, 16.070 GB), 50 ms device sampling, below 20 GB. No bound on sub-sample spikes or eight populated slots.
- Synthetic image chat HTTP 200. score IDs 32/33 text −0.46369/−1.33869, image −24.78125/−28.93750. Active stream CancelledError then zero running/waiting.
- Application shutdown complete, GPU back to 19 MiB. Python resource tracker warned of one semaphore. L40 status/{server.log,vram.csv,probe}.

## Teacher feasibility · CPU only
- L40 all seven mirror API 502, upstream connection errors. Local HF HTTP 206 first 64 weight bytes for each, no full downloads. Parent claims from HF metadata.
- [SigLIP SO400M](https://huggingface.co/google/siglip-so400m-patch14-384) Apache-2.0 PASS cached DNR/weights/uso-hoeido-base/siglip 384/14 CPU finite [1,1152]. Exact upstream revision unverified.
- [DINOv2 registers](https://huggingface.co/facebook/dinov2-with-registers-base) Apache-2.0 optional standalone encoder after staging. Use SigLIP now.
- [CCIP](https://huggingface.co/deepghs/ccip) OpenRAIL standalone character similarity, defer pending terms and checkpoint review. Use SigLIP.
- H1 [paper-zero](https://huggingface.co/while-ai/paper-zero-rl-format-reward-4b) Apache-2.0 Qwen3.5-4B-Base match. Conditional offline format teacher after staging.
- H2 [Glance-X](https://huggingface.co/Vision-Decision/Glance-X-4B) CC-BY-NC-SA-4.0 Base match, no root adapter_config.json. Defer, use SigLIP.
- H3 [AnyS1](https://huggingface.co/smSquirrel/AnyS1-4B) Apache-2.0 Base match. Conditional after head.pt integration review.
- H4 [GSM8K OPD](https://huggingface.co/DavidBShan/gsm8k-4b-nothink-opd-20260709) Apache-2.0 Qwen3.5-4B parent differs from Base. Skip direct use.
- No H adapter loaded. Keep existing verified supervision until staged and validated.
- 3090 initiated direct TCP to L40 ephemeral port, received 65,536 random bytes, returned matching SHA-256. One-shot test only, authenticated SSH tunnel untested.
- Local python scripts/heartbeat.py wrote status/heartbeat.json for all three hosts.
