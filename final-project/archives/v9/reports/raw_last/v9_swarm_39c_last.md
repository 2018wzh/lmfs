Read-only audit complete. No files modified and no GPU jobs run. The requested report remains in chat pending permission to create the Markdown file.

# Worker-39C — V9 recipe

**1. Latency and stability**

- W33 → W36 6101: 111.43 → 111.07, P95 5.391 → 9.348 s, stability 238 → 237.
- Same A800, vLLM 0.35, BF16, concurrency 4, KV settings and V82 flags. Picture adapter and object switches changed.
- Remote logs show code P95 5.50 → 11.26 s, math 6.81 → 9.28 s, ARC 8.80 → 9.52 s.
- W36’s slowest 23 requests comprise 14 ARC and 9 code. Ten ARC returned the fast answer despite review.
- Fast-path P95 also increased across all eight subjects. W36 control reached 7.65 s. Shared-resource slowdown is plausible, unproven.
- Seven reference misses comprise four riddles, one ARC, one cast and one code. Six recur on 6102. W33 details were discarded.
- **Free candidate:** restore MB for riddle only. W36 control recovered all four stable riddles but scored 29 versus 30 overall. Test before adoption.
- Cap speculative ARC/code review under measured pressure. Preserve verified rescues. No demonstrated free 4-second recovery.

**2. Why training failed**

- Shared `train_lora.py` and `runtime/serving/backend.py` match raw prompts, image marker + newline, no special-token injection or chat wrapper.
- MB BOS is null, EOS `<|endoftext|>` = 248044 matches generation config. Choice targets omit EOS. W28 riddle suffix matches runtime.
- No systemic template mismatch found. Exact W11/W23/W34 historical token sequences and task-specific stop boundaries remain unverified.
- W28/W34 KL regularizes toward the frozen parent on gold prefixes. It supplies no teacher correction on student-generated mistakes.
- W34 verified math targets still lost eight and gained one. Hard-example oversampling, forgetting and decoding-policy mismatch remain credible explanations.
- W30/W31 picture improved **45 → 46** over P305T delta. Most of the gain predates new SFT. W34 P305T riddle still lost three.
- Cast soft distributions preserve competing choices. SigLIP, stitching and KL contributions lack isolated ablations.
- Prioritize student-prefix teacher distillation. Exposure bias remains a hypothesis. Defer DPO/SimPO without reliable preference pairs.

**3. V9 execution plan — CST, proposed only**

- **08:45–09:05** L40 0/1 reproduce RC1 and riddle-MB control. Capture token IDs, stops, queue, TTFT, decode and review traces.
- **09:05–09:35** L40 0 collect train-only math student errors. L40 1 prepare cast disagreements. Dual 3090 Qwen4-35B scores nine-way cast and math continuations.
- **09:35–10:25** L40 0 math pilot r16 α32 LR 3e-6, 100 steps, 50% correct replay, teacher KL + 0.2 MB KL. Require compatible logits.
- L40 1 cast pilot from incumbent, LR 2e-6, 80 steps, retain nine-way soft KL and SigLIP. Preserve original checkpoint.
- ECNU cap 40k credits for independent train-only verification, reserve 23k. Never send Dev, Calib or Holdout.
- **10:25–11:05** Paired subject Dev 6101/6102. Reject ties, stable regressions, empty outputs and latency regressions.
- **11:05–11:40** Full routed Dev on both L40s, swap arms across cards. Require positive paired weighted gain and no stability loss.
- **11:40–11:55** Freeze winning routes, hashes and rollback manifest. Default to RC1 if inconclusive. **12:00 hard freeze.**

Evidence: [W33](./lmfs-champ/v8/reports/w33_37563_vllm035.md), [W36](./lmfs-champ/v8/reports/w36_a800_v8_rc1.md), [W34](./lmfs-champ/v8/reports/w34_l40_hard_distill.md), [W31](./lmfs-champ/v8/reports/w31_picture_delta_merge.md), and remote W36 per-item logs.