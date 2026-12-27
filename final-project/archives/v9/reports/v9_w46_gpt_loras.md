# Worker 46 | V9 GPT LoRA gates

L40 GPU 1, port 18091, Dev seed 6101. Each pair used 56 matching unique IDs, concurrency 4 and 8192 context.
All six arms used the W43 200 ms diagnostic cancellation preflight after 80 ms retries failed.

| Candidate | Baseline | Base /56 | New /56 | Empty base/new | Required /56 | Decision |
|---|---|---:|---:|---:|---:|---|
| riddle_gpt_v9 | p305t_delta_r128 | 30 | 30 | 0/0 | ≥31 | Tie, no delta extracted |
| arc_gpt_v9 | base_mb | 26 | 28 | 0/0 | ≥28 | Export |
| code_gpt_v9 | base_mb | 49 | 46 | 0/0 | ≥50 | Reject |

ARC used runtime_w43 with V9_DEFAULT=1 and V9_ARC_COLOR_TTA=1. The fresh baseline was 26 versus W43's 27.
Riddle and Code used normal V8 decoding. Riddle used frozen P305T plus the candidate, without clue parsing.
All trained sequentially with rank 16, alpha 32 and cosine decay. Worker-44 input checksums matched.
Riddle used 851 rows, 180 steps, LR 4e-6 and KL 0.20. ARC and Code used LR 3e-6 and KL 0.25.
ARC used 575 + 246 train/programs replay rows for 150 steps. Code used 320 + 137 train/fast rows for 120 steps.
ARC restarted before step 1 after filling missing replay prefix fields from the original prompts.

Verified L40 export in /sata/public/zhw/lmfs-v8/w46/exports/arc_gpt_v9/ (400 BF16 tensors, zstd round trip checked).
SHA-256
```
94483ee5d00cddea852a33267750fa8b024c22dc21dea28971c27604d9945afb  adapter_config.json
b8b2d2a2c2bf0ba1698d91f64f5e0e2d45b61921667de600902fc0518b875203  adapter_model.safetensors
a8dff1af762a341ba63b4bc69b6fe1aa64db818d17b7ed3a8b6bdcda7140d84d  adapter_model.safetensors.zst
```
Evidence under lmfs-v8/w46 and evals/w46. Final GPU 1 check showed 17 MiB, 0% utilization and port 18091 free.
