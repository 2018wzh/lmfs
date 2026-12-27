# Worker 47 · V9 Math · 2026-12-26
L40 GPU 0 only, port 18090, Dev Math seed 6101, concurrency 4. Each pair matched 56 unique IDs.
Separate baselines because A used the W42 runtime setup and B used the isolated runtime_w47 copy.
All launches had ≥161 GiB free. Both candidate runs logged cancellation preflight retries.

## A · LoRA
| Base_mb | math_gpt_v9 | Gains / losses | Empty base / new | Decision |
|---:|---:|---:|---:|---|
| 32/56 | 25/56 | 1 / 8 | 0 / 0 | Reject, no BF16+zst export |

644 GPT chains + 500 W42 correct base_mb replays. All bank52_leakage_hits were zero. Dev used only for evaluation.
Training JSONL SHA-256 `2acd782116ef024183d090c496aa8e5c8ee86a1cbbc7b7cc232a152657a1c002`.
Rank 16, α 32, cosine LR 3e-6, CE + 0.3 frozen-MB KL, accumulation 6, 191 steps (one epoch), peak 14,302 MiB.

## B · V9_MATH_VERIFIED_TTA on base_mb
| Off | On | Gains / losses | Empty off / on | Decision |
|---:|---:|---:|---:|---|
| 30/56 | 31/56 | 1 / 0 | 0 / 0 | Keep opt-in |

V9_DEFAULT=1 in both arms, other V9 levers disabled. Two temperatures (0.35, 0.55) only on disagreement without a majority and ≥1.8 s left.
Three calls added one valid distinct execution in total. Zero plurality decisions adopted. The +1 cannot be attributed to a changed vote.
Local pytest passed 345 unique cases (247 + 165 − 67 shared), including 16 new tests.
Evidence under /sata/public/zhw/lmfs-v8/{w47,evals/w47}. Final GPU 0 at 17 MiB, 0% utilization. Port 18090 free.
