# Worker 42 · V9 Phase 2A · 2026-12-26 CST
Dev 28, seed 6101, L40 GPU 0, port 18090. Each comparison matched all 56 IDs.
| Subject | Baseline | Candidate | Correct | Empty (base → new) | Gains / losses | Decision |
|---|---|---|---|---|---|---|
| Riddle | p305t_delta_r128 (W41) | P305T + riddle_cot_v9, graceful | 30 → 28 | 0 → 0 | 4 / 6 | No SVD |
| Math | base_mb | base_mb + math_mopd_v9 | 29 → 29 | 0 → 0 | 2 / 2 | No BF16+zst |

- Riddle took the last nonempty cleaned answer after </clue>, falling back to tag-stripped lines. Strict W41 scored 21/56. Seven of 12 prior blanks became correct.
- Math ran base then adapter back-to-back. The W41 harness used its 200 ms cancellation preflight retry for both candidates, but not Math base.
- Only v8ready/train/calculation and data_gen_v2/math_calc_v2.jsonl supplied training data. Dev was evaluation-only.
- 579/1,308 base_mb drafts passed exact Python sandbox checks. Final math_mopd_v9.jsonl has 500 correct student replays and 500 Qwen4 corrections, including 76 image rows.
- All 1,000 targets matched numeric references exactly. Serialized audit verified bank52_leakage_hits == 0.
- Dataset SHA-256 dde0c1a80941fd1195529bf5ef7b1bbd712bfce6531c621d4a6dad767e2f4099 matched on L40.
- Direct campus access timed out. SSH skill ran four HTTP workers on RTX3090x2-via-n100 against local QEngine qwen4-35b-a3b.
- /v1/completions returned 404. Chat supplied generated-token top-5 but no prompt scores. Teacher saw student drafts and reference code for corrections.
- Single base_mb rollout snapshot with generated-token KL, not live rescoring of arbitrary student prefixes during training.
- Renormalized over 4–5 aligned alternatives at 41,945/42,527 solution tokens. Loss = CE + 0.5 teacher KL + 0.3 frozen-MB KL.
- Rank 16, α 32, cosine LR 3e-6, 167 steps, 1,000 distinct samples. Peak sampled training VRAM 12,688 MiB.
- No exports. L40 evidence under /sata/public/zhw/lmfs-v8/{w42,evals/w42,loras/math_mopd_v9}. Local data in v8/status/w42.
- 10:20 CST GPU 0 idle at 17 MiB and 0% utilization. Port 18090 free.
