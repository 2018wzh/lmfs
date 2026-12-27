# Worker 4 · V8 data · 2026-12-25 17:08 CST

All paths below are relative to lmfs-champ/v8/status. No student training or evaluation was launched.
Only training facts and v8ready/train references supplied teacher inputs. Screening used precomputed exclusion hashes.
bank52_leakage_hits = 0 on every exported row. Object coverage is normalized prompt matching, with no object answer bucket.

## Competitive 20Q
- object_w4.jsonl contains 2,016 distinct games, 1,008 per opponent, 336 training targets and 10,341 turns.
- 6,968 binary asks, 0 inappropriate by the training fact oracle, 2,016 correct and 1,357 wrong guesses.
- object_lora.jsonl has 2,807 unique public prompt/target pairs (1,061 ASK and 1,746 GUESS).
- Uniform posterior over remaining training candidates, top six plus OTHER. Pooled absolute calibration gap 0.002505 on training A turns.
- sim192_rank.jsonl completed 96 seat-swapped pairs on Qwen4-35B-A3B, four text workers.
- Conservative 76–20, aggressive 45–51, combined 121–71, no draws. 448 Qwen decisions, 0 fallbacks.
- Restricted action menu and training targets only. Superseded sim192.jsonl had 395 fallbacks and is excluded.

## Cast
- cast_kl.jsonl has 2,400 training IDs, 268 SHA-verified full originals, 1,740 distinct image/prompt pairs.
- One vision worker. All nine A–I logprobs observed and normalized at T=1. Four prompt retries, no imputed probabilities.
- Join by id. The local file includes four more records than the remote first pass.
- 3090 QEngine PID 226539 running on both GPUs. Workers 493163, 493761 and 496210 exited. No W4 GPU jobs remain.

## ECNU
- 36 daytime Max requests, 12 per subject. Estimated 35.092200 credits from usage, no outstanding reservations.
- ecnu_candidates.jsonl contains 5 answer matches, 28 rejected and 3 invalid responses excluded.
- ecnu_reviewed.jsonl contains 1 Riddle, 1 Code and 3 Math. Added Code case traces and corrected one prefix-flip proof.
- ecnu_ledger.json tracks W4 only. Pilot ceiling 3,000 within daytime 8,000 and total 64,000. Max 2 workers, Plus 3.
- Windows PID 8500 waiting for 22:00 Beijing, up to 100 per subject. Requires a live process and network. Night explanations pending review.
- [ECNU published rates](https://developer.ecnu.edu.cn/vitepress/llm/limit.html) used for estimates. No account balance reconciliation.

## Teammate drops
- B01 inspected via pinned checker source and existing audit only. Original ZIP unavailable for replay.
- scripts/ingest_teammate_zip.py sweeps workspace B02+ on invocation. No new drops. Stages for review, holds Cast rights, executes no supplied code.
- scripts/check_w4.py passed synthetic intake, replay, traversal and duplicate tests plus all paired-game and per-turn screening checks.
