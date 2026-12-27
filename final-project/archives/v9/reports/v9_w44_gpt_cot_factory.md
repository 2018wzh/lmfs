# Worker 44 | V9 compact supervision | 2026-12-26
3,241 rows across five files, 2,390 distinct prompts. Use one riddle mode per experiment.
All saved rows and files passed the pinned bank52 checks and w4gate. `bank52_leakage_hits == 0`.
Only training records, authored inputs and precomputed exclusion fingerprints were used.
V8 prompt builders and local V8 sandbox replay via `scripts/w44verify.py`.

| Task | Rows | Verification |
|---|---:|---|
| Math | 644 | 644/644 exact (100%), ≤120 target tokens. 284 text adaptations of training grids and 360 new instances in 12 families. |
| Riddle | 851 | 400 training and 451 curated or authored. Short answers only. |
| Compact riddle | 851 | 851/851 prompt and answer matches (100%), ≤22 tokens. Semantic uniqueness unproven. |
| ARC-style | 575 | 2,300/2,300 grids exact (100%), three examples and one test each. 72 rule combinations before orientation. |
| Python | 320 | 3,589/3,589 assertions passed (100%), ≥5 per task, six algorithm families. Tests local in `status/w44_checks.json`. |

Math comments give the setup, `result` computes the value, and `meta.answer` stores it.
Counts include procedural variants. Difficulty, teacher model identity and score gains are unverified. No training run.
L40-via-wzh110 verified all five files using `sha256sum -c SHA256SUMS` in `/sata/public/zhw/lmfs-v8/data_v9_gpt_cot/`.
Remote SHA256SUMS digest `4fafcecd89d708627b131fc1f82a8117cf525f460e33987163bbb457486a04fe`.

```text
cf603867ffd2ede76484a1e2a4cd737716d34ee600f3ab78c3a86c6b29b289ac  v9_gpt_arc_cot.jsonl
1bd0673e7c0271f92bd864d047aa821b0d21573673606e456bad76ba2d3ef0a4  v9_gpt_code_cot.jsonl
fd2d9bc3cba0d581d7a5897dd578c1c28b699d6c935274609bd15e7219f62e19  v9_gpt_math_cot.jsonl
af922e575843d10122f3a2a063aa45ac934a11fc32d19ce811a253fc028236b0  v9_gpt_riddle_compact_cot.jsonl
e63d645cf08a509966d0d3bf6e56f1f3a19bcdd19fb27e44dead69f459e7b216  v9_gpt_riddle_cot.jsonl
```
