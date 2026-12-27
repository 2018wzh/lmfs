# W74 · V10 Track 2A · 2026-12-27

5,213 rows. All 4,613 executable targets passed Python sandbox replay from disk (100%).
- Riddle 1,200 · 600/600 TIR exact across eight families, 600/600 direct answers matched V9 source. bank52_leakage_hits == 0
- Math 1,500 · 1,131 V9 + 369 new. Fraction 1,500/1,500 exact, 171 decimals, max 191 tokens (tmp_mb/tokenizer.json). bank52_leakage_hits == 0
- ARC 2,513 · 1,938 XL + 575 CoT. 2,513/2,513 sizes and programs passed, 7,539 train + 2,513 test grids exact. bank52_leakage_hits == 0

Audit used project check_file_leakage and hit with the pinned Bank52 exclusion index, including separate riddle finals.
ECNU-max templates + deterministic synthesis. 0.425700 credits logged in status/ecnu_ledger.json (151 input, 317 output, off-peak).
GPT-6.3-Astra returned HTTP 503 twice. No Astra output used.
L40-via-wzh110 /sata/public/zhw/lmfs-v8/data_v10_sft/ · sha256sum -c SHA256SUMS passed 3/3 at 01:40:23 CST.

    56ad0dd785b87b087db7c9a88637d1fc82b671f5ecbb928db09b6feeeb1022d3  v10_arc_size_prog_sft.jsonl
    6388a6e239930e10aae224b492230ae2ed273a8de2f16c2e88dee43128fef8cb  v10_math_fraction_sft.jsonl
    30b7ac9500ecb95f6f078ab50c23457780232a68f84c8fa28448a2c52db4a2c7  v10_riddle_tir_sft.jsonl
