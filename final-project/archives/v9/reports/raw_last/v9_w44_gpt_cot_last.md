**Worker-44 completed.** All five JSONLs were uploaded to L40 and passed remote SHA-256 verification.

| Dataset | Rows | Verification |
|---|---:|---|
| Math `[CALC]` | 644 | 644/644 exact |
| Riddle short | 851 | Format checked |
| Riddle compact | 851 | 851/851 aligned |
| ARC `[PROGRAM]` | 575 | 2,300/2,300 grids |
| Python `[CODE]` | 320 | 3,589/3,589 assertions |

**Leakage audit:** `bank52_leakage_hits == 0` across all five files.

- [Dataset directory](D:/Workspace/lmfs/lmfs-champ/v8/data_v9_gpt_cot/)
- [Verification report](D:/Workspace/lmfs/lmfs-champ/v8/reports/v9_w44_gpt_cot_factory.md)
- L40 destination: `/sata/public/zhw/lmfs-v8/data_v9_gpt_cot/`

**Limitations:** Counts include procedural variants. Riddle semantic uniqueness, GPT-6.3-Astra model identity, and improvement over `base_mb` remain unverified. No training was launched.