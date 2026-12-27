**Worker-20 complete.** All 3,985 new rows passed `bank52_leakage_hits == 0` and were uploaded to H800 with SHA-256 verification.

| Dataset | Rows |
|---|---:|
| Cast multimask | 2,602 |
| Cast Soft-KL | 14 |
| Picture PIC_V2 | 1,369 |

QEngine completed 414 requests in 75.77 seconds with zero errors.

**Coverage caveats**
- Worker-4 already covered all 268 original Cast portraits. Only 14 additional eligible portraits remained.
- Picture uses 400 unique images across inference prompt variants. Of these, 169 matched the teacher exactly and 231 retained source-verified labels with disagreement tags.

All 3,024 remote checksum entries passed. No L40 usage.

[Report with SHA-256 hashes](./lmfs-champ/v8/reports/w20_visual_data.md) · [Dataset manifest](./lmfs-champ/v8/data_gen_v2/manifest.json)