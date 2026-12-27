# Worker 52 · V9 Strong LoRA corpora
17,540 JSONL rows delivered to `L40-via-wzh110:/sata/public/zhw/lmfs-v8/data_v9_strong/`.
All three passed W4 safe and check_file_leakage with the pinned bank52 index.

| File | Rows | Verification | bank52_leakage_hits |
|---|---:|---|---:|
| v9_strong_riddle_4k.jsonl | 4,012 | 100% short format and normalized uniqueness | 0 |
| v9_strong_poem_rev_3k.jsonl | 10,980 | 100% stanza reconstruction | 0 |
| v9_strong_math_schema_2k.jsonl | 2,548 | 100% Python replay and exact numeric match | 0 |

Riddles retained 992 train, 449 GPT and 151 W18 after screening and deduplication, plus 2,420 new. Semantic correctness was sampled only.
Poetry used the 274-work whitelist and W18 31-work trigram and segment exclusions. 272 works contributed all 2,744 eligible distinct pairs both ways plus context variants.
The mix is 7,137 reverse (65%), 2,745 forward (25%), 549 title/stanza reverse and 549 middle (10% combined).
Math includes 1,200 v2, 644 GPT, 108 additional train grids and 596 new instances across 10 families. Every target uses VARS, EQ and a final result assignment.
New generation was local. ECNU spend was 0 credits with no billable calls or ledger changes.
L40 sha256sum -c passed 3/3. SHA256SUMS digest is 9746fba2fd65b19f8a6a25053e7d7504cd1db4b6b7e2b1c2da3d03848c8d6e11.

```text
45f1f2e07fda4a19eba1f9be761d5c94b8ec29fe6d703ed3f561840447116ac1  v9_strong_math_schema_2k.jsonl
eceffcd9cd770ca5b9b28b546dd6cc73a1e33b92d78bb2ef79d14d512c4552d5  v9_strong_poem_rev_3k.jsonl
b982edaed89864af2fd250121811dc03a032c86715bdb0c2ee3af76410fd2482  v9_strong_riddle_4k.jsonl
```
