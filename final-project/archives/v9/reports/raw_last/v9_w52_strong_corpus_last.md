**Worker-52 complete.** All three corpora are uploaded to L40, with **17,540 rows**, zero bank52 leakage hits, and remote SHA-256 verification passed.

| Corpus | Rows | Verification | Leakage |
|---|---:|---|---:|
| Riddle | 4,012 | 100% format and uniqueness | 0 |
| Poem | 10,980 | 100% reconstruction | 0 |
| Math | 2,548 | 100% Python execution and numeric match | 0 |

- **Riddle** — 2,420 new questions. Semantic correctness was sampled only.
- **Poem** — Exact 65% reverse, 25% forward, 10% anchored mix.
- **Math** — 596 new problems with fixed-schema solutions.
- **ECNU spend** — 0 credits.
- **L40** — `sha256sum -c` passed 3/3.

[Corpus directory](D:/Workspace/lmfs/lmfs-champ/v8/data_v9_strong/) · [22-line report with SHA-256 hashes](D:/Workspace/lmfs/lmfs-champ/v8/reports/v9_w52_strong_corpus.md)

Frozen V5/V6/V7 directories remain unchanged.

