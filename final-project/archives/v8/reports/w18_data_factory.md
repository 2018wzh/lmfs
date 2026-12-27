# Worker 18 · V8 data factory · 2026-12-25 CST
4,300 distinct prompts under data_gen_v2. Local CPU only, zero API requests for these files.
- [PROGRAM] 1,500 tasks, 56 family labels. V8 sandbox replay matched all 4,493 examples and 1,500 tests.
- [CALC] 1,200 bilingual-set problems, 12 templates. 1,200/1,200 execution matches. Numeric answer in final only.
- [CODE] 600 tasks, 8 parameterized families. 600/600 passed 3,600 assertions without stdout.
- [POEM] 500 forward + 500 reverse. 1,000/1,000 reconstructions matched. No executable target.
Runtime builders from runtime/contracts/prompt_protocol.py. Cast uses [CAST] A–I, no new cast data.
scripts/audit18.py replayed serialized data. w4gate.safe and check_file_leakage gave bank52_leakage_hits == 0 for each file.
bank52 SHA-256 001f64aa124ab63c575468adab94e92368c56f61ee6e36f6074cb16482b116fa
Poem generation used 274 v8ready train work IDs in the public edition. Excluded normalized 3-grams and segments >=2 chars from the 31 other works.
No verse index in bank52. Independent blind or unseen line overlap cannot be certified. A source inspection surfaced reserved snippets, never used in generation or teacher input.
H800 lmfs-ass4-wzhgjz /ai/lmfs2026/wzhgjz/v8/data/gen_v2/ · remote sha256sum -c passed 5/5.
SHA256SUMS SHA-256 275b75805d7a2605371a5bf7b5d8eb45870abd863ced8dc6358be937abfde6e9
6d5ad68c60824a44e06eeae60ffd9f4f3a2ad24d5061c8b423a19c555ccbbd10  arc_program_v2.jsonl
73656b97b40dd92c964ababdc872e389f83a87aaf25ce9d229371e8e6857aac8  code_python_v2.jsonl
110c0b1378313ab78e5c440f390471ef12ad7bc9a432d8c0cc35047a6dc10476  manifest.json
4105b969bdbc891daa665fe1e4a255d860020ee2806f4720e6534940f5f9041f  math_calc_v2.jsonl
2c41f30571f658587f1c95e7ac49dc7a3dee1e49cffad81788b5c705365d5191  poem_shijing_v2.jsonl
22:00 W4 inspected PID 8500 (ecnu_enrich.py night, 64k), replaced with capped copy PID 43320. 300 max solution/answer candidates, separate from SFT.
W4 cap 10,000 including pilot ledger 35.0922. W18 22:05 PID 90784, scripts/ecnu_v2_offpeak.py --night, 50,000 ceiling. Combined <=60,000 by ledger.
W18 preflight 450 batches of 10 riddles targeting 2,000 accepted, 150 each math/code/picture. Caption metadata only. 900 requests × 20 reserved = 18,000 planned upper.
Single writer, 4s delay, 429 backoff, persistent reservations and audited JSONL in status/w18_night. Images relative to v8ready/train.
Both timers observed waiting at 20:38 CST, dependent on Windows session. Night yields, billing and riddle correctness unverified.
