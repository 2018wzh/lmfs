# W60 · picture_v4_gen2_v9 promoted · 2026-12-26 15:46 CST
L40 GPU 0, port 18090, runtime_w59, base_mb, V9_DEFAULT=1, seed 6101, concurrency 4.
Dev 28 only, calib=0, holdout=0. Each subject routed to the named adapter. Changes relative to V3 TTA off.
|Adapter / subject|PIC_TTA|Score|Rescued / regressed|P95 ms|Empty / timeout|
|---|---:|---:|---:|---:|---:|
|V3 Picture|0|39/56|—|3873.08|0 / 0|
|V3 Picture|1|40/56|1 / 0|5027.64|0 / 0|
|V4 Picture|0|45/56|6 / 0|3980.38|0 / 0|
|V3 Riddle|0|28/56|—|1596.12|0 / 0|
|V4 Riddle|0|27/56|1 / 2|1585.62|0 / 0|

TTA off, 67 → 72/112 (+5). Picture +6, Riddle −1. V4 passed the total and zero-error gate. V4 + TTA untested.
SHA-matched training shards, w4gate.safe passed for all included rows, bank52_leakage_hits == 0. All Picture images SHA/PIL verified.
All 1,369 gen2 + 317 v8ready fast Picture + 190 fast Riddle. Excluded 8 Picture and 10 Riddle failing screening.
2,500 draws including repeats, 20% Riddle. Continued picture_v3_delta_r128 (r=α=128), BF16, LR 4e-6 cosine, frozen V3 KL 0.15.
First attempt reached allocator cap. Restarted from V3 with gradient checkpointing. 250 steps × 10, 2005.92 s, mean loss 0.719644, mean KL 0.307186.
Successful run sampled peak 14,398 MiB. All 400 BF16 tensors verified. Export under /sata/public/zhw/lmfs-v8/w60/exports/picture_v4_gen2_v9/.
Published /sata/public/zhw/lmfs-v8/loras/picture_v4_gen2_v9/ and sibling .tar.zst + .sha256, archive comparison and checksum passed.
Archive SHA-256 ccb497ff33c323827301dfd0dc80f5b332293ecdef26d3fc828fc46c3309bb7e
Adapter SHA-256 a176100cea55cafb7b385ddf103590ea2852087a244158095b82567161948ada
Launch available 219 GiB (free -g column 7). Final GPU 0 idle 17 MiB, 0%, port 18090 free.
