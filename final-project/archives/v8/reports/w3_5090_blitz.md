# Worker 3 · target5090 · 2026-12-25 CST
Root `/data/lmfs2026/wzhgjz/final_project/v8_work/`. Initial physical 4 and 5 idle, 2 MiB each.
MB `../v6_review_1224/sprint7/mb/model/model.safetensors` SHA-256 `0e40a57cdb24ae5c5a63fca974e61fd41dbf526c91186f6a72d28309a3e08ef6`.
## Cross-slot Dev · MB + native85
Frozen per-slot runners copied and hash-checked. Initial wrong-slot guards rejected before inference. Successful configuration swaps only seeds, concurrency 2, active limit 4.
Counts in poem/math/arc/cast/code/picture/riddle order, each /56. Stable set = intersection of mb_tuning and mb_tuning2 correct IDs. Logs under `cross_slot/<seed>/`.
- 6101 GPU 5 · 52/33/27/30/48/34/29 · 2920/28 = 104.285714/160 · 244/244 retained · P95 4756.133 ms · peak 15876 MiB
- 6102 GPU 4 · 51/34/28/30/48/34/28 · 2920/28 = 104.285714/160 · 243/244 retained · P95 4753.331 ms · peak 15658 MiB
Both passed 5 cancellation checks and reported zero Calib or locked Holdout requests.
## Synthetic reference only
Greedy numeric prefix accuracy on 10 Python additions and 10 arithmetic additions each. Logs in `z7_diag/`. Base remains MB.
z7upper, z7lower and z7attn each scored 10/10 Python and 10/10 arithmetic. Ceiling result, no ranking. Completed 17:07:26 after setting job-local CPATH for Triton.
## Inventory
Rows in cast/math/code/poem/arc/picture/riddle/object order, including replay before deduplication.
- w9_v3 1500/1700/2144/1592/1040/750/750/3300
- w10_v4 800/1379/700/950/1192/525/825/1050
- w8_v25_full 4000/3100/3100/2100/2785/1650/2050/1200
- v4_raw 0/1164/0/0/892/203/550/0
## Wave 1
Frozen scan + bank52 exclusions found zero hits in original rows including replay (cast 12984, poem 1360, code 2180, math 1834). See `logs/gate`.
Cast3 uses 3700 image-hash/answer pairs from w9 + w8, 3 cyclic orders each, 1233–1234 correct labels per letter before replay.
Text upload 139 KiB gzip, no images. v8ready train references supply 600 poem, 1440 code and 32 derived multiplication tasks. All 450 fast math rows need images, so image math uses server data.
Public Shijing 305 adds 610 reverse-prefix/end-anchor rows. Same-work diagnostics cannot establish unseen-work generalization.
Original GPU 4 cast stopped externally at 119/1623 without export. Replacement blitz queue uses 4797 cast (one order/image), 2560 code, 3600 math rows with teammate additions. Its gate logs also show zero hits.
All use MB BF16, .venv-train-fla, 24 FLA layers, 200 linear targets, accumulation 8, cosine decay. LR 2.5e-5 blitz cast, 3e-5 cast3, 6e-5 others.
Metrics below give steps, first→last 10-step mean loss, mean unclipped grad norm and median tokens/s. BF16 files under `loras/` have matching .adapter_config.json sidecars.
- GPU 5 poem r32 α64 done 170/170 · 0.705→0.695 · 6.440 · 319 · poem_r32_bf16.safetensors.zst (91.7 MiB)
- GPU 5 code r64 α128 done 320/320 · 0.449→0.091 · 1.230 · 1198 · code_r64_bf16.safetensors.zst
- GPU 4 blitz cast r32 α64 done 600/600 · 0.425→0.396 · 4.148 · 1058.5 · cast_r32_bf16.safetensors.zst
- GPU 4 math r64 α128 done 450/450 · 0.548→0.273 · 3.728 · 1891.5 · math_r64_bf16.safetensors.zst
- GPU 4 cast3 r32 α64 done 1623/1623 · 0.085→0.003 · 2.056 · 846 · cast3_r32_bf16.safetensors.zst (91.36 MiB)
Use cast3 for the requested three-order experiment. SHA-256 210b4be0933e30aee0d8ae1c1f0f8fbc9d16d9bd8d376288aa473f9699779662.
Verified all five compressed hashes against JSON sidecars and decompressed bytes against original weights. Each has 400 BF16 tensors on 200 modules. PEFT stores 10 suffixes and 200 rank patterns.
Logs: logs/poem.log, logs/blitz_{cast,code,math}, logs/cast3.log. W3 training finished by 18:27 CST. Other GPU activity left untouched.
No L40 transfer or adapter Dev evaluation by W3. Training loss alone does not establish score improvement.
