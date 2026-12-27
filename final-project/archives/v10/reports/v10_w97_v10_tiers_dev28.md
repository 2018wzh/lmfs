# W97 · V10 Final on Official Dev 28

A800 80GB PCIe · 37563 · GPU 0 · seed 6101 · 28 verified Dev banks · Calib 0 · Holdout 0. One warm W94 server, loopback only.

|Tier|Cards|Strict /160|Clean /160|P95 all (s)|P95 scored (s)|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|
|1 · Direct ×4|392|70.178571 (43.86%)|70.178571 (43.86%)|3.237|3.237|16,802|
|2 · Production ×1|448|106.428571 (66.52%)|106.428571 (66.52%)|5.348|5.800|17,264|
|3 · Production ×4|448|104.642857 (65.40%)|104.642857 (65.40%)|7.557|8.261|17,264|

|Subject|1 Strict|1 Clean|2 Strict|2 Clean|3 Strict|3 Clean|
|---|---:|---:|---:|---:|---:|---:|
|ARC|11/56 (19.64%)|11/56 (19.64%)|15/56 (26.79%)|15/56 (26.79%)|15/56 (26.79%)|15/56 (26.79%)|
|Picture|39/56 (69.64%)|39/56 (69.64%)|45/56 (80.36%)|45/56 (80.36%)|45/56 (80.36%)|45/56 (80.36%)|
|Poem|47/56 (83.93%)|47/56 (83.93%)|52/56 (92.86%)|52/56 (92.86%)|50/56 (89.29%)|50/56 (89.29%)|
|Riddle|31/56 (55.36%)|31/56 (55.36%)|30/56 (53.57%)|30/56 (53.57%)|30/56 (53.57%)|30/56 (53.57%)|
|Math|16/56 (28.57%)|16/56 (28.57%)|33/56 (58.93%)|33/56 (58.93%)|33/56 (58.93%)|33/56 (58.93%)|
|Code|0/56 (0.00%)|0/56 (0.00%)|50/56 (89.29%)|50/56 (89.29%)|48/56 (85.71%)|48/56 (85.71%)|
|Cast|35/56 (62.50%)|35/56 (62.50%)|32/56 (57.14%)|32/56 (57.14%)|32/56 (57.14%)|32/56 (57.14%)|
|Total|179/392 (45.66%)|179/392 (45.66%)|257/392 (65.56%)|257/392 (65.56%)|253/392 (64.54%)|253/392 (64.54%)|
|Review|42|42|37|37|37|37|

## W88 comparison

- ×1 vs 106.964286 at seed 6101. Strict Δ -0.535714/160, P95 Δ -0.613 s. Object 2/56 excluded. Empty 0, solver errors 0, HTTP 400 count 0.
- ×4 vs 105.892857 at seed 6101. Strict Δ -1.250000/160, P95 Δ +0.130 s. Object 2/56 excluded. Empty 0, solver errors 0, HTTP 400 count 0.

Both loads scored below W88. At ×1 only Cast bank-24-14 changed from correct to wrong with the same mask. At ×4 Picture lost one, Poem two and Code one, while Math gained one. These runs cannot isolate cleanup as the cause. [W88](v10_w88_final_upgrade.md) also reported 106.071429 at ×4 with seed 6102.

## Protocol

- Direct used four clients, one chat completion per original prompt with unmasked images, temperature 0 and 1,024 tokens. Picture/Riddle → pic3, Cast → cast-v8, others → base_mb. One length finish. Code had 42 syntax failures and 14 zero-pass submissions. Sampled answers contained bare function bodies. No signature repair.
- Production used W94 solvers, protocol and backend with the archived W88 offline driver adapted to the fixed registry. Cast used two visible tiles. Differences from direct include input visibility and answer formatting as well as test-time compute.
- Strict counts only ev.grade correct. Review earns zero. Clean applies W91 text and vision extractors to submitted answers and regrades changed strings with the same evaluator. Weights 20 each except Code and Cast at 30. P95 uses nearest rank, HTTP time for direct and final solver time for production.
- Peak is sampled gjzwzh GPU 0 process memory during each tier. The automatic stop failed on a trailing CR. After verified manual SIGTERM, gjzwzh used **0 MiB** and 127.0.0.1 port **28635** passed a bind test.

[Summaries, details and scripts](w97_v10_tiers/) · [Cleanup](w97_v10_tiers/cleanup)
