# W95 · ECNU thinking on Official Dev 28

**Max ON leads at 145.0000 Strict and 145.5357 Clean.** Plus high and low tie at 308 Strict correct. High gains six Code answers but loses six elsewhere, gaining 0.8929 weighted. Clean favors low by 0.8929.

Plus high used 21.36% more reasoning tokens than low. Paired counts rose on 296 questions, fell on 89 and tied on 7 (median change +51.5). This supports a behavioral difference on Dev. Max high used fewer reasoning tokens than low on both probes, so only default ON was run.

|Run|Grade|ARC|Picture|Poem|Riddle|Math|Code|Cast|Correct|Weighted /160|Δ vs OFF|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|ecnu-max-off|Strict|18/56 (32.14%)|53/56 (94.64%)|40/56 (71.43%)|39/56 (69.64%)|31/56 (55.36%)|41/56 (73.21%)|56/56 (100.00%)|278/392 (70.92%)|116.6071 (72.88%)|—|
|ecnu-max-off|Clean|18/56 (32.14%)|53/56 (94.64%)|40/56 (71.43%)|39/56 (69.64%)|31/56 (55.36%)|52/56 (92.86%)|56/56 (100.00%)|289/392 (73.72%)|122.5000 (76.56%)|—|
|ecnu-plus-off|Strict|10/56 (17.86%)|41/56 (73.21%)|26/56 (46.43%)|29/56 (51.79%)|16/56 (28.57%)|44/56 (78.57%)|50/56 (89.29%)|216/392 (55.10%)|93.9286 (58.71%)|—|
|ecnu-plus-off|Clean|12/56 (21.43%)|41/56 (73.21%)|27/56 (48.21%)|30/56 (53.57%)|16/56 (28.57%)|52/56 (92.86%)|50/56 (89.29%)|228/392 (58.16%)|99.6429 (62.28%)|—|
|ecnu-max-on|Strict|48/56 (85.71%)|56/56 (100.00%)|44/56 (78.57%)|44/56 (78.57%)|55/56 (98.21%)|53/56 (94.64%)|53/56 (94.64%)|353/392 (90.05%)|145.0000 (90.62%)|+28.3929|
|ecnu-max-on|Clean|48/56 (85.71%)|56/56 (100.00%)|44/56 (78.57%)|44/56 (78.57%)|55/56 (98.21%)|54/56 (96.43%)|53/56 (94.64%)|354/392 (90.31%)|145.5357 (90.96%)|+23.0357|
|ecnu-plus-low|Strict|36/56 (64.29%)|53/56 (94.64%)|40/56 (71.43%)|31/56 (55.36%)|56/56 (100.00%)|41/56 (73.21%)|51/56 (91.07%)|308/392 (78.57%)|126.4286 (79.02%)|+32.5000|
|ecnu-plus-low|Clean|36/56 (64.29%)|53/56 (94.64%)|40/56 (71.43%)|31/56 (55.36%)|56/56 (100.00%)|51/56 (91.07%)|51/56 (91.07%)|318/392 (81.12%)|131.7857 (82.37%)|+32.1429|
|ecnu-plus-high|Strict|33/56 (58.93%)|53/56 (94.64%)|39/56 (69.64%)|31/56 (55.36%)|55/56 (98.21%)|47/56 (83.93%)|50/56 (89.29%)|308/392 (78.57%)|127.3214 (79.58%)|+33.3929|
|ecnu-plus-high|Clean|33/56 (58.93%)|54/56 (96.43%)|39/56 (69.64%)|31/56 (55.36%)|55/56 (98.21%)|53/56 (94.64%)|50/56 (89.29%)|315/392 (80.36%)|130.8929 (81.81%)|+31.2500|

W89 OFF checkpoints re-used. Strict uses original answers. Clean applies W91 extract_clean (including full-image Cast candidate extraction) before the same ev.grade. W89 Plus replay matches all 392 W91 cleaned strings and grades. Only correct earns points. First five subjects weigh 20 each, Code and Cast 30 each.

## W95 usage

|Run|Input|Output|Total|Reasoning|Nonzero|P95 s|Length|Empty|Reviews S/C|429|Credits|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|ecnu-max-on|141843|223221|365064|209335|392|50.633|11|11|13/13|63|310.418100|
|ecnu-plus-low|147836|227873|375709|212160|392|50.201|18|17|28/28|31|84.727808|
|ecnu-plus-high|147836|274359|422195|257470|392|62.245|21|20|29/28|45|99.561856|

24 probe calls cost 1.771600. Total estimated 496.479364 credits, ledger upper 496.479364. Attempts {'success': 1200, '429': 144}. W89 rates per million adjusted tokens (input − 0.9 × cached + 4 × output) are 300 Max and 80 Plus. No invoice verification. P95 uses nearest rank for successful HTTP attempts, excluding backoff. Reasoning is included in output.

## Paired Math probe · reasoning tokens

|Parameters|Max 09 / 10|Plus 09 / 10|
|---|---:|---:|
|enable_thinking=true|0 / 0|0 / 0|
|+ thinking_budget=256|0 / 0|0 / 0|
|enable_thinking=true + reasoning_effort=low|47 / 56|39 / 29|
|enable_thinking=true + reasoning_effort=high|42 / 37|100 / 51|
|thinking.type=enabled|36 / 32|118 / 52|
|thinking.type=enabled + thinking_budget=32|43 / 65|119 / 51|

Same bank-01-09 and bank-01-10 for both models. Max ON uses thinking.type=enabled. Plus uses the low and high rows exactly. All requests use max_tokens=4096, original prompts and original unmasked image_url where supplied. Workers Max 4 and Plus 6. The 32-token cap was exceeded. Two samples cannot establish independent server tiers.

W83 cards loader with relocated paths, 28 SHA-256 checked Dev banks, Object excluded. W89 evaluator SHA-256 verified. Calib 0, Holdout 0, local GPU 0, SSH 0. [Checkpoints and scripts](w95_ecnu_thinking/).
