# Worker 49 | V9 ARC XL
Generated 1,957 distinct synthetic tasks across 140 composition families (26 base operations, 8 D4 orientations).
1,625 distinct Python targets. Every task has at least two distinct demonstration outputs.
Executed 7,828/7,828 exact matches including 5,871 demonstrations and 1,957 tests, rechecked from serialized prompts.
10,128 unique input grids across XL and W44. Pinned exclusion hashes only.
bank52_leakage_hits == 0 on both XL and the training mix.
Training pool = 1,957 XL + 575 W44 + 844 v8ready/train/programs (25% replay).
SHA-256 verified locally and on L40
- data_v9_gpt_cot/v9_gpt_arc_xl.jsonl  7186b2ae22632dab10225b486e9cee307fa36538e9b8efe12e5278ebc1666a98
- w49/arc.jsonl  f62092c4b9c43501d6beaa855a9e267d4db077f5fb52e050b5df29ec33c9eb70
Pilot stopped after finding constant-output tasks. Corrected run restarted from base_mb.
GPU 0, MASTER_PORT=18090, rank 32, alpha 64, cosine LR 3e-6, frozen-base KL 0.25, accumulation 6.
Completed 300/300 steps, 1,800 samples consumed from the shuffled pool. All losses finite. Final loss 0.51146.
GPU 0 peak sampled every 500 ms was 14,436 MiB. Final 17 MiB, 0% utilization, port 18090 free.
L40 w49/arc_gpt_v9_xl/checkpoint/adapter_model.safetensors (400 FP32 tensors, unpublished)
Checkpoint SHA-256 e502dca5ee7cc1750f84080eebf528cf2225e726848c5532f8842a83ff21d3ea
GPU 0 ARC 6101 with color TTA | arc_gpt_v9 unscored | arc_gpt_v9_xl unscored | empty counts unknown.
The W46 evaluator reads Dev tasks, prohibited by the isolation rule. W46's historical GPU 1 score was 28/56.
No paired gate, no BF16 or zstd export, no promotion.
