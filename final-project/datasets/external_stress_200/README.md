# External Diverse Stress-Test Benchmarks: `ARC-200` & `Code-200`

Generated deterministically by Worker-101 with **ZERO GPU usage**, **0 edits** to frozen `runtime_v10/` or `37563`, and **strict split isolation** (never read `Calib` or `Locked Holdout`; only hash/name checked against Official Dev 28 prompts in `dev28_text_prompts.json`).

---

## Files in This Directory

| File | Description | Verification |
|---|---|---|
| `arc_200.jsonl` | 200 ARC-style grid puzzles (16 rule families, 3–4 train examples each, exact Dev 28 prompt format) | **200/200** rule-verified (`rule(inp) == out` and `inp != out`), **0** exact-prompt overlap with Dev 28 |
| `code_200.jsonl` | 200 Python algorithmic problems (10 families × 20, exact Dev 28 prompt format, 4–5 hidden `assert` tests each) | **200/200** passed official `runtime_v10` `ev.grade` + `SandboxPool`, **0** function-name or prompt overlap with Dev 28 |
| `code_200_refs.jsonl` | 200 reference Python 3 standard-library solutions (kept separate from `code_200.jsonl`) | **200/200** passed local `exec` and official `ev.grade` |
| `generate_arc_200.py` | Deterministic generator (`random.Random(20261227)`) + verifier for `ARC-200` | Reproducible |
| `code_specs_a.py`, `code_specs_b.py` | Problem & test specifications for `Code-200` (families 1–5 and 6–10) | Reproducible |
| `generate_code_200.py` | Compiler + overlap check + official `runtime_v10` `ev.grade` verifier | Reproducible |

> **Sandbox note**: During verification against `pre_clean_w88_backup/runtime_v10/harness/sandbox.py`, `SandboxPool.verify_code` rejected `assert expr is True/False/None` and `lambda` assertions (reporting `AssertionError`). All `Code-200` assertions were normalized to direct `assert expr == expected` checks so all **200/200** grade as `"correct"` under the official `ev.grade` runner.

---

## 1. `ARC-200` Category Breakdown (16 Rule Families, Total = 200)

| # | Family | Count | Representative Rules |
|---|--------|------:|----------------------|
| 1 | `geometric` | 13 | rot90/180/270, flip H/V, transpose, anti-transpose, wrap shifts, quadrant swap |
| 2 | `color_remap` | 13 | fixed swaps, majority/minority recolor, cyclic shift, threshold/parity remap, unique→9 |
| 3 | `gravity` | 13 | drop down/up, compress left/right, sorted gravity, dual split, barrier wall, selective drop |
| 4 | `scaling_tiling` | 13 | 2×/3× upscale, 2×2 tile, H/V/4-way mirror tile, row/col scale, rot180 checkerboard tile, Kronecker |
| 5 | `bbox_crop` | 13 | all nonzero, largest/smallest component, color marker bbox, strip border, crop+flip/rot90 |
| 6 | `symmetry_completion` | 13 | complete H/V halves, 4-way from TL, unmask 0/8/9 via H/V/rot180/transpose/anti-transpose |
| 7 | `border_frame` | 13 | add/double/zero/replace border, hollow rect, 4/8-neighbor outline, concentric rings, bbox corners |
| 8 | `projection_ray` | 13 | extend marker row/col, cross, connect same-color H/V, 4-way ray cast, count bars |
| 9 | `subgrid_overlay` | 12 | H-split & V-split divider: OR, AND, XOR, priority merge, diff mask, overlap recolor |
| 10 | `pattern_period` | 12 | checkerboard, diag/anti-diag stripes, row/col periods 2–3, fix corrupt cell, tile 2×2 motif |
| 11 | `object_level` | 12 | keep/recolor largest/smallest, delete isolated, area filters, border-touching filters, bbox fill |
| 12 | `count_based` | 12 | row/col counts, binary masks, sorted unique row, fill with maj/min color, drop zero rows/cols |
| 13 | `composition` | 12 | rot90+swap, flip+border, gravity+rot90, crop+upscale, hollow+outline, mirror+border |
| 14 | `stamp_template` | 12 | plus, X-diag, 3×3 filled/hollow, H/V bars, L-shape, 4 corners, 2×2 block |
| 15 | `flood_fill` | 12 | fill box interior (fixed/border color), multi-box, largest/smallest hole, seed fill, fill exterior |
| 16 | `denoise_filter` | 12 | remove 4/8-isolated, majority speckle fix, 1-cell H/V gap fill, pair keep, denoise+crop |
| **Total** | **16 families** | **200** | **Exact Dev 28 format; 0 overlap** |

---

## 2. `Code-200` Category Breakdown (10 Algorithmic Families, Total = 200)

| # | Family | Count | Representative Topics |
|---|--------|------:|-----------------------|
| 1 | `sliding_window` | 20 | longest distinct, min window cover, trap rain water, subarray sum k, exact k distinct, 3-sum |
| 2 | `dynamic_programming` | 20 | LIS, coin change min/ways, house robber circle, 0/1 knapsack, LCS, stock cooldown, max square |
| 3 | `graphs_grids` | 20 | islands, BFS shortest path, cycle/topo lex, bipartite, Dijkstra, Bellman-Ford k-stops, Kruskal MST |
| 4 | `intervals_greedy` | 20 | merge/insert/intersect intervals, meeting rooms, jump game, gas station, task scheduler, refuel stops |
| 5 | `stack_heap` | 20 | next greater circular, histogram rect, sliding window max, RPN eval, asteroid collision, running median |
| 6 | `strings_parsing` | 20 | Roman↔int, expression parser, RLE, anagram groups, KMP find all, period, IPv4/IPv6, atoi clamp |
| 7 | `number_theory_bits` | 20 | sieve, factorization, mod pow/inv, extended GCD, gray code, single among threes, totient, base convert |
| 8 | `matrix_simulation` | 20 | spiral order/gen, rotate 90, set zeroes, game of life, diagonal zigzag, Sudoku check, 2D prefix sums |
| 9 | `trees_recursion` | 20 | BST validate, LCA, diameter, max path sum, k-th smallest BST, build pre+in, n-queens, Catalan BSTs |
| 10 | `edge_case_logic` | 20 | LRU cache, date diff, range compress/expand, CSV parser, bank ledger, rate limiter, tax brackets |
| **Total** | **10 families** | **200** | **200/200 `ev.grade` pass; 0 overlap** |

---

## 3. Shelved Code Locations (`runtime_v10` Backup)

Under `D:\Workspace\lmfs\final-project\archives\v10\pre_clean_w88_backup\runtime_v10\`:

- **`V10_ARC_PROG_REPAIR`**:
  - `harness/v10.py` (line 17: `deepen("arc")` checks `ARC_PURE_PROGRAM` + `ARC_PROG_REPAIR`)
  - `harness/arc_search.py` (line 447: `and v10.enabled("ARC_PROG_REPAIR")`)
  - `harness/solvers.py` (line 255: deadline reserve when `ARC_PROG_REPAIR` is enabled)
- **`V10_CODE_DEEP_DEBUG`**:
  - `harness/v10.py` (line 19: `deepen("code")` checks `CODE_DEEP_DEBUG`)
  - `harness/code_codet.py` (line 437: `async def deep_debug(...)`; line 795 invocation)
  - `tests/test_v10_deep_tps.py` (line 210: unit test with `V10_CODE_DEEP_DEBUG`)

---

## 4. Shelved ARC & Code LoRA Inventory

### A. Local Cache

- **`final-project/lmfs-champ/v8/loras_from_5090/`**:
  - `code_r64_bf16.safetensors.zst` (96.8 MB — compressed Code r64 LoRA)
  - `cast_v2_r32_bf16.safetensors.zst` (96.0 MB, r=32, alpha=64)
  - `poem_r32_bf16.safetensors.zst.part` (77.2 MB, partial)
- **`final-project/lmfs-champ/v8/loras_from_l40/`**:
  - `arc_gpt_v9/` (61.0 MB `adapter_model.safetensors`, **r=16, alpha=32**, base=`/sata/public/zhw/lmfs-v8/base_mb`)
  - `p305t_delta_r128/` (380.9 MB zst, r=128, alpha=128)
  - `picture_v3_delta_r128/` (487.6 MB, r=128, alpha=128)

### B. Remote L40 (`L40-via-wzh110`, scanned `/sata/public/zhw/`: 150 total adapters, **23 ARC/Code**)

| Domain | Size | Rank (`r`) | Alpha | Path | Base Model |
|--------|-----:|-----------:|------:|------|------------|
| ARC (v10 export) | 208M | 32 | 64 | `/sata/public/zhw/lmfs-v8/w86/exports/arc_grid_v10` | `lmfs-v8/base_mb` |
| ARC (v10 ckpt) | 718M | 32 | 64 | `/sata/public/zhw/lmfs-v8/w86/arc_grid_v10/checkpoint` | `lmfs-v8/base_mb` |
| ARC (v10 export) | 104M | 16 | 32 | `/sata/public/zhw/lmfs-v8/w76/exports/arc_pure_v10` | `lmfs-v8/base_mb` |
| ARC (v10 ckpt) | 369M | 16 | 32 | `/sata/public/zhw/lmfs-v8/w76/arc_pure_v10/checkpoint` | `lmfs-v8/base_mb` |
| ARC (v9 export) | 233M | 64 | 128 | `/sata/public/zhw/lmfs-v8/w53/exports/arc_strong_v9` | `lmfs-v8/base_mb` |
| ARC (v9 ckpt) | 1.4G | 64 | 128 | `/sata/public/zhw/lmfs-v8/w53/arc_strong_v9/checkpoint` | `lmfs-v8/base_mb` |
| ARC (v9 ckpt-500) | 1.4G | 64 | 128 | `/sata/public/zhw/lmfs-v8/w53/arc_strong_v9/checkpoint-step-000000500` | `lmfs-v8/base_mb` |
| ARC (v9 export) | 117M | 32 | 64 | `/sata/public/zhw/lmfs-v8/w49/exports/arc_gpt_v9_xl` | `lmfs-v8/base_mb` |
| ARC (v9 ckpt) | 718M | 32 | 64 | `/sata/public/zhw/lmfs-v8/w49/arc_gpt_v9_xl/checkpoint` | `lmfs-v8/base_mb` |
| ARC (v9 export) | 104M | 16 | 32 | `/sata/public/zhw/lmfs-v8/w46/exports/arc_gpt_v9` | `lmfs-v8/base_mb` |
| ARC (v9 ckpt) | 369M | 16 | 32 | `/sata/public/zhw/lmfs-v8/loras/arc_gpt_v9/checkpoint` | `lmfs-v8/base_mb` |
| ARC (v9 ep1) | 369M | 16 | 32 | `/sata/public/zhw/lmfs-v8/loras/arc_gpt_v9/checkpoint-epoch-000001` | `lmfs-v8/base_mb` |
| **Code (v9 ckpt)** | 369M | 16 | 32 | `/sata/public/zhw/lmfs-v8/loras/code_gpt_v9/checkpoint` | `lmfs-v8/base_mb` |
| **Code (v9 ep1)** | 369M | 16 | 32 | `/sata/public/zhw/lmfs-v8/loras/code_gpt_v9/checkpoint-epoch-000001` | `lmfs-v8/base_mb` |
| ARC (v8 ckpt) | 1.4G | 64 | 128 | `/sata/public/zhw/lmfs-v8/loras/arc/checkpoint` | `lmfs-v8/base_mb` |
| ARC (v8 ep1) | 1.4G | 64 | 128 | `/sata/public/zhw/lmfs-v8/loras/arc/checkpoint-epoch-000001` | `lmfs-v8/base_mb` |
| ARC (v8 step400) | 1.4G | 64 | 128 | `/sata/public/zhw/lmfs-v8/loras/arc/checkpoint-step-000000400` | `lmfs-v8/base_mb` |
| ARC (v8 gate1 s0.5) | 466M | 64 | 128 | `/sata/public/zhw/lmfs-v8/evals/l40_gate1/scale0.5/arc` | `lmfs-v8/base_mb` |
| ARC (v8 gate1 s0.7) | 466M | 64 | 128 | `/sata/public/zhw/lmfs-v8/evals/l40_gate1/scale0.7/arc` | `lmfs-v8/base_mb` |
| ARC (v5 pilot) | 1.4G | 64 | 128 | `/sata/public/zhw/lmfs-v5/pilot/arc/checkpoint` | `lmfs-v5/pilot/merged` |
| ARC (v5 pilot ep1) | 1.4G | 64 | 128 | `/sata/public/zhw/lmfs-v5/pilot/arc/checkpoint-epoch-000001` | `lmfs-v5/pilot/merged` |
| ARC (v5 arc_only) | 2.8G | 128 | 256 | `/sata/public/zhw/lmfs-v5/arc_only/checkpoint` | `lmfs-v5/pilot/merged` |
| ARC (v5 arc_only ep1) | 2.8G | 128 | 256 | `/sata/public/zhw/lmfs-v5/arc_only/checkpoint-epoch-000001` | `lmfs-v5/pilot/merged` |
