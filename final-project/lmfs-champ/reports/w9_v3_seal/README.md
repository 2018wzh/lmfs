# champion_v3_gen2 (Sealed Gen-2 Release)

- **Model**: `runs/w9_v3_incremental_lr2e5/merged_ep1_s080` (`model.safetensors` sha256 `75488277eca1221350439ef588647e12b62850965e15fb22bf3c19f23b0fbef1`)
- **Base**: `Qwen3.5-4B-Base`
- **Training Dataset sha256**: `80332bfca679ba69e9c674a14f62a4d8b1683e9e90078d619c382beac7f8fcac`
- **Gen-1 Reference (immutable)**: `champion_v25_final/` (`manifest.sha256` 19/19 OK)
- **Compliance**: Strict Zero-RAG at runtime; NO `Calib 12` `T*` refit; NO `Locked Holdout 12` access.

## Gen-1 vs Gen-2 Summary

| Component | Gen-1 (`champion_v25_final`) | Gen-2 (`champion_v3_gen2`) |
|---|---|---|
| Weights | `w8_v25_full_lr8e5_poem15/merged_ep2_s080` | `w9_v3_incremental_lr2e5/merged_ep1_s080` |
| Cast Temp `T*` | `2.394996992501495` (Calib 12) | `2.394996992501495` (inherited, zero refit) |
| ARC | `arc_search` (4.0s budget) | `--arc-cpu-solver` + `arc_search` (4.0s budget) |
| Code | Single-shot | `--code-codet` |
| Cast | Single-pass | `--cast-ensemble` |
| Object (20Q) | Default entropy-first | `--object-policy adaptive_ef` |
| Help Policy | `--help-if-free` | `--smart-help --help-if-free` |
| Math Multi-Calc | OFF | **`--math-multi-calc` ON** (H1 R13 4-part gate PASS) |

## Locked Launch Flags (`launch.sh`)

```bash
--submit-margin-ms 300
--cast-temperature 2.394996992501495
--arc-search-budget-s 4.0
--object-policy adaptive_ef
--arc-cpu-solver
--code-codet
--cast-ensemble
--smart-help
--help-if-free
--math-multi-calc   # ENABLE_MATH_MULTI_CALC=true (H1 gate PASS)
```

## Verification Summary (target5090 GPU 4, Dev-only)

### H1 — `math_e3` (Dev 56) & R13 4-Part Gate
- `fast=17/56`, `A (K1)=28/56` (p95 `1078.25ms`), `B (K1+Help)=29/56` (38 helps, p95 `1144.71ms`)
- `C (K4 no help)=27/56`, **`C (K4+Help)=32/56`** (23 helps, p95 `1307.92ms`), `errors=0`
- Gate: (a) `32 >= 29+1` & `23 <= 38` **PASS**; (b) `27 >= 28-1` **PASS**; (c) `1307.92 < 3000ms` **PASS**; (d) `errors == 0` **PASS**

### H1 — Dev 56 Cast Controls & Inherited `T*` Calibration
- `original_2tile`: `22/56` (`0.3929`) — gate `>= 18/56` **PASS**
- `control1_option_shuffle`: `25/56` (`0.4464`), character consistency `48/56` (`0.8571`)
- `control2_all_blank`: `6/56` (`0.1071`) — gate `<= 0.25` **PASS**
- `control3_swapped_wrong_image`: `5/56` (`0.0893`) — gate `<= 0.25` **PASS**
- Inherited `T*=2.394996992501495` vs `T=1.0`: NLL `2.182594 -> 1.646050`, Brier `0.847684 -> 0.704157`, ECE `0.339528 -> 0.119303`, HiConf(>=0.8) err `11/26 (0.4231) -> 1/8 (0.1250)`

### H3 — 3-Match Official Live `pk.py` Rehearsal (Dev banks `01`, `03`, `06`)
- `48/48` cards completed, `all_health_transitions_ok=True`
- `0` crashes, `0` illegal actions, `0` submission timeouts, `0` paid helps
- Free helps used: Match 1 `0`, Match 2 `1` (bank-03 math), Match 3 `2` (bank-06 math) — `0` wasted on ARC/Code/Riddle/Object
- Opponent buzz cancels: `357` total; startup logs echo ALL locked Gen-2 flags
- GPU 4 returned to `2 MiB, 0 %`

## Known Nuances (Honest R13 Record)
1. `inapp=6.45%` reflects subtle semantic presuppositions with no regex filter applied.
2. `arc_g2 timeouts=26` in background benchmarking were background search budget caps, not submission timeouts.
3. `eval_v3_s080` recorded `final_empty=1, regressed=1` on Dev diagnostics.
4. `T* = 2.394996992501495` is inherited from Gen-1 `Calib 12` and was intentionally **not** refit on V3.
