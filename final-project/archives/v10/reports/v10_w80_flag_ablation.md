# W80 · V10 single-flag ablation
Dev 28 only · seed 6101 · concurrency 4 · calib 0 · holdout 0 · 56 matched IDs per pair.
Control has V10_DEFAULT=0. Treatment enables V10_DEFAULT and only the named flag. All requested exclusions stayed off. ARC color TTA stayed on.
Paired columns show control → treatment. P95 uses final response time rounded to milliseconds. KEEP requires a positive delta and zero treatment empties and timeouts.

| Subject / route | Flag | Control | Treatment | Δ | Rescued / regressed | P95 ms | Empty | Timeout | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Math / base_mb | V10_MATH_CLEAN | 29/56 | 33/56 | +4 | 5 / 1 | 7895 → 8002 | 0 → 0 | 0 → 0 | **KEEP** |
| Picture / pic3 | V10_PIC_EXTRACT | 46/56 | 42/56 | −4 | 3 / 7 | 3703 → 2295 | 0 → 0 | 0 → 0 | DROP |
| Cast / cast-v8 | V10_CAST_TOP2 | 32/56 | 30/56 | −2 | 0 / 2 | 1228 → 1793 | 0 → 0 | 0 → 0 | DROP |
| Riddle / pic3 | V10_RIDDLE_TIR | 30/56 | 25/56 | −5 | 0 / 5 | 1025 → 3235 | 0 → 0 | 0 → 0 | DROP |
| ARC / base_mb | V10_ARC_PURE_PROGRAM | 12/56 | 13/56 | +1 | 1 / 0 | 8036 → 6545 | 0 → 0 | 0 → 0 | **KEEP** |

One warm vLLM 0.35.0 server on L40 GPU 1 served all ten arms. BF16, 8192 tokens, prefix caching off. Zero backend errors.
Evidence in L40 /sata/public/zhw/lmfs-v8/w80/. Shutdown confirmed, port 18091 free and zero Worker-80 GPU processes.
