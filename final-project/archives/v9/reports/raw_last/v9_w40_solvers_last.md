Implemented all seven gated V9 upgrades. **310/310 tests passed**, and all 50 runtime files passed remote SHA-256 verification.

| Official A800 GPU 0 | Score /160 | Stable /244 | P95 |
|---|---:|---:|---:|
| V8 RC1 6101 | 111.07 | 237 | 9,348 ms |
| V9 all 6101 | 108.75 | 233 | 5,485 ms |
| V9 Code-only 6101 | **111.25** | 237 | 5,460 ms |
| V9 Code-only 6102 | 110.00 | 236 | 5,574 ms |

**Recommendation: retain V8 RC1 with `V9_DEFAULT=0`.** The Code parser extracted no additional tests across 56 Dev prompts, so its apparent gain cannot be attributed to the upgrade. Bitwise reproduction remains unverified.

- Peak VRAM **16.516 GiB**
- Zero timeouts, empty outputs, calibration and Holdout requests
- vLLM stopped, temporary banks removed, `gjzwzh` verified at **0 MiB**

[Full 29-line report](./lmfs-champ/v8/reports/v9_w40_solvers_a800.md)