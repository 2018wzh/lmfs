# Worker-51 | V9 super-solvers
All three flags require V9_DEFAULT=1 and explicit individual opt-in. No retrieval or Dev fitting.

## V9_ARC_DSL_TURBO
- Marker inpainting uses horizontal, vertical, both diagonal, 90° and 180° symmetry or rectangular periods.
- Two to four panels support XOR, AND, OR, NOR, strict majority, directed difference, color difference and ordered overlays.
- Crops select foreground, largest, smallest, unique color, most colors or hollow components. Crop can precede mirror or rotation.
- Four-way gravity supports walls. Horizontal, vertical and diagonal connections, enclosed fills and four-neighbor outlines are supported.
- Integer enlargement, block mode, repeated and checkerboard tiles, size rank, pixel count, neighbor color and marker stamping.
- Only programs matching every training pixel survive. Unseen inputs can still admit ambiguous predictions.
- Cooperative deadlines allow 135 ms for turbo within a shared 180 ms CPU stage.
- 42 small synthetic cases × 5 solves passed. Median 0.47 ms, maximum 5.09 ms. Contradictory training pairs rejected.

## Execution feedback
- V9_MATH_SELF_REPAIR requests one Python judge at ≥2 s on disagreement or execution error.
- Guarded numeric output must confirm an existing value unless execution failed with no valid candidate.
- V9_CODE_SELF_DEBUG allows one patch at ≥4 s within the 30 s question budget.
- Public failures, repeated generated assertions or exceptions supply the test and sandbox feedback.
- Require more passes, no lost passes and no crashes on the same matrix.

## Verification
- Worker-51 pytest passed 74/74 including transfer and disabled paths. Generation was mocked. No model evaluation.
- Full combined pytest rerun passed 437/437 in 150.71 s. An earlier run missed the legacy 80 ms concurrency target.
