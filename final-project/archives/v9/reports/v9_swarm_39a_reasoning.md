# Worker-39A | V9 reasoning decision before noon CST
Source — A800 W36 rc1{a,b}/dev28/dev_v41_details.jsonl, paired by ID. RC1a primary, 56 per task.
Fast → final correct, rescues, regressions, misses, miss median fast/final and max final (seconds)
| Task | Correct | Saved | Lost | Miss | Median | Max |
|---|---|---:|---:|---:|---|---:|
| ARC | 10 → 27 | 17 | 0 | 29 | 2.02 / 5.51 | 9.52 |
| Math | 18 → 36 | 18 | 0 | 20 | 0.27 / 7.65 | 9.28 |
| Code | 47 → 48 | 1 | 0 | 8 | 2.27 / 9.50 | 11.26 |
57 misses ≈20.36 final-grade points at 20/56 each. RC1b gained/lost 0/2 ARC, 0/3 Math, 1/0 Code versus A.
All 57 tagged WRONG_ANSWER, no empty/think-overflow flags. Exact partitions below describe observed failure paths.
## ARC — 29 grid mismatches
19 fast grids retained, 9 wrong D4 winners (5 stage-eight, 4 stage-four), 1 wrong CPU rule.
0/28 program searches passed. Of 84 slots, 42 failed, 30 cancelled (7 entire triplets), 11 duplicate, 1 rejected.
26 digit/whitespace repair outputs hit length across 10 misses (8 fast, 2 D4). A complete grid can also hit its cap.
## Math — 20 mismatches
8 fast retained (3 high disagreement, 2 no calc, 1 split, 2 without decision), 5 wrong majorities, 4 native deadlocks, 3 wrong agreement/consensus.
16/18 recorded selections conflicted. Branches yielded 47 valid, 21 missing, 8 no result, 2 duplicate. All 57 returned calc texts contained assignment/equality syntax.
Sandbox events numbered 47 done, 30 cached, 7 failed, 3 rejected, no exception types recorded. Visual calls yielded 12 OK and 7 no return.
18 misses hit length, including 17 one-token repair events. Excluding one-token caps leaves 4 repair and 2 calc cases versus 0/36 correct.
## Code — 8 TEST_FAILURE
5 passed zero tests (four 0/3, one 0/7), 3 partial (two 2/3, one 3/4). Seven fast retained, one C2 replacement.
All eight parsed and contained loops and returns. Zero length stops, 11 missing responses across 5 cases. Seven reported zero public tests.
Runtime vs logic, diagram vs formula, extraction, specific missing DSL ops and causal timeouts cannot be isolated from these traces.
## A — Keep base_mb and shadow-test bounded changes first
ARC arc_search.py search_programs — stagger one short program before parallel siblings, deduplicate ASTs before sandbox, preserve D4 reserve. Require all demos and independent output agreement (0–1 hit).
Math math_fusion.py run_math_multi_calc — retry only incomplete multi-token calc under spare budget with assignment + single print, deduplicate by existing signature, require independent numeric agreement and unit match (0–1 hit).
Code solvers.py _extract_public_code_tests — parse explicit prompt doctest pairs into sandbox assertions when tests are empty. Replace only on incumbent failure and unique all-pass challenger (0–1 hit).
Speculative gross 0–1.07 points combined. Only unchanged submissions guarantee zero selection regressions (+0). Before noon require paired Dev replay with no losses and no deadline regressions or keep RC1.
## B — Skip fresh LoRA before noon (+0 budgeted)
Prior negative runs per brief, strong fast Code and unstable reruns leave insufficient evidence for beating base_mb in three hours.
Later trial — independent procedural grids with occlusion, rendered unit conversions, and boundary-heavy sequence tasks. Use executable RFT with frozen-base KL and compact rule → operation → check → result. Never seed from Dev.