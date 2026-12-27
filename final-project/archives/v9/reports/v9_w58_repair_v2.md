# Worker-58 · V9 repair V2

- Both features require V9_DEFAULT=1 and their respective feature flag set to 1.
- V9_MATH_SELF_REPAIR counts distinct valid CALC votes by numeric value after existing deduplication and guards. Any unique leader skips repair, even with execution errors.
- With zero valid votes, accept a clean executed numeric repair. With tied leaders, accept only a clean executed result equal to a leader.
- V9_CODE_SELF_DEBUG shares the existing 30 s cap. Round one requires ≥4 s. Round two requires an accepted first patch, a remaining eligible failure and ≥4.5 s left.
- Each accepted patch must strictly increase passes, preserve every previous pass and have zero crashes. A rejected patch ends debugging.
- Full runtime pytest passed 511/511 with 0 failures in 6.53 s, including 19 new synthetic cases in tests/test_w58_repair_v2.py.
- No benchmark tasks accessed. Live rescue retention, regression counts and latency remain unverified.
