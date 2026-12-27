# Worker 78 · V10 Track 3B · P2 Adaptive
Enabled only with `V10_DEFAULT=1` and `V10_GAME_POLICY=1`. Frozen runtimes untouched.
## Files changed under runtime_v10/
- `harness/v10_game_policy.py` implements W75 Bayesian updates, EV, help DP and public-history Object decisions.
- `harness/pk_server.py` acknowledges preview, caches for the same card at rev + 1, cancels stale work and routes own turns.
- `serving/backend.py` checks revision and deadline after queue admission before HTTP generation or scoring.
- `tests/test_v10_game_policy.py` adds 18 tests. Existing connect_agent.py delegates to the handler.
## Local verification
Full `pytest -q` passed 56/56 with default environment and 56/56 with both flags enabled.
Opponent snapshots added 0 generation, batch or scoring calls. Own-turn verification resumed on rebound.
An interrupted mock HTTP stream closed with no active requests. A blocked mock preview was cancelled before expiry.
Q1 free reserves were 4.5454 and 4.9127 for two and one left. Paid first-turn bands matched Math .33–.74 and Cast .34–.73.
P2 source review found no jitter, CPU rule solver, unscored fallback, retrieval, fixed Object list or question tree.
W75's exact inequality guessed in all 170,170 cases across Q15/Q16, leads −210 to 210 by 5 and p by .001.
The ask transport test forces that branch. No alternate stopping threshold was introduced.
No live 4B or GPU trial ran. Server-side cancellation timing and unconditional 0 Red / 0 Yellow remain unverified.
