Implemented P2 Adaptive behind `V10_DEFAULT=1` and `V10_GAME_POLICY=1`. Frozen V5–V9 directories remain untouched.

- **Tests:** 56 passed, 0 failures with both default and enabled configurations.
- **Opponent turns:** Zero model calls in integration tests, including interrupted-preview cancellation.
- **Compliance:** No prohibited mechanisms found in the new policy.

Two caveats remain. The exact W75 Object formula selected “guess” in all 170,170 tested cases. Live GPU cancellation timing remains unverified, so unconditional 0 Red / 0 Yellow certification is pending.

[Worker-78 report](D:/Workspace/lmfs/lmfs-champ/v8/reports/v10_w78_game_policy.md)