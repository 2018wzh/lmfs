Implemented both V9 upgrades. **511/511 tests passed, 0 failures**, including 19 new regression tests.

- **Math:** Preserves clear majorities. Repairs only exact ties or zero valid results.
- **Code:** Supports two rounds within 30 seconds, with the 4.5-second second-round threshold and strict monotonic acceptance.
- **Gating:** Both features remain opt-in under `V9_DEFAULT=1`.

[Worker-58 report](./lmfs-champ/v8/reports/v9_w58_repair_v2.md)

Frozen directories and restricted datasets were untouched. Live rescue retention and zero-regression performance remain unverified.