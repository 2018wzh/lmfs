**Worker-24 — Blocked before SSH authentication.**

- Appended `lmfs-final-gpu` without modifying existing hosts.
- Port `37563` accepts TCP but returns no SSH banner. Port `33164` responds normally through the same jump host.
- Both keys were attempted. Neither reached authentication.
- GPU, storage, package versions and judge connectivity remain unverified.

No remote folders were created or GPU jobs launched.

[Audit report — 10 lines](./lmfs-champ/v8/reports/w24_final_gpu.md)