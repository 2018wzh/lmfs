Completed all three implementations and six matched L40 GPU 1 screenings.

**Pytest: 339 unique passed, 0 failures.**

| Subject | RC1 | V9 | Gain / Loss | Decision |
|---|---:|---:|---:|---|
| ARC | 22/56 | 27/56 | +5 / −0 | Keep |
| Code | 48/56 | 49/56 | +1 / −0 | Keep provisionally |
| Cast | 32/56 | 30/56 | +0 / −2 | Reject |

Code’s gain came from differing fast answers, so clustering’s contribution remains unproven.

- Zero empty outputs across all six runs.
- Peak VRAM was 15,720 MiB.
- GPU 1 verified idle and port 18091 clear.
- V8 RC1 defaults unchanged. Cast disabled.

[Full report](./lmfs-champ/v8/reports/v9_w43_tta_codet.md) · [Selected flags](./lmfs-champ/v8/status/w43/selected.env)

