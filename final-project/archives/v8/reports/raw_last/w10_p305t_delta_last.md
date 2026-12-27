**Extraction complete. Dev verification blocked by L40 memory exhaustion and SSH timeouts.**

| Adapter | BF16 reconstruction error | Size |
|---|---:|---:|
| r64 | 45.5866% | 243.86 MB |
| r128 | 11.7489% | 487.65 MB |

- Exactly 200 language matrices changed. All 523 remaining tensors were bitwise identical.
- Both adapters passed reload, shape, dtype and finiteness checks.
- Dev evaluation was queued behind Worker-9. Completion, scores, VRAM and retention remain unverified.
- No frozen-directory modifications or Worker-9 interruptions.

[26-line report](./lmfs-champ/v8/reports/w10_p305t_delta.md) · [Extraction script](./lmfs-champ/v8/scripts/extract_delta_lora.py)