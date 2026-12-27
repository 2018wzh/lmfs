[Worker-19 report](D:/Workspace/lmfs/lmfs-champ/v8/reports/w19_h800_base_eval.md) written, 18 lines.

- Runtime sync verified. **240/240 pytest passed.**
- MB BF16 merge passed 3/3 argmax parity, clean reload and zero residual LoRA keys.
- `cast_v2` PEFT load passed.

| Seed | Score /160 | Stable /244 | Empty | P95 | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| 6101 | 104.642857 | 240 | 1 | 6.001 s | 17,156 MiB |
| 6102 | 105.178571 | 240 | 0 | 5.922 s | 17,156 MiB |

**Zero-empty target missed on 6101** due to one Code submission. Both cancellation preflights were inconclusive. Zero Calib/Holdout requests.

Both vLLM servers shut down. GPU 3 returned to **0 MiB**, and port 18623 was released. Frozen directories remained unchanged.