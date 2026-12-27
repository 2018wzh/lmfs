**W37 completed.** [24-line report](./lmfs-champ/v8/reports/w37_live_pk_arena.md)

| Metric | Result |
|---|---|
| Runtime SHA-256 | 49/49 matched |
| Concurrency 1/2/4 P95 | 1.252 / 1.353 / 1.439 s |
| Peak VRAM | 14,896 MiB (15.62 GB) |
| Cancellation cleanup | 0 leaked slots, 0 hangs |
| Matches | 3 wins, each 115–20 |
| Buzz P95 | 1.931 ms |
| Final-series protocol errors/timeouts | 0 / 0 |
| GPU 0 after shutdown | 17 MiB / 0% |

The three matches used synthetic questions against a scripted WebSocket baseline. Two earlier pilot failures are documented separately. All sampled connections were loopback-only. Shutdown produced one Python semaphore cleanup warning, with no remaining worker processes.

