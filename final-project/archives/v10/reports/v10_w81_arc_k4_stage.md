# W81 V10 ARC gate and official staging
**REVERT** to W80 k=3 (three greedy programs). k=4 missed the 14/56 minimum.
L40 GPU 1, Dev 28 ARC only, seed 6101, concurrency 4, base_mb, CPU solver off, Color TTA + V10 pure programs on.
W80 13/56, P95 6545 ms. W81 12/56, P95 7346 ms, empty 0, timeout 0, backend errors 0.
Same 56 ordered IDs, +1/-2. Candidate temperatures 0/0.25/0.5/0.7, program cap 2.8 s.
Evidence on L40 under /sata/public/zhw/lmfs-v8/w81/arc1/stats. No Calib or Holdout.
pytest -q passed 56/56 for both candidate and restored runtime.
L40 shutdown complete. Worker GPU usage 0 MiB, port 18091 free. One semaphore cleanup warning.
37563 /ai/lmfs2026/gjzwzh/v8/ staged via SFTP and CPU only. No launch.
SHA-256 matched 86/86 runtime files including caches and both deploy_37563 launchers.
.w81_stage/w81.sha256 digest 0d100dbed062a5d63f3a95b7c2bc4843bb7337468ee3e2951e1d72b601ed76ff
bash -n passed for start_v10_server.sh and start_v10_agent.sh. vLLM 0.35.0 metadata verified.
