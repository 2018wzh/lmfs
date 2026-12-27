# W24 Final GPU audit — 2026-12-25
- Blocked before authentication. Appended `lmfs-final-gpu` for `gjzwzh@172.23.166.144:37563` via `ecnu-n100`.
- The 30-second SSH attempt timed out. From the jump host, TCP opened but no SSH banner arrived within 8 seconds. Port 33164 returned OpenSSH 8.2p1.
- Neither the class key nor id_ed25519 could be validated. No key rejection observed.
- GPU model, VRAM, utilization, CPU count and RAM unknown.
- Disk capacity and writability of `/ai/data/lmfs2026/gjzwzh` and `/ai/data/lmfs2026/wzhgjz` unverified.
- Shared visibility of `/ai/lmfs2026/wzhgjz/v8/` from port 33164 unknown.
- `/opt/shared-vllm/vllm-env` unverified. No versions obtained for torch, vLLM, PEFT, websockets, httpx, zstandard or PIL.
- Judge TCP `172.23.166.133:8080` untested from the GPU host.
- No remote V8 folder created or GPU job started. Retry when port 37563 returns an SSH banner.
