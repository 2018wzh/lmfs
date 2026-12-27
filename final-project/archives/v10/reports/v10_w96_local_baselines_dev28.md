# W96 · Official Dev 28 · 2026-12-27

Each row covers 392 distinct Dev questions. Code and Cast weigh 30 each, other subjects 20 each. Subject cells show Strict / Clean correct out of 56. Only correct earns credit.

|Model and input|ARC|Picture|Poem|Riddle|Math|Code|Cast|Correct /392|Strict /160|Clean /160|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|4B Base direct|8/10|31/32|10/10|22/22|0/40|46/47|34/34|151/195|68.214286|84.107143|
|4B Base CoT|0/9|0/0|0/0|0/8|0/39|0/46|0/3|0/105|0.000000|46.250000|
|35B Q4 OFF|5/13|41/41|27/27|30/30|11/13|26/55|50/50|190/229|81.428571|100.535714|
|35B Q4 ON historical masked Cast|22/28|52/53|37/37|30/30|52/53|13/49|37/37|243/287|95.714286|117.857143|
|35B Q4 ON historical full Cast|22/28|52/53|37/37|30/30|52/53|13/49|50/50|256/300|102.678571|124.821429|

## Protocol

W89 IDs and SHA-256 checked Dev banks only. Calib 0, Holdout 0, Object 0. Original prompt and original image wherever supplied, including ARC. Base CoT appends “请先逐步推理，最后按原题要求给出答案。” All new calls use temperature 0, max_tokens 4096 and chat_template_kwargs.enable_thinking=false. Output cap hits included in scores — 4B Base direct 6, 4B Base CoT 51, 35B Q4 OFF 1.

Strict uses the W89 ev.grade SHA-256 d0bca34973ce8da67ef76c6cb2e9e1e1bf536cea7f097d1f9d3084c747a9e652 and SandboxPool from pre_clean_w88_backup/runtime_v10. Clean runs the archived qwen4_35b_probe text and vision extractors before the same grader. Historical ON responses use the original think-tag removal for Strict. All 56 #full images match Dev originals byte-for-byte. ON used text-only ARC and its own token budgets, so ON/OFF differences cannot be attributed solely to thinking.

L40 discovery found lmfs-v5/base (W90 Base), no separate Chat checkpoint or Q4 weights found. /data/lmfs2026 absent. Base uses its bundled template with zero LoRAs on GPU 1, vLLM 0.35.0 BF16, 8192 context. W90 used a raw template and different harness. Dual 3090 via n100 served qengine qwen4-35b-a3b on localhost 18080. Uncensored Q4 attribution follows deployment history, with no live weight hash verification.

[Checkpoints, regraded history and scripts](w96_local_baselines/)

CoT Strict zero was verified against 392 responses. There were 223 wrong and 169 review, including 56 matrix format failures, 56 syntax failures and 55 number format failures. Strict grades the whole response including visible reasoning. Clean recovered 105 correct.

## Cleanup

L40 GPU 1 only, 237.12 GiB available before launch (248641592 KiB). Loopback proxy bypass fixed before inference. 784 HTTP 200 completions. API 973281 and engine 974234 gone, port 18092 bind passed. GPU returned to 17 MiB baseline immediately after exit, then 2252 MiB total on a later shared-device check. W96 owns 0 MiB. Python resource_tracker warned about one semaphore on shutdown.

Dual 3090 used the existing API only. W96 owns 0 MiB, both GPUs idle at final check, existing service healthy and resident at 23416 / 23404 MiB. All three new JSONL hashes matched remote copies. Remote W96 temporary files removed.

