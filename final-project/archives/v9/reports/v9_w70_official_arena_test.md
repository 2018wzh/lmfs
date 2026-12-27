# Worker 70 — READY_FOR_BROWSER_UI
竞技场连接码 LM-C155515D7FF287AA （仅交给本局裁判）
Open http://127.0.0.1:18083/ → ecnu-n100 (192.168.31.110) → http://172.23.166.133:8080/
SSH skill tunnel ecnu-n100-18083 active at handoff. Verified Arena title and GET /api/health ok. n100 also reaches the origin directly. Proxy :7890 failed.
GET /openapi.json 200. GET /pk/baseline-status without a judge seat returned 403 requiring page initialization.
Use the judge page (dedicated link if prompted), team A code above, B DeepSeek Flash baseline if enabled. Connect, generate, start once.
POST /pk/connect → POST /pk/{mid}/generate → /pk/{mid}/{action}. State /pk/{mid}, export /pk/{mid}/export.
No match created or started. No results yet.
lmfs-final-gpu :37563 gjzwzh GPU 0 only. Server 1774461, engine 1775082, agent 1776200 left running.
GET http://127.0.0.1:28635/v1/models 200. Engine sampled at 15,936 MiB after startup and registration, no match peak measured.
Agent connects directly to the judge. Browser traffic uses n100. Logs /tmp/v9_clean_arena_{server,agent}.log.
