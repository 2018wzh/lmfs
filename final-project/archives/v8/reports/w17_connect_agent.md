# Worker-17 · V8 active WebSocket client
Run on 172 from lmfs-champ/v8/runtime with vLLM already listening on 18084.
```sh
python -m connect_agent --judge-ip 172.23.166.133 --judge-port 8080 --model-url http://127.0.0.1:18084/v1/ --model team-model
```
Added runtime/connect_agent.py and runtime/tests/test_connect_agent.py.
Edited runtime/harness/pk_server.py to share backend setup and defer the server import.
Direct lmfs.v1 uses MatchSessionHandler.play, candidate settings and default V8 switches.
LoRA routing requires V8_LORA_MAP and matching adapters loaded by vLLM.
Pytest passed 240/240 in 45.68 s (run_w2.py suite 232 + runtime 8), zero failures.
Local judge verified negotiation, rejection, code display, received/buzz, key rotation and retry timing.
Startup and rejection smoke-tested with asyncio and legacy clients in websockets 15.0.1.
No live judge connection, GPU inference or deployed adapter verification.
