**Worker-17 已完成，pytest 240/240 通过，0 失败。**

- 新增 `runtime/connect_agent.py`，实现官方主动连接协议、断线重连与连接码轮换。
- 复用 V8 `MatchSessionHandler`，保留原有服务器模式。
- 新增 8 项测试，原有 232 项回归测试全部通过。
- 未修改冻结的 V5/V6/V7 目录。

在 172 开发机的 `v8/runtime/` 下启动：

```bash
python -m connect_agent --judge-ip 172.23.166.133 --judge-port 8080 --model-url http://127.0.0.1:18084/v1/ --model team-model
```

LoRA 路由需要配置 `V8_LORA_MAP` 并加载对应适配器。本次已完成本地模拟裁判验证，尚未连接真实裁判或执行 GPU 推理。

[查看交付报告](D:/Workspace/lmfs/lmfs-champ/v8/reports/w17_connect_agent.md)