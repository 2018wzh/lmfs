**Worker-25 已完成，报告共 22 行。** [查看 w25_latency_fix.md](D:/Workspace/lmfs/lmfs-champ/v8/reports/w25_latency_fix.md)

- **回归测试** — 两次完整运行均为 **245 passed，0 failed**。此前 80 ms 并发测试出现过超时，运行条件已记录。
- **EMPTY_OUTPUT** — 两台机器的原始失败文本回放均成功保留 902 字符代码。
- **延迟修复** — 已保护不完整验算下的数学快答，调整 ARC、CodeT 验证预算及 vLLM 并发调度。
- **ECNU** — 22:00 任务已处理 300 条，22:05 任务仍运行，riddle 已输出 229 行，错误日志为空。
- **37563 已恢复 SSH** — 两张 A800 80GB，探测时均为 0 MiB 占用。

尚未进行 GPU 复评，因此不能确认恢复 36/29/49 或全局零空答。未修改冻结目录，未干预 Worker-21。