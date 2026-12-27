**Worker-81 完成。k=4 判定 REVERT，已恢复 W80 的 k=3 配置。**

| ARC Dev 28 | 得分 | P95 | Empty / Timeout |
|---|---:|---:|---:|
| W80 k=3 | 13/56 | 6.55s | 0 / 0 |
| W81 k=4 | 12/56 | 7.35s | 0 / 0 |

- 候选版及回退版 pytest 均 **56/56 PASS**。
- 37563 已完成部署，86/86 个 runtime 文件及两个启动脚本 SHA-256 全部一致，`bash -n` 均通过。未启动 GPU 服务。
- L40 GPU 1 本次占用已归零，18091 端口已释放。退出时出现一次信号量清理警告。

[查看完整报告](./lmfs-champ/v8/reports/v10_w81_arc_k4_stage.md)