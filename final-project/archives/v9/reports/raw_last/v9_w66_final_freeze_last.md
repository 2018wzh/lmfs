**W66 已完成冻结，唯一冠军为 Surgical `runtime_v9_final`。**

| 验收项 | 结果 |
|---|---:|
| Dev 6101 | 112.50 |
| Dev 6102 | 111.79 |
| 双种子均分 | **112.14/160** |
| 相比 W45 | +0.45 |
| Live `pk.py` | **3–0** |
| Buzz P95 | 1.5844 ms |
| 峰值显存 | 17.593 GB |
| 最终 GPU 占用 | **0 MiB** |
| SHA-256 校验 | 65/65 |

W65 回归的关键配置差异是遗漏 W45 显式关闭的开关。恢复后，Riddle 和 Code 均回到 W45 水平，Picture 恢复至 45，ARC 提升至 28.5。

正式三场验收无超时、异常断线、协议错误或取消槽位泄漏。旧模拟题面导致的六次超时、预检网络问题及退出信号量警告均已留档。未连接真实裁判。

**交付文件**

- [V9_FINAL.md](./lmfs-champ/v8/V9_FINAL.md)
- [SHA-256 清单](./lmfs-champ/v8/LMFS_V9_FINAL_SHA256SUMS.txt)
- [启动脚本](./lmfs-champ/v8/deploy_37563/)
- [W66 冻结摘要](./lmfs-champ/v8/reports/v9_w66_final_freeze.md)

21:31 CST 前完成交付，V8 RC1 回退路径保持不变。