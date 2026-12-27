**W76 已完成训练和评测，双方平局，不晋升。**

| 模型 | ARC /56 | P95 | Empty | Timeout |
|---|---:|---:|---:|---:|
| base_mb | 9 | 6509 ms | 0 | 0 |
| arc_pure_v10 | 9 | 9672 ms | 0 | 0 |

- 训练完成 250 步，BF16 导出验证通过。首次训练显存超标后重新训练，最终峰值分配 12.03 GB。
- `arc_cpu_solver=False`，泄漏命中、Calib、Holdout 均为 0。
- 其他用户的 GPU 负载影响了时延。基线通过原评测器离线判分。
- W76 已清理，端口 `18090` 空闲。GPU 0 曾恢复至 17 MiB、0%，随后被其他用户占用。

[查看完整报告](D:/Workspace/lmfs/lmfs-champ/v8/reports/v10_w76_arc_pure.md)