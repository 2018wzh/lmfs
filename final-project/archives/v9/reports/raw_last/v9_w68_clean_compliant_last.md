**Worker-68 已完成。** `runtime_v9_clean` 已构建并完成官方 A800 GPU 0 双种子验证。

| 版本 | ARC | Picture | Poem | Riddle | Math | Code | Cast | 总分 /160 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V9 Final 均值 | 28.5 | 45 | 52 | 30 | 35.5 | 50 | 32 | 112.142857 |
| Clean 6101 | 14 | 45 | 52 | 30 | 31 | 50 | 32 | 105.357143 |
| Clean 6102 | 14 | 45 | 52 | 30 | 29 | 49 | 32 | 104.107143 |
| **Clean 均值** | **14** | **45** | **52** | **30** | **30** | **49.5** | **32** | **104.732143** |

清理后下降 **7.410714 分**，主要来自 ARC 和 Math。

- ✅ 按指定要求清除风险项，保留双 LoRA。
- ✅ 896 个 Dev 请求，TIMEOUT、EMPTY_OUTPUT、HTTP 400、Calib、Holdout 均为 0。
- ✅ 平均 P95 **6.013 秒**，显存峰值 **16,860 MiB**。
- ✅ 两份启动脚本已部署并通过 `bash -n`，未连接真实裁判。
- ✅ 进程已停止，gjzwzh GPU 0 占用 **0 MiB**。退出时有一个 Python 信号量清理警告。

[完整报告（24 行）](D:/Workspace/lmfs/lmfs-champ/v8/reports/v9_w68_clean_compliant.md) · [Clean 运行时](D:/Workspace/lmfs/lmfs-champ/v8/runtime_v9_clean/) · [部署脚本](D:/Workspace/lmfs/lmfs-champ/v8/deploy_37563/)