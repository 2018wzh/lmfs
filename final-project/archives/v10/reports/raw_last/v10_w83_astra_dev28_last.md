**Astra Low 实测 148.39/160（92.75%）**，比 V10 Final 高 44.02 分。

| 科目 | Astra 正确数 | 正确率 |
|---|---:|---:|
| ARC | 56/56 | 100% |
| Picture | 55/56 | 98.21% |
| Poem | 42/56 | 75.00% |
| Riddle | 40/56 | 71.43% |
| Math | 56/56 | 100% |
| Code | 56/56 | 100% |
| Cast | 55/56 | 98.21% |

| 模型 | 总分 /160 |
|---|---:|
| V10 Final 4B | 104.38 |
| V9 Clean 4B | 104.73 |
| DeepSeek V4.1 Flash | 113.37 / 116.25 |
| Qwen4-35B-A3B Clean | 117.86 |
| **gpt-6.3-astra Low** | **148.39** |

- 严格正确 360 题，待复核 17 题，错误 15 题。待复核均未计分。
- P50 13.66 秒，P95 37.99 秒，含 CLI 启动耗时。
- 超时、空答、错误、工具调用均为 0。
- Calib、Holdout、Blind16 请求均为 0，未使用本地 GPU，未修改冻结资产。

DeepSeek 总分沿用任务提供的数据，未独立核实。Qwen 清洗前严格分为 95.71。

[完整报告](./lmfs-champ/v8/reports/v10_w83_astra_dev28.md) · [逐题评分](./lmfs-champ/v8/reports/w83_astra_dev28/graded.jsonl)