**Worker-74 完成，5,213 条 SFT 数据已上传 L40，远端 SHA-256 全部通过。**

| 数据集 | 条数 | 验证结果 | 泄漏命中 |
|---|---:|---|---:|
| Riddle TIR | 1,200 | 600 执行通过 + 600 直答匹配 | 0 |
| Math Fraction | 1,500 | 100% 执行通过，最长 191 tokens | 0 |
| ARC Size Program | 2,513 | 10,052 个网格全部精确匹配 | 0 |

- **ECNU 消耗** 0.4257 积分，已记账。
- **Astra** 两次请求均返回 HTTP 503，实际使用 ECNU 模板及确定性生成。
- **L40** 01:40:23 CST 完成远端校验，3/3 OK。
- 未启动训练，未修改冻结数据目录。

[查看报告及完整 SHA-256](D:/Workspace/lmfs/lmfs-champ/v8/reports/v10_w74_sft_corpora.md)

