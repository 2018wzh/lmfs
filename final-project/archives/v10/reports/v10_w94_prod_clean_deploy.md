# W94 · V10 生产清理与部署 · 2026-12-27

已部署至 lmfs-final-gpu（gjzwzh，37563）的 `/ai/lmfs2026/gjzwzh/v8/`。最终服务已停止，GPU 0 本账号占用 0 MiB，127.0.0.1:28635 重新绑定成功。未连接在线裁判。

## 固定路线

- 合并 W88 启动脚本与 candidate.json 的实际默认值。Picture、Riddle 走 pic3，Cast 走 cast-v8，其他科目走 base_mb。诗词分词器读取 `--model`，默认路径为 `../base_mb`。
- 固定 P2 自适应策略、公开历史 20Q、ARC Deep TTA / Pure Program / Color TTA、Diverse CodeT、Math Clean、Cast Stitch Mean。保留 V76 cases、V74 minimum、V82 原生复核、诗词标题召回和动态预算。
- 清除实验开关、旧评测和备用启动入口，V8/V9 部署脚本留在备份。以全新目录替换旧运行时，44 个 Python 文件减至 32 个。两份启动脚本均为 LF、可执行，本地及远端 bash -n 通过。rg 扫描仅余运维变量 V10_PORT。

## 验收

本机及远端 activate_v8.sh 环境 pytest 均为 **51/51**。覆盖路由、P2、20Q、对手回合零生成、中止与清理、ARC 程序优先与 14/12/16 视图、CodeT 采样、数学复核及六组 Cast 均值。connect_agent.py 导入和 --help 通过。P2、沙箱、Object 策略和 checks_v8 的 AST 与备份一致。未发现 CPU 规则解题器或检查清单内的红黄项。未做主办方独立认证。

仅访问官方 Dev 28 的 01 号库。校验冻结划分哈希、集合互斥、题库哈希及每类两题后，每科取第一题。Cast 使用公开遮罩，Object 执行一次 P2 动作。逐次核对回环 HTTP 请求的 model 字段。

|题位|科目|模型|请求数|秒|
|---:|---|---|---:|---:|
|01|ARC|base_mb|20|7.00|
|03|Picture|pic3|4|0.95|
|05|Poem|base_mb|1|0.26|
|07|Riddle|pic3|2|0.23|
|09|Math|base_mb|3|0.63|
|11|Code|base_mb|10|1.77|
|13|Cast|cast-v8|3|0.62|
|15|Object|base_mb|1|0.18|

[最终冒烟日志](../work/w94/run.log) 共 8 题、44 次请求，错误、超时、空输出、HTTP 错误均为 0。calib_requests=0，locked_holdout_requests=0。仅验证推理链路与路由，未计分，无法证明全部题目与 W88 输出逐字一致。

全程 CUDA_VISIBLE_DEVICES=0。启动前可用 53,031 MiB。/v1/models 返回 200，包含 base_mb 的绝对路径及 pic3、cast-v8。最终服务 PID 2577607，本账号 GPU 0 共 278 次采样，峰值 **16,080 MiB**（约 16.86 GB）。只终止本次启动的服务，退出码 0。resource_tracker 提示清理 1 个信号量。首次试跑因打包改变划分文件换行，在出题前被哈希断言拒绝。恢复 W88 原始字节后复验通过。中间版本 8 题也通过，各次启动的最高采样值为 16,086 MiB。

## 文件与回退

[清单](../LMFS_V10_FINAL_SHA256SUMS.txt) 在远端 sha256sum -c 通过 **48/48**。包含 35 个运行时文件、2 个启动脚本、7 个 base 文件及 4 个 LoRA 文件。本地两份清单一致，37 个本地部署文件逐项匹配。清单 SHA-256 为 `067f07b94c255a83b994c869e8cf4ad1dad38f7be5814d9310f39c2c06c76bea`。

本地 [W88 备份](../pre_clean_w88_backup/) 包含原运行时、部署目录和原清单。远端同级 `backup_preclean_w88/` 保存原运行时和两个脚本，`w94/w88.sha` 保存原清单。恢复时停服务后整目录替换并配套恢复脚本和清单。远端证据见 `w94/run.log`、`w94/server.log`、`w94/production.check`。
