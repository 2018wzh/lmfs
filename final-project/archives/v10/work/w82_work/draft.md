# LMFS 2026 · V10 Final · Worker 82

官方 A800 GPU 0 双种子均分 **104.375000/160**。相对 [V9 Clean](reports/v9_w68_clean_compliant.md) 的 104.732143 下降 0.357143。数学平均多解对 2.5 题，ARC、诗词和代码各少 1 题。两个种子不足以证明稳定提升。以 Dev 分数为首要目标时，保留 V9 Clean 回退选项。

## Dev 28

七科各 56 题，表内为答对数。每轮 28 × 16 = 448 个唯一题目，含另计的 56 道 Object（两轮均 2/56）。前五科各 20 分，Code、Cast 各 30 分。P95 覆盖全部 448 道题的最终提交耗时，均值行平均两轮 P95。V7 仅有 [6101 历史对照](V9_FINAL.md)。

|版本|种子|ARC|Picture|Poem|Riddle|Math|Code|Cast|总分 /160|P95 秒|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|V7|6101|25|36|52|29|32|48|30|103.928571|7.652|
|V9 Clean|6101|14|45|52|30|31|50|32|105.357143|5.905682|
|V9 Clean|6102|14|45|52|30|29|49|32|104.107143|6.119707|
|V9 Clean|均值|14|45|52|30|30|49.5|32|104.732143|6.012695|
|V10|6101|14|45|51|30|32|48|32|104.285714|6.010900|
|V10|6102|12|45|51|30|33|49|32|104.464286|6.018074|
|V10|均值|13|45|51|30|32.5|48.5|32|104.375000|6.014487|

并发 4，两轮各 TIMEOUT、EMPTY_OUTPUT、HTTP 400、Calib、Holdout 均为 0。每轮有 37 个 NEEDS_REVIEW，表中仅计 correct。448 是题目提交数，单题可发起多个推理请求。

**复现注意事项**　冻结的 sprint_eval.py 仍固定旧版提示词摘要，serving/launch_vllm.py 仍引用 V9 Clean 元数据。首次导入在提交前停止。独立 w82/run.py 校验 W81 评测文件后，在内存将提示词校验更新为 W81 的 9359d0cb…，将记录用的模板和命令路径指回 V10。保留原始分集及题库哈希断言，冻结文件没有改写。重跑需使用该入口和新的输出目录。w82/go.sh 中的服务 PID、日志链接和输出目录属于本次运行。

## W75 红蓝模拟与实战策略

[W75 审计](reports/v10_w75_game_theory_audit.md) 对每种蓝方策略测试 7 类红方 × 500 对换座样本，共 28,000 局。表中列出胜率和最坏遗憾值，效用为胜率加半数平局率。

|蓝方|O1 即抢|O2 保守|O3 诱导|O7 针对性对手|最坏遗憾（百分点）|
|---|---:|---:|---:|---:|---:|
|P0 即抢|51.0%|84.4%|83.4%|11.6%|30.90|
|P1 静态|48.6%|87.4%|89.4%|8.8%|24.00|
|P2 自适应|72.0%|97.6%|97.4%|24.3%|1.20|
|P3 混合|39.2%|97.6%|97.4%|5.1%|37.80|

采用 [P2](reports/v10_w78_game_policy.md)，结合 [W79 20Q 停止规则](reports/v10_w79_20q_stopping.md)。O7 对 P2 仍赢 729/1000 局。模拟使用估计的延迟和置信度，不能据此推算真实基线胜率。

## 回环实战

127.0.0.1，官方练习版 pk.py，lmfs.v1，冻结 start_v10_agent.sh 启动 connect_agent.py。A 为 V10，B 为固定回答的脚本对手。三场使用同一组合成题，每场 16 题、预览 5 秒。B 依 W75 科目先验进行确定性筛选，O1 全抢，O2 门槛 0.68，O3 门槛 0.82，延迟分别为 2、18、30 ms，Object 均抢。合成题采用简化判分，Code 运行测试。该测试用于确认协议与时序。

LIVE_RESULT

## 官方 Arena

ARENA_RESULT

## 0 Red / 0 Yellow 合规检查

- [x] lmfs-final-gpu（gjzwzh，37563）仅 CUDA_VISIBLE_DEVICES=0。独立 vLLM 0.35.0，BF16，8192，显存利用率 0.21，关闭前缀缓存。28635 的 /v1/models 返回 200，CUDA Graph 捕获完成。全过程复用服务 PID 1924836。
- [x] base_mb，Picture/Riddle 路由 pic3，Cast 路由 cast-v8。未更改共享 vLLM 和冻结 V5–V9。
- [x] Dev 和 Agent 均 arc_cpu_solver=False。仅 Dev 28 题库进入离线评测。ARC 保留颜色 TTA、模型生成程序 k=3，Code 保留 diverse CodeT，Math 启用精确运算提示。
- [x] 启用 V8_LORA_ROUTE、V9_DEFAULT、V9_ARC_COLOR_TTA、V9_CODE_DIVERSE_CODET、V10_DEFAULT、V10_MATH_CLEAN、V10_ARC_PURE_PROGRAM、V10_GAME_POLICY。V10_PIC_EXTRACT、V10_CAST_TOP2、V10_RIDDLE_TIR 均显式为 0。沿用 W68 风险开关禁用清单，完整设置见 [启动脚本](deploy_37563/start_v10_agent.sh)。
CLEAN_RESULT

## 启动与回退

在官方机的两个独立终端依次执行。先核对 [55 项 SHA-256 清单](LMFS_V10_FINAL_SHA256SUMS.txt)，覆盖 base 配置、两个适配器的配置和权重、48 个运行时文件及两份启动脚本，不含 base 权重和缓存。

~~~bash
cd /ai/lmfs2026/gjzwzh/v8 && sha256sum -c LMFS_V10_FINAL_SHA256SUMS.txt
bash /ai/lmfs2026/gjzwzh/v8/start_v10_server.sh
~~~

确认日志捕获 CUDA Graph，curl -fsS http://127.0.0.1:28635/v1/models 列出三个模型后，按授权接入裁判，连接码仅交本局裁判。

~~~bash
env JUDGE_IP=172.23.166.133 JUDGE_PORT=8080 bash /ai/lmfs2026/gjzwzh/v8/start_v10_agent.sh
~~~

回退时先退出本方 Agent，再停止本方服务，确认 28635 释放和本账号 GPU 0 占用归零。在同一根目录依次运行 bash start_v9_clean_server.sh 和 env JUDGE_IP=172.23.166.133 JUDGE_PORT=8080 bash start_v9_clean_agent.sh。无需覆盖任何文件。

远端证据位于 /ai/lmfs2026/gjzwzh/v8/w82/，包括 6101、6102 的 dev_v41_summary.json、server、mem、live、posts、game0–2.json 和 stats.py。
