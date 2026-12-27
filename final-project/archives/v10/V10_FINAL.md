# LMFS 2026 · V10 Final · Worker 88 · 2026-12-27

正式 A800 GPU 0 上，并发 4 双种子均分 **105.982143/160**，比 V9 Clean（104.732143）高 1.250000 分，比 W82（104.375000）高 1.607143 分。并发 1 的单种子成绩为 **106.964286/160**。三轮 ARC 均为 15/56。并发 4 的 P95 比 W82 的约 6 秒更长。两个种子不足以证明稳定提升。

## W88 官方机本地 Dev 28 验收

|轮次|并发|种子|ARC|Picture|Poem|Riddle|Math|Code|Cast|总分 /160|P95 ms|峰值 MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A|1|6101|15|45|52|30|33|50|33|106.964286|5960.370|16652|
|B|4|6101|15|46|52|30|32|49|32|105.892857|7427.086|16652|
|C|4|6102|15|46|52|30|34|49|31|106.071429|7521.144|16652|

每轮 448 个唯一 Dev 题目，七科各 56 题，另计 Object 均为 2/56。共 1,344 次提交，TIMEOUT、EMPTY_OUTPUT、HTTP 400、Calib、Holdout 均为 0。按 gjzwzh 进程合计的 GPU 0 采样峰值 16,652 MiB（约 17.46 GB），关停后 0 MiB，28635 已释放。远端 sha256sum -c 通过 56/56。

P95 取全部 448 题的最终提交耗时。A、B、C 的模型请求数分别为 2,925、2,880、2,886。服务端 CST 13:53:09 至 14:20:35 共用 PID 2380634，CUDA Graph 捕获完成，127.0.0.1:28635/v1/models 返回 200。仅使用 CUDA_VISIBLE_DEVICES=0 和 activate_v8.sh 中的独立 vLLM 0.35.0，显存比例 0.21，最大并发序列 8，base_mb 加 pic3 和 cast-v8。全程未连接裁判。

[W88 原启动脚本](../../archives/v10/pre_clean_w88_backup/deploy_37563/start_v10_agent.sh) 沿用下方 W82 开关，新增 V10_ARC_DEEP_TTA=1，显式关闭 V10_ARC_PROG_REPAIR、V10_MATH_DEEP_CALC、V10_CODE_DEEP_DEBUG。arc_cpu_solver=False，实战预览上限 4.3 秒。A 模拟单人答题负载，不含抢答和裁判网络延迟。

远端 /ai/lmfs2026/gjzwzh/v8/w88/ 保留 go、run.py、status、server、mem、verified 和 A/B/C 各轮明细。外置入口沿用 W82 的提示词哈希及路径修正，在每个 sprint_eval 答题会话创建后设置 own_answer_turn=True 并检查对手未激活。Object 沿用原独立路径。首次 A 提交完毕后因日志链接缺少 .log 后缀导致汇总失败，保留于 attempt1/，不计入上表。修正后重新连续跑完三轮。退出时 resource_tracker 提示清理 1 个信号量，14:21 CST 复核仅余本次检查进程和 SSH 会话。

## 升级依据

[W84 A800 吞吐曲线](reports/v10_w84_a800_tps.md) 使用 398 个输入 token、512 个输出 token 的同步合成请求，每档一次。

|请求数|平均解码 tok/s|总吞吐 tok/s|最大首字延迟 ms|4.3 秒预览预算 token|
|---:|---:|---:|---:|---:|
|1|136.94|132.33|137.4|513|
|4|127.42|490.12|166.8|473|
|8|119.50|864.63|465.7|408|
|12|120.04|703.45|4648.1|0|
|16|115.44|889.04|4785.7|0|

超过 8 个并发请求时，最慢请求的首字延迟已超过预览窗口。预算含 10% 余量，超过 512 的部分为外推。

[W87 L40 并发 1 消融](reports/v10_w87_deep_tps_c1.md) 在 6101 上逐科配对 56 题。ARC 修复从 12 提升到 14，深度 TTA 从 12 提升到 15，二者合用仍为相同的 15 题。单开深度 TTA 的 ARC P95 从 5721 增至 9471 ms。数学深算从 33 降至 29，代码深调试保持 49。故只新增深度 TTA。

## W82 历史基线与合规证据

以下至启动与回退章节前均为 W82 记录。100–50 的官方 Arena 成绩属于 W82，未用 W88 复赛。

官方 A800 GPU 0 双种子均分 **104.375000/160**。相对 [V9 Clean](reports/v9_w68_clean_compliant.md) 的 104.732143 下降 0.357143。数学平均多解对 2.5 题，ARC、诗词和代码各少 1 题。两个种子不足以证明稳定提升。以 Dev 分数为首要目标时，保留 V9 Clean 回退选项。

## W82 历史 Dev 28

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

|对手|A–B|A 抢答次数|抢答 P95 ms|总请求|B 答题区间|区间内新增请求|
|---|---:|---:|---:|---:|---:|---:|
|O1 Instant-Buzzer|65–70|14|1.2097|63|10|0|
|O2 Conservative|65–70|14|1.1566|63|10|0|
|O3 Trap|60–50|14|1.0418|57|6|0|

三场 1 胜 2 负。48 题均结束，断连、答题 timeout、同步失败、交付失败、过期或非法动作均为 0。O3 的 Q13、Q14 双方均未抢，触发两次 no_buzz，各扣双方 5 分。抢答延迟从 buzz_open 至裁判收到 A 的有效 buzz，最近秩 P95 在 14 次中取最大值。独立观察器记录 HTTPX POST 单调时钟，与裁判同机的 B 答题区间比对。统计新发请求，不计此前已发出的请求。

赛前和赛后分别取消 1、2、4 条活跃流，running 与 waiting 均归零。排空耗时依次为 117/117/118 和 125/124/127 ms，六轮各复用四路，24/24 均返回 HTTP 200 和非空 choices。

**诊断记录**　最初沿用 W66 合成题，Code 缺末行签名，Cast 缺九项候选，诗词空位数不符。三场均 10–80，均在 Q11、13、14 超时，保留于 w82/game*.json。上表为修正题面并通过解析预检后重新完成的三场，详见 w82/valid/。两组共六场本机回环，冻结代码相同。

## 官方 Arena

**V10 Final 4B（A）100–50 DeepSeek Flash 基线（B）**。2026-12-27，ecnu-n100 直连 172.23.166.133:8080，新席位查询返回 ready。仅发起一场，ID f1b858032d241179。前 14 题打平，A 在最后两题分别于第 13 和 15 轮猜中。单场结果不能估计长期胜率。

[原始导出](reports/w82_v10_official_arena_match.json) 共 150 条事件，finished、dispatch_complete 均已核实。下载前后 SHA-256 为 48ece0e97844d64c5fc078319138c0335470be1c921964a98efab6391a2054c4。一次远程查询超时后按同一 ID 和当前 rev 继续，未重复开局。比赛事件中无 timeout、断连或同步错误。

|题号|科目|抢答|判定|本题 A/B|累计 A–B|
|---|---|---|---|---:|---:|
|Q1|arc|A|A 对|+10/+0|10–0|
|Q2|arc|A|A 对|+10/+0|20–0|
|Q3|picture|A|A 错、B 对|-5/+10|15–10|
|Q4|picture|A|A 对|+10/+0|25–10|
|Q5|poem|A|A 对|+10/+0|35–10|
|Q6|poem|A|A 对|+10/+0|45–10|
|Q7|riddle|A|A 错、B 对|-5/+10|40–20|
|Q8|riddle|A|A 错、B 对|-5/+10|35–30|
|Q9|math|A|A 对|+10/+0|45–30|
|Q10|math|A|A 错、B 错|-5/-5|40–25|
|Q11|code|A|A 错、B 错|-5/-5|35–20|
|Q12|code|A|A 对|+15/+0|50–20|
|Q13|cast|B|B 对|+0/+15|50–35|
|Q14|cast|B|B 对|+0/+15|50–50|
|Q15|object|A|A 第13轮猜中面包|+25/+0|75–50|
|Q16|object|A|A 第15轮猜中兔子|+25/+0|100–50|

诗词核对完整原文，数学求助按选项判定。Q11 双方均仅比较列表长度，未通过全部测试，Q12 A 通过 4/4。Cast 接受参考角色本名。20Q 按常见属性回答是非问题，猜错仅转交回合。

## 0 Red / 0 Yellow 合规检查

- [x] lmfs-final-gpu（gjzwzh，37563）仅 CUDA_VISIBLE_DEVICES=0。独立 vLLM 0.35.0，BF16，8192，显存利用率 0.21，关闭前缀缓存。28635 的 /v1/models 返回 200，CUDA Graph 捕获完成。全过程复用服务 PID 1924836。
- [x] base_mb，Picture/Riddle 路由 pic3，Cast 路由 cast-v8。未更改共享 vLLM 和冻结 V5–V9。
- [x] Dev 和 Agent 均 arc_cpu_solver=False。仅 Dev 28 题库进入离线评测。ARC 保留颜色 TTA、模型生成程序 k=3，Code 保留 diverse CodeT，Math 启用精确运算提示。
- [x] 启用 V8_LORA_ROUTE、V9_DEFAULT、V9_ARC_COLOR_TTA、V9_CODE_DIVERSE_CODET、V10_DEFAULT、V10_MATH_CLEAN、V10_ARC_PURE_PROGRAM、V10_GAME_POLICY。V10_PIC_EXTRACT、V10_CAST_TOP2、V10_RIDDLE_TIR 均显式为 0。沿用 W68 风险开关禁用清单，历史开关见 [清理前脚本](../../archives/v10/pre_clean_w88_backup/deploy_37563/start_v10_agent.sh)。
- [x] 两轮 Dev 的 gjzwzh GPU 0 采样峰值各 16,782 MiB。全流程每约 1 秒按 PID 所属用户采样，1,776 条进程记录，峰值 16,992 MiB，低于 20.0 GB。采样无法排除间隔内瞬时峰值。
- [x] 三场有效回环共 26 个对手答题区间，新增调用 0。取消和复用均通过。官方只创建一局。
- [x] 退出后 gjzwzh GPU 0 为 0 MiB，28635 拒绝连接，无本账号 vLLM、Agent、评测及监控进程。resource_tracker 报告 1 个待清理信号量。关停后远端 sha256sum -c 再验 55/55 通过。

上述清单范围内未发现红黄项，未取得主办方独立合规认证。评测入口兼容问题、原始合成题超时和退出警告均保留记录。

## W94 生产启动与回退

在官方机的两个独立终端依次执行。先核对 [48 项 SHA-256 清单](LMFS_V10_FINAL_SHA256SUMS.txt)，覆盖 35 个运行时文件、两份启动脚本、base 和两个适配器的配置与权重。

~~~bash
cd /ai/lmfs2026/gjzwzh/v8 && sha256sum -c LMFS_V10_FINAL_SHA256SUMS.txt
bash /ai/lmfs2026/gjzwzh/v8/start_v10_server.sh
~~~

确认日志捕获 CUDA Graph，curl -fsS http://127.0.0.1:28635/v1/models 列出三个模型后，按授权接入裁判，连接码仅交本局裁判。

~~~bash
env JUDGE_IP=172.23.166.133 JUDGE_PORT=8080 bash /ai/lmfs2026/gjzwzh/v8/start_v10_agent.sh
~~~

回退时先退出本方 Agent，再停止本方服务，确认 28635 释放和本账号 GPU 0 占用归零。在同一根目录依次运行 bash start_v9_clean_server.sh 和 env JUDGE_IP=172.23.166.133 JUDGE_PORT=8080 bash start_v9_clean_agent.sh。无需覆盖任何文件。

远端证据位于 /ai/lmfs2026/gjzwzh/v8/w82/，包括 6101、6102 的 dev_v41_summary.json、server、mem、valid/ 下的 live、posts、game0–2.json 和 stats.py。

## W94 · 2026-12-27 · 生产清理

W94 已部署至 37563，仅保留 W88 最终推理路线。实验开关已移除，端口仍可通过 V10_PORT 设置。本机、远端各 51/51 通过，清单 48/48 通过。Dev 01 号库 8 题全部返回，错误、超时、空输出、Calib、Holdout 均为 0。最终 GPU 0 采样峰值 16,080 MiB，关停后本账号 0 MiB，28635 可绑定。未接入在线裁判。 [部署与回退记录](../../archives/v10/reports/v10_w94_prod_clean_deploy.md)

## W102/W103 · 2026-12-27 · `CDD` (`Code Deep Debug`) 晋升生产

基于零泄露合成压力测试集 `external_stress_200/`（`ARC-200` + `Code-200`，`Calib=0, Holdout=0`）的配对 McNemar 消融（[W102 报告](../../archives/v10/reports/v10_w102_stress200_lora_cdd_ablation.md)）：

- **晋升项**：**`Code Deep Debug` (`CDD` / `deep_debug`)** 在 `base_mb` 上将 `Code-200` 从 `119/200` 提升至 **`128/200`（`+4.5 pp`, `+13/-4`, 双侧 McNemar `p=0.0490`）**，10/10 个算法族零退步，0 超时、0 空输出，P95 延迟仅 `+1.67s`；在 `code_gpt_v9` 上亦独立复现（`113 → 123/200`, `+5.0 pp`, `p=0.0129`）。现已永久内置于 `runtime_v10/`（`v10.deepen("code")` 与 `code_codet.deep_debug`），**无任何实验开关**。
- **继续拒绝项**：全部搁置 LoRA（`arc_pure_v10`、`arc_grid_v10`、`arc_strong_v9`、`arc_gpt_v9_xl`、`code_gpt_v9`）与 `V10_ARC_PROG_REPAIR` 均无统计显著净收益，保持 **REJECT**，生产模型仍为 `base_mb` + `pic3` + `cast-v8`。
- **W103 部署与冒烟验证（`lmfs-final-gpu` / `37563` GPU 0）**：
  - 备份 W94 运行时至 `/ai/lmfs2026/gjzwzh/v8/backup_w94_before_cdd/`。
  - 本机与远端 `pytest` 均 **`54/54` 通过**（含 `deep_debug` 回归单测与生产目录零实验开关检查）。
  - `CUDA_VISIBLE_DEVICES=0` 启动独立 `vllm 0.35.0`，`/v1/models` 返回 200（`base_mb`、`pic3`、`cast-v8`），显存 **`15,936 MiB`**（< 20 GB）。
  - Official Dev 01 号库 8 题冒烟（7 计分科 + 1 Object）：`errors=0, timeouts=0, empty=0, http_errors=[], calib_requests=0, locked_holdout_requests=0`；`code` 路径正常走完 CodeT + `deep_debug`（10 次模型请求，2.03s）。
  - 关停后本账号 GPU 0 占用 **`0 MiB`**，端口 `28635` 已释放。`LMFS_V10_FINAL_SHA256SUMS.txt` 已重算并校验 **`48/48` 通过**。
