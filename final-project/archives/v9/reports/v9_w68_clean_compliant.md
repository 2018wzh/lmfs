# W68 · V9 Clean Compliant | Official A800 GPU 0 · Dev 28
每轮并发 4，448 个唯一请求，七科各 56 题，另有 Object 56 题不计分（两轮均 2/56）。基线取自 V9_FINAL.md。
|版本|Seed|ARC|Picture|Poem|Riddle|Math|Code|Cast|总分 /160|P95 秒|峰值 MiB|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|V9 Final 清理前|6101|29|45|52|30|36|50|32|112.500000|5.931|16778|
|V9 Final 清理前|6102|28|45|52|30|35|50|32|111.785714|5.962|16778|
|V9 Final 清理前|均值|28.5|45|52|30|35.5|50|32|112.142857|5.947|16778|
|V9 Clean Compliant|6101|14|45|52|30|31|50|32|105.357143|5.905682|16860|
|V9 Clean Compliant|6102|14|45|52|30|29|49|32|104.107143|6.119707|16860|
|V9 Clean Compliant|均值|14|45|52|30|30|49.5|32|104.732143|6.012695|16860|

均分下降 7.410714 分，其中 ARC 下降 5.178571 分。P95 均值取两轮 P95 的算术平均，显存取 gjzwzh 最大采样值。
- [x] 两轮各 TIMEOUT=0、EMPTY_OUTPUT=0、HTTP 400=0、Calib=0、Holdout=0。仅本地 Dev，未连接真实裁判。
- [x] ARC 删除 8 个规则模块及校准器、权重、规则平票路径。Agent、PK、Dev 均固定 arc_cpu_solver=False。保留模型、D4/颜色 TTA 和模型程序执行。
- [x] 20Q 删除答案表、外部策略导入、固定属性和对手压力策略。仅模型提问与猜测。Math 删除视觉、领域、公式及单位规则，保留模型推理与 [CALC]。
- [x] 合成预热，移除 _last_resort，关闭 ARENA_P0。W67 指定风险开关均为 0。保留 LoRA 路由、ARC_COLOR_TTA、CODE_DIVERSE_CODET。
- [x] activate_v8.sh 隔离 vLLM 0.35.0，CUDA_VISIBLE_DEVICES=0，利用率 0.21，前缀缓存关闭，CUDA Graph 已捕获。base_mb + pic3（Picture/Riddle）+ cast-v8（Cast）。
- [x] 39 个 Python 文件编译通过，运行时导入及禁用项扫描通过。9 项本地测试通过，43 个文件及两脚本 SHA-256 一致，两个脚本均通过 bash -n。
- [x] vLLM 和评测进程均已退出。退出时 resource_tracker 提示 1 个待清理信号量，复核 gjzwzh GPU 0 为 0 MiB，其他用户进程保留。

远端根目录为 lmfs-final-gpu:/ai/lmfs2026/gjzwzh/v8/，运行时为 runtime_v9_clean/。证据见 reports/w68/{6101,6102}/、mem、server.log、verify.sha。
- 服务脚本 /ai/lmfs2026/gjzwzh/v8/start_v9_clean_server.sh
- 代理脚本 /ai/lmfs2026/gjzwzh/v8/start_v9_clean_agent.sh（JUDGE_IP 默认 172.23.166.133，JUDGE_PORT 默认 8080，仅暂存）
- 本地镜像 D:/Workspace/lmfs/lmfs-champ/v8/runtime_v9_clean/ 和 deploy_37563/start_v9_clean_{server,agent}.sh
