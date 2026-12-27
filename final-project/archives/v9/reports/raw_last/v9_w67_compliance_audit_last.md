# Worker-67｜V9 Final 对抗性合规审计

**结论：严格合规审查暂不通过。ARC 存在独立规则作答风险，20Q 存在真实硬编码答案表，Math 也有纯 CPU 解题路径。**

本次全程只读，未启动 GPU 任务。因禁止修改任何文件，未写入指定 Markdown，以下为报告正文。

**审计范围**：远端 `37563:/ai/lmfs2026/gjzwzh/v8/runtime_v9_final/` 全部 51 个文件，本地 `lmfs-champ/v8/runtime/` 与 `deploy_37563/` 共 60 个源码及配置文件。下文行号默认对应远端冻结版，`H/` 代表 `runtime_v9_final/harness/`。

**判定依据**：`FINAL_PROJECT_PLAN.md:7` 记录严禁 RAG、100% 参数记忆作答。官方 `final-project-arena/docs/04_学生实验讲义.md:7` 要求微调 4B 模型。未取得语雀最新原文，不能断言官方已经明确禁止所有符号计算。

## 🔴 HIGH RISK｜严格口径必须移除或禁用

| 风险 | 文件、行号及证据 | 禁用方式和预计影响 |
|---|---|---|
| ARC Turbo 直接解题 | `H/arc_turbo.py:43–354,357–393,535–1129`。裁剪、旋转、镜像、连通域、填洞、射线、周期修复、布尔叠图、缩放、平移、形态学、对象筛选、组合搜索 | `V9_ARC_DSL_TURBO=0`。W45 对照约 −0.89/160 |
| ARC V8 DSL | `H/arc_dsl_v8.py:59–252`。视图变换、补全、滑动、重力、裁剪、重绘、叠图、角点、平铺、标记 | `V8_ARC_DSL_V2=0`。独立损失未知 |
| ARC 旧求解器链 | `H/arc_objects.py:10–195` → `arc_relations.py:7–150` → `arc_more.py:16–265` → `arc_v6.py:36–339` → `arc_cpu_solver.py:25–399`。掩码、面板、局部关系、对象过滤、D4、颜色映射、连通域、缩放及组合规则 | 关闭 Turbo 仍会运行。必须关闭 CPU 总入口 |
| ARC 替代分支 | `H/arc_consistency.py:7–186`，`H/arc_search.py:427–476`。规则命中直接返回置信度 0.96 的答案 | `V81_RELATION=0` 仅关闭替代分支；实际需 `arc_cpu_solver=False` |
| **20Q 固定答案表** | `H/object_policy.py:19–35,557–570,648–661,728–730,760`。30 个物品，包括桌子、苹果、汽车、手机、猫等；模型输出失败可以直接取表中答案 | **没有完整关闭开关**。移除候选表、外部 `experiments.object20` 导入及猜测兜底。损失未知 |
| **Math 纯视觉规则解题** | `H/numeric_evidence.py:19–42,107–118,134–143`。图片网格计数、骨牌覆盖递推可独立产出数值并覆盖模型答案 | `V78_EVIDENCE=0`。两轮未观察到这两种规则命中，但会同时关闭中位数修正 |

**ARC 实测影响**：远端 `reports/w66/p{1,2}/dev28/dev_v41_details.jsonl` 两轮各 56 道 ARC，均有 **21 道 CPU 终答，21 道全部正确，其中 15 道模型首答错误**。证据行 `1,2,17,18,33,34,49,50,81,82,97,114,209,257,289,290,306,321,354,370,386`。

如果这些题全部退回模型首答，估计 **−5.36/160**。这是历史回退估算，尚未进行禁用后的重新评测。

**关键区别**：`H/solvers.py:181–194,264–267`、`H/session.py:483–501` 显示通常先调用模型，再运行规则验证。两轮均有模型请求，但 CPU 可以独立决定终答，因此不能以“调用过模型”证明严格合规。

**关闭陷阱**：`H/pk_server.py:201,725` 实际参数是 `--no-arc-cpu-solver`。正式入口 `connect_agent.py:61–66` 没有传递该参数，默认开启。仅修改环境变量无法彻底关闭。

## 🟡 MEDIUM / GRAY ZONE｜建议复核

| 风险 | 证据 | 处理及影响 |
|---|---|---|
| 数学领域专用算法 | `H/quantities.py:94–145`、`fact_calc.py:157–255`、`numeric_evidence.py:103–106,119–143`。模型抽取事实后计算表面积、平衡、路径、中位数等 | `V74_NUMERIC=0 V7_MATH_FACTS=0 V78_EVIDENCE=0`。两轮第 169、394 行均由错转对，首答回退约 −0.71/160 |
| 数学单位及公式表 | `H/checks_v8.py:84–145`、`solvers.py:972–975`，方程、单位换算、减法验算 | `V8_MATH_V2=0`。仅验证候选，损失未知 |
| Cast/Math 无评分猜测 | `H/pk_server.py:155–169,461–474`，模型失败时选择未排除的首个公开角色或 ABCD | 无独立开关，删除 `_last_resort` 猜测分支。可能增加超时 |
| 20Q 固定提问策略 | `H/object_policy.py:70–85,715–761`、`pk_server.py:483–485`，24 个固定属性及对手压力规则 | `V8_OBJECT_COMP=0 V8_OBJECT_ADAPTIVE=0`。不消除答案表。历史策略净胜优势可能下降 |
| 对手作答期间推理 | `H/pk_server.py:409–411`、`hybrid_decision.py:279–348`，取消旧任务后重新启动后台推理 | `V8_ARENA_P0=0` 可关闭，连带影响抢答及求助策略。损失未知 |
| 硬编码诗句 | `serving/backend.py:509–527` 含“关关雎鸠在河之洲”及颜色菜单，仅用于 warmup；本地诗句位于第 543 行 | 建议换成合成字符串，预计零损失 |
| 校准资产 | `H/arc_calibrator.py:8–25`、`calib_weights.json:1`，训练所得概率系数，未发现当前答题入口引用 | 可移除，预计零损失 |
| 多 LoRA 路由 | `deploy_37563/start_v9_agent.sh:6`、`start_v9_server.sh:19`，Picture/Riddle 使用 pic3，Cast 使用 cast-v8 | `V8_LORA_ROUTE=0` 并移除服务注册。与旧单合并方案存在差异，官方是否限制待确认，损失未知 |
| 裁判地址 | `connect_agent.py:31–46,92–97`，IP 和模型地址没有固定白名单；`start_v9_agent.sh:13` 固定回环，V8 脚本第 8 行默认正式地址 | 正式接入前核准目标地址，预计零分数影响；当前 V9 脚本不能直接连接远端裁判 |
| 冻结一致性 | 本地 `arc_search.py、code_codet.py、math_fusion.py、session.py、solvers.py、v9.py、serving/backend.py` 与远端 SHA-256 不同 | 不能直接用本地版本替代冻结版，影响未知 |
| 数据泄漏证明不足 | `V8_FINAL.md:59`、`reports/w20_visual_data.md:2`、`reports/w34_l40_hard_distill.md:3` 只证明部分训练输入检查通过 | **不能签署三份权重全部 Bank52 零泄漏**，需要完整训练数据血缘 |

## 🟢 CLEAN / COMPLIANT｜已有证据支持

- **Picture、Riddle、Poem**：`H/solvers.py:363–434,498–660,683–775`，依赖模型生成或评分。未发现运行时图片标签库、谜底表、成语库、诗经全文索引。
- **诗词处理**：`contracts/prompt_protocol.py:316–343` 使用 Unicode 范围；`H/verse_title.py:25–37`、`verse_recall.py:105–154` 使用模型召回和评分。
- **Cast**：`H/solvers.py:1340–1364` 从公开题面解析人物名单并调用模型评分，未发现动漫角色知识库。
- **Code**：`H/solvers.py:1136–1307`、`code_codet.py:436–末尾`，使用模型生成代码和测试、沙箱执行及一致性排序。未发现固定代码答案库。
- **本地 tokenizer**：`start_v9_agent.sh:6`、`H/pk_server.py:581–587`，确实导入 `transformers.AutoTokenizer`，但固定本地 `base_mb`，设置 `local_files_only=True`、`trust_remote_code=False`。
- **外部模型和检索**：冻结运行源码未发现 SigLIP、DINOv2、ECNU/OpenAI 云 API、3090 推理、向量索引或数据库调用。`cast_kl_siglip` 是适配器路径，未发现运行时教师调用。
- **预推理合法**：官方 `docs/06_同步发题与公平性.md:3–7` 明确允许。`H/pk_server.py:234–242,363–400,519–520` 预览发送回执，仅 buzz 阶段抢答。W66 的 2 秒为模拟配置，官方文档默认 5 秒。
- **求助和取消**：`H/pk_server.py:40–77,434–443`、`hybrid_decision.py:235–258`、`session.py:164–200`。免费及付费求助均有官方接口依据，历史取消复用 24/24 成功。
- **冻结资产**：现场重新计算 SHA-256，远端 51 个文件、启动脚本、base_mb、pic3、cast-v8 均匹配 `LMFS_V9_FINAL_SHA256SUMS.txt:1–65`。
- **GPU**：`start_v9_server.sh:4–19` 固定 GPU 0、0.21。实查 `reports/w66/primary.csv:798` 峰值 16,778 MiB，`live.csv:828` 峰值 16,032 MiB，均低于 20 GB。
- **服务与网络**：`reports/w66/live.log:17,171,210,527` 证明单 vLLM 服务实例，包含独立 EngineCore 及 API 进程。4,241 条已建立 TCP 采样均为回环。当前服务已停止。
- **硬件边界**：冻结部署未发现 33164 或 `/opt/shared-vllm` 写入路径；无法据此证明历史零使用、零修改。`reports/w14_campus_ass4.md:2–7` 明确存在历史 H800 环境记录。

**最终建议：优先消除 20Q 答案表、ARC 全部独立 CPU 求解入口、Math 独立视觉求解。预推理、模型生成程序执行和公开题面候选评分可以保留。**

