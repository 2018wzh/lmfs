# V6 推理留档与错因复现

## 两套目录

- 旧的 LMFS_V6_p305t_title_runtime_evidence.zip 和 L40 上的 candidate_v6_p305t_title 保持只读。它们对应原先的两次七科评测。新仪表不能补回旧对局没有保存的内容。
- 新的 candidate_v6_p305t_trace2 是单独的 QA 候选，保持 P305T 权重不变。原程序和配置从旧包核对摘要后取出，只替换 overlay 所列模块。改动见 [harness.diff](harness.diff)。对局留档默认由 launch.py 开启。唯一有意改变答题策略的地方是猜物轮次换算。没有把其他推测性的改进混入成绩。

完整目录在 L40 的 `/sata/public/zhw/lmfs-v6/candidate_v6_p305t_trace2/`。本地发行包不带约 8.5 GiB 的权重，需要先核对 SHA‑256，再以既有离线环境启动。默认仅支持 L40 物理 0 卡，显式指定 LMFS_L40_SLOT=1 时只接受同机已授权的 1 卡。启动时检查物理卡、UUID、显存和负载。比赛时只能启动一位正式参赛智能体。三场本地练习中的第二位智能体只用于协议测试。5090 上的 Gen‑2 试验是另一条诊断路径。

## 记录内容

每个 WebSocket 连接写一份 JSONL。比赛入口将文件放在其上级目录的 `agent-时间/decision-traces/`，退出时保留。本地记录目录权限 0700，文件权限 0600。若直接运行非封装代理，需要显式传入 LMFS_TRACE_DIR、LMFS_TRACE_WEIGHT、LMFS_TRACE_POLICY，否则不开启。记录不传到裁判，不作为模型输入。

[一轮合成示例](synthetic_example.jsonl)由 [sample_trace.py](sample_trace.py) 的虚拟后端生成，供检查字段，不能当作模型实测。真实的 Gen‑2 三场记录保存在 target5090 的 `/data/lmfs2026/wzhgjz/final_project/v6_review_1224/`，两方分别在 `agent-20261224-193436/decision-traces/` 与 `protocol_gen2b/peer-traces/`。本地仅带匿名计数。每个连接末行先查看 sealed 与 dropped，再看前一行的 last_phase 与 reason。二者均为 finished 才表示正常结束。

| 事件 | 含义 |
|---|---|
| connected、snapshot、context | 权重与策略标识、连接、rev、题号、回合、剩余秒数、提示状态、已揭格、公开动作类别、推理内容代次 |
| model_begin、model_end | 请求 ID、分支类型、温度与长度约束、实际返回的文本或分数、耗时、取消与异常。未生成文本的分支不会生成解释 |
| candidate、check、verification、rerank | 候选与来源、置信度、程序摘要与逐项通过标志、分支结果、候选是否被选中 |
| superseded、excluded、cancel、purged | 换图或提示后失效、排除数、取消与清空。清理时保留原题代次和触发版本 |
| buzz_rule、help_rule、pick_rule、decision、sent | 抢答、求助、选格条件与最终采用的候选。sent 仅表示客户端完成发送 |
| protocol_notice、closed、sealed | 服务端通知、关闭原因、写盘完整性、未排空的检查数和丢弃数 |

不要将未带版本号的过期通知强行映射到上一个动作。验收通过的是完整练习赛，需要同时检查连接最后阶段为 finished、被记录的模型请求全部收尾、没有丢弃、文件有 sealed 尾行以及裁判计数一致。断线后新连接单独记录。写盘失败时向进程日志报告 TRACE_WRITE_FAILED 或 TRACE_INCOMPLETE，不能因此宣称成功留档。已取消请求不留未完成的流式片段。生成文本可能复述题面，原始 JSONL 应限制访问，不能作为以后题目的检索源。不要把本目录的统计文件当成逐题原始日志。

## 本机复现

在原工作区的 lmfs-champ/v6/swarm 下执行。使用当前项目依赖，运行时模块由脚本从旧包临时还原。代码会核对原始 ZIP 和清单。probe_cast、probe_riddle 还需原工作区的训练侧统计输入。

```powershell
python -B -X utf8 reproduce.py
python -B -X utf8 check_trace.py
python -B -X utf8 suite.py
```

第一项针对旧版本复现问题。第二项针对新增留档、并发、取消、异常和猜物修复。第三项在临时目录装配同一候选，使用合成事件、模拟后端和公开练习代码。完整项目中会读取非 Dev 数据的测试模块没有加入本次回归，未调整旧断言。

[path_audit.py](path_audit.py)仅在原 L40 工作区读取已完成的 Dev 记录和比赛记录，用于离线统计。[objects.py](objects.py)仅统计本地 192 局代理日志。[gen2_bundle.py](gen2_bundle.py)只打包冻结的 28 套 Dev。远端脚本包括针对特定机器、版本、槽位和空目录的保护，不要在已有结果目录原地重跑。
