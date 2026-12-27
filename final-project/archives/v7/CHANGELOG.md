# V7 · native85 版本日志

2026 年 12 月 25 日 · 冻结可回退的稳定主版本

|Dev 28 /160|Arena|验收状态|
|---|---|---|
|104.46|本机联调 3 局通过|未正式提交|

## 实现与复盘

11:49:30 冻结 v7finalnoon，采用 MB 合并权重、native85 原生与双图路径。两轮均分距 110 差 5.54 分。回环测试共用后端，48 张题卡均触发抢答，竞争产生 48 次过期抢答。

V7.1 的 VH71 配合动态预算、局部重读和校验器，两轮 103.21、102.86，均值 103.04。其对照为额外复核版 MB（101.88）。稳定数学题仍有回退，未替代封版。

## 证据

[封版](V7_FINAL.md) · [V7.1](V7_1_RESULTS.md)

## 归档清单

迁入 21 个文件。下列清单含副本，逐文件来源见[迁移记录](../moves.csv)。

- [LMFS_V7_1_flex_hidden_runtime_evidence.zip](LMFS_V7_1_flex_hidden_runtime_evidence.zip)
- [LMFS_V7_decision_audit.zip](LMFS_V7_decision_audit.zip)
- [LMFS_V7_FINAL_runtime_evidence.zip](LMFS_V7_FINAL_runtime_evidence.zip)
- [LMFS_V7_last_two_audit.zip](LMFS_V7_last_two_audit.zip)
- [LMFS_V7_NATIVE_LAB_runtime_evidence.zip](LMFS_V7_NATIVE_LAB_runtime_evidence.zip)
- [LMFS_V7_shared_final_runtime_evidence.zip](LMFS_V7_shared_final_runtime_evidence.zip)
- [LMFS_V7_shared_runtime_evidence.zip](LMFS_V7_shared_runtime_evidence.zip)
- [LMFS_V7_shared_v2_runtime_evidence.zip](LMFS_V7_shared_v2_runtime_evidence.zip)
- [LMFS_V7_SWARM_REVIEW.zip](LMFS_V7_SWARM_REVIEW.zip)
- [LMFS_V7_V8_SHA256SUMS.txt](LMFS_V7_V8_SHA256SUMS.txt)
- [V7_1_RESULTS.md](V7_1_RESULTS.md)
- [V7_AUDIT.md](V7_AUDIT.md)
- [V7_EXPERIMENTS.md](V7_EXPERIMENTS.md)
- [V7_FINAL.md](V7_FINAL.md)
- [V7_FINAL_RUN.md](V7_FINAL_RUN.md)
- [V7_LAST_TWO.md](V7_LAST_TWO.md)
- [V7_SHARED_GPU.md](V7_SHARED_GPU.md)
- [V7_SWARM_REVIEW.csv](V7_SWARM_REVIEW.csv)
- [V7_SWARM_REVIEW.html](V7_SWARM_REVIEW.html)
- [V7_SWARM_REVIEW.md](V7_SWARM_REVIEW.md)
- [V7_THREE_ATTEMPTS.md](V7_THREE_ATTEMPTS.md)
