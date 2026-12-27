# V6 · P305T 版本日志

2026 年 12 月 24–25 日 · 提高诗经召回并比较路由方案

|Dev 28 /160|Arena|验收状态|
|---|---|---|
|100.54|未见正式终局|闭卷召回，按篇隔离另列|

## 实现与复盘

交付篇名辅助版，单套 BF16，无外部教师或检索库。两轮 101.25、99.82，诗经均为 53/56。ZIP 只含代码和证据等，完整权重留在原机器。

公开原文召回与未见篇目泛化需分开报告。按篇隔离的普通权重最高 98.93，仅跑一轮。多 LoRA 路由最高 103.04，仅作对照。仍未达到 110，保留 V5 回退。

## 证据

[交付](V6_DELIVERY.md) · [分科复盘](V6_SWARM_REVIEW.md)

## 归档清单

迁入 16 个文件。下列清单含副本，逐文件来源见[迁移记录](../moves.csv)。

- [LMFS_V6_p2_choice_rep_runtime_evidence.zip](LMFS_V6_p2_choice_rep_runtime_evidence.zip)
- [LMFS_V6_p2_multi_runtime_evidence.zip](LMFS_V6_p2_multi_runtime_evidence.zip)
- [LMFS_V6_p305_anchor_runtime_evidence.zip](LMFS_V6_p305_anchor_runtime_evidence.zip)
- [LMFS_V6_p305_multi_runtime_evidence.zip](LMFS_V6_p305_multi_runtime_evidence.zip)
- [LMFS_V6_p305t_title_runtime_evidence.zip](LMFS_V6_p305t_title_runtime_evidence.zip)
- [LMFS_V6_qualification.zip](LMFS_V6_qualification.zip)
- [LMFS_V6_swarm_audit.zip](LMFS_V6_swarm_audit.zip)
- [V6_DELIVERY.md](V6_DELIVERY.md)
- [V6_ENGINE_TEAM.md](V6_ENGINE_TEAM.md)
- [V6_FRONTIER.md](V6_FRONTIER.md)
- [V6_NEON_REVIEW.md](V6_NEON_REVIEW.md)
- [V6_PLAN.md](V6_PLAN.md)
- [V6_PROGRESS.md](V6_PROGRESS.md)
- [V6_SCORECARD.md](V6_SCORECARD.md)
- [V6_SWARM_REVIEW.md](V6_SWARM_REVIEW.md)
- [V6_TIMING.md](V6_TIMING.md)
