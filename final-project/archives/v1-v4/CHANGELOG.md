# V1–V4 版本日志

2026 年 12 月 21 日规则更新至 V5 前 · 建立闭卷基线，按错题补数据

|Dev 28 /160|Arena|验收状态|
|---|---|---|
|异版 84.46，勿横比|未见正式终局|V3 封存记录声明零检索|

## 实现与复盘

V1 复盘覆盖 448 题，V2 提出 8,000 条增量数据目标。V2.5 封存为 Gen‑1。V3 在 Qwen3.5‑4B‑Base 上增量训练并合并为 Gen‑2，沿用角色温度，引入 ARC CPU 求解、CodeT、角色集成和数学多算。封存记录注明未重拟合校准参数、未访问 Locked Holdout。

V4 在 41/464 步停止，留下 7,421 条样本池，没有可继承权重。旧数据的看图措辞与题面不匹配，复用时还需排除重复回放。历史 84.46 与后续本地题库不同。V6 后补的 Gen‑2 同版复测为基础策略 96.07、policy08 97.68，不能倒填为 V4 成绩。

## 证据

[总方案](FINAL_PROJECT_PLAN.md) · [V2 任务](TEAMMATE_V2_TASKS.md) · [V3 封存](../../lmfs-champ/reports/w9_v3_seal/README.md) · [V4 回顾](../v5/V5_PLAN.md) · [补测](../v6/V6_SWARM_REVIEW.md)

## 归档清单

迁入 3 个文件。下列清单含副本，逐文件来源见[迁移记录](../moves.csv)。

- [FINAL_PROJECT_PLAN.md](FINAL_PROJECT_PLAN.md)
- [TEAMMATE_DATA_TASKS.md](TEAMMATE_DATA_TASKS.md)
- [TEAMMATE_V2_TASKS.md](TEAMMATE_V2_TASKS.md)
