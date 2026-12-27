# V5 · B4E2 版本日志

2026 年 12 月 24 日 · 用单套合并权重跨过 90 分

|Dev 28 /160|Arena|验收状态|
|---|---|---|
|90.36|未见正式终局|内部交付，Blind 16 待验|

## 实现与复盘

将 Qwen3.5‑4B‑Base 合并为单套 BF16 权重。推理不依赖 35B 教师、额外适配器、词典或图库，保留 Gen‑2 保底。

相对 A3 平均增加 8.39 分，18 套提升、6 套持平、4 套下降。7 个空答全部来自诗经，42 道语义题待复审。交付时缺同版 Gen‑2 对照，优先补齐对照和诗经召回。

## 证据

[交付](V5_DELIVERY.md) · [题库口径](V5_PLAN.md)

## 归档清单

迁入 7 个文件。下列清单含副本，逐文件来源见[迁移记录](../moves.csv)。

- [LMFS_V5_B4E2_runtime_evidence.zip](LMFS_V5_B4E2_runtime_evidence.zip)
- [LMFS_V5_EXTRA.zip](LMFS_V5_EXTRA.zip)
- [LMFS_V5_EXTRA_60_verified.zip](LMFS_V5_EXTRA_60_verified.zip)
- [TEAMMATE_V5_TASKS.md](TEAMMATE_V5_TASKS.md)
- [V5_DATA_PLAN.md](V5_DATA_PLAN.md)
- [V5_DELIVERY.md](V5_DELIVERY.md)
- [V5_PLAN.md](V5_PLAN.md)
