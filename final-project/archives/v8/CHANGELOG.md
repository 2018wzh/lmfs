# V8 · RC1 版本日志

2026 年 12 月 26 日 · 用分科 LoRA 和复核策略突破 110

|Dev 28 /160|Arena|验收状态|
|---|---|---|
|110.09|合成回环 3 胜，每局 115–20|未满足放行条件|

## 实现与复盘

base_mb BF16 按科路由，pic3 负责看图和谜语，cast-v8 负责角色。加入角色拼图复核和自适应猜物。A800 双种子均分过线，6101 同机对照提升 7.14 分，七科无下降。

稳定题少 4 道，终答 P95 增加 1.697 秒。6102 缺同机对照，历史 MB 摘要也不同。合成回环只能验证联调，正式赛和 Blind 16 未验，保留 V7 主指针。

## 证据

[联合复核](V8_FINAL.md) · [W37 回环](reports/w37_live_pk_arena.md)

## 归档清单

迁入 98 个文件。下列清单含副本，逐文件来源见[迁移记录](../moves.csv)。

- [CODEX_HANDOFF.md](CODEX_HANDOFF.md)
- [LMFS_V8_FINAL_SHA256SUMS.txt](LMFS_V8_FINAL_SHA256SUMS.txt)
- [LMFS_V8_HANDOFF.zip](LMFS_V8_HANDOFF.zip)
- [LMFS_V8_REVIEW.html](LMFS_V8_REVIEW.html)
- [reports/](reports/)（81 个文件，含子目录）
- [TEAMMATE_V8_TASKS.md](TEAMMATE_V8_TASKS.md)
- [tmp/](tmp/)（3 个文件，含子目录）
- [V8_DATA_PROGRESS.md](V8_DATA_PROGRESS.md)
- [V8_FINAL.md](V8_FINAL.md)
- [V8_HANDOFF.md](V8_HANDOFF.md)
- [V8_PLAN.md](V8_PLAN.md)
- [work/](work/)（7 个文件，含子目录）
