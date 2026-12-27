# V9 · W66 版本日志

2026 年 12 月 26 日 · 在 W45 上隔离 ARC 改动

|Dev 28 /160|Arena|验收状态|
|---|---|---|
|112.142857|练习 3 胜 0 负|W67 严格审查未通过|

## 实现与复盘

沿用 base_mb 与两套 LoRA，恢复 W45 显式配置，仅新增 arc_turbo 并替换 ARC CPU 搜索分支。较 W45 双种子均分增加 0.446429，ARC 平均多对 2.5 题，看图和角色各少 0.5 题。W67 指出 ARC 独立规则、20Q 答案表和数学 CPU 路径风险。

## V9 Clean · W68

关闭 CPU 求解并移除 ARC 规则模块、校准器与规则平票路径，保留 LoRA 路由、模型程序执行及 D4/颜色 TTA。双种子均分 **104.732143/160**，下降 7.410714，其中 ARC 占 5.178571。两轮无超时或空答。后续以 Clean 为合规改造基线。W71 未取得终局，W72 未开赛，均无可核验官方比分。

## 证据

[W66](V9_FINAL.md) · [W67 审查原文](reports/raw_last/v9_w67_compliance_audit_last.md) · [W68](reports/v9_w68_clean_compliant.md) · [W71](reports/v9_w71_official_arena_result.md) · [W72](reports/v9_w72_official_arena_result.md)

## 归档清单

迁入 99 个文件。下列清单含副本，逐文件来源见[迁移记录](../moves.csv)。

- [LMFS_V9_FINAL_SHA256SUMS.txt](LMFS_V9_FINAL_SHA256SUMS.txt)
- [reports/](reports/)（78 个文件，含子目录）
- [tmp/](tmp/)（20 个文件，含子目录）
- [V9_FINAL.md](V9_FINAL.md)
- [work/](work/)（1 个文件，含子目录）
