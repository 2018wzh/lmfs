# V10 Final · W88 版本日志

2026 年 12 月 27 日 · 在关闭独立 ARC 求解的条件下提升模型推理

|Dev 28 /160|Arena|验收状态|
|---|---|---|
|105.982143|W88 未复赛，W82 官方 100–50|内部检查无红黄项，未获独立认证|

## 实现与复盘

沿用 base_mb、pic3 和 cast-v8。W82 双种子 104.375000，本地三场 1 胜 2 负，官方单场以 100–50 胜 DeepSeek Flash，最后两题猜中。该场不能推算长期胜率。

W88 仅新增 ARC 深度 TTA，关闭程序修复、数学深算和代码深调试。并发 4 两轮 105.892857、106.071429，均值比 V9 Clean 高 1.250000。并发 1 单轮 106.964286。三轮 ARC 均为 15/56，无超时、空答或 HTTP 400。并发 4 的 P95 升至 7427.086 和 7521.144 ms，双种子不足以证明稳定提升。

[冻结原件](../../lmfs-champ/v8/V10_FINAL.md) · [部署](../../lmfs-champ/v8/deploy_37563/) · [原始清单](../../lmfs-champ/v8/LMFS_V10_FINAL_SHA256SUMS.txt) 始终以原位置为准。

## 证据

[验收副本](V10_FINAL.md) · [W87 消融](reports/v10_w87_deep_tps_c1.md) · [官方导出](reports/w82_v10_official_arena_match.json) · [雷达图](v10_radar_comparison.png)

## 归档清单

迁入 81 个文件。下列清单含副本，逐文件来源见[迁移记录](../moves.csv)。

- [LMFS_V10_FINAL_SHA256SUMS.txt](LMFS_V10_FINAL_SHA256SUMS.txt)
- [reports/](reports/)（58 个文件，含子目录）
- [V10_FINAL.md](V10_FINAL.md)
- [v10_radar_comparison.png](v10_radar_comparison.png)
- [work/](work/)（23 个文件，含子目录）

## W94 · 2026-12-27 · 生产清理

W94 已部署至 37563，仅保留 W88 最终推理路线。实验开关已移除，端口仍可通过 V10_PORT 设置。本机、远端各 51/51 通过，清单 48/48 通过。Dev 01 号库 8 题全部返回，错误、超时、空输出、Calib、Holdout 均为 0。最终 GPU 0 采样峰值 16,080 MiB，关停后本账号 0 MiB，28635 可绑定。未接入在线裁判。 [部署与回退记录](reports/v10_w94_prod_clean_deploy.md)

## W102/W103 · 2026-12-27 · `CDD` (`Code Deep Debug`) 晋升生产

基于 `external_stress_200/`（`ARC-200` / `Code-200`, `Calib=0, Holdout=0`）配对消融（[W102 报告](reports/v10_w102_stress200_lora_cdd_ablation.md)），`CDD` 在 `base_mb` 上显著提升 `+4.5 pp`（`119 → 128/200`, `p=0.0490`），并在 `code_gpt_v9` 上复现 `+5.0 pp`（`113 → 123/200`, `p=0.0129`）；全部搁置 LoRA 与 `V10_ARC_PROG_REPAIR` 继续 REJECT。已将 `deep_debug` 永久合入生产 `runtime_v10/`（零实验开关），本机与远端 `pytest` 均 `54/54` 通过，`37563` GPU 0（`15,936 MiB`）Dev 01 冒烟 `8/8` 通过（`0` 错误 / 超时 / 空输出），关停后本账号 GPU 0 `0 MiB`、`28635` 已释放，`LMFS_V10_FINAL_SHA256SUMS.txt` 校验 `48/48` 通过。
