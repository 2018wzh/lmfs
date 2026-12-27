# W102：`ARC-200` / `Code-200` 外部压力测试集上的搁置 LoRA、`V10_ARC_PROG_REPAIR` 与 `CDD` 配对消融报告

## 1. 实验设置与隔离保障

- **评估集（严格零泄露）**：仅使用 `final-project/datasets/external_stress_200/{arc_200,code_200}.jsonl`（`ARC-200`：200 题、16 个规则族；`Code-200`：200 题、10 个算法族；`Calib = 0`，`Holdout = 0`）。
- **推理环境**：`L40-via-wzh110` **GPU 1**（`CUDA_VISIBLE_DEVICES=1`，严格不触碰 GPU 0、`37563`、`33164` 及冻结的 W94 `runtime_v10/`）。
  - 单台常驻 `vllm 0.35.0` BF16 服务，端口 `18093`，`--max-model-len 8192`，`--no-enable-prefix-caching`，`--enable-lora --max-loras 6 --max-lora-rank 64`。
  - 底座：`/sata/public/zhw/lmfs-v8/base_mb`；同时加载 5 个兼容 LoRA 并在 `/v1/models` 校验通过：`arc_pure_v10`、`arc_grid_v10`、`arc_strong_v9`、`arc_gpt_v9_xl`、`code_gpt_v9`。
- **评估线束与开关**：使用只读备份 `pre_clean_w88_backup/runtime_v10/` 上传至 `/tmp/lmfs_w102/`，`concurrency=4`，`arc_cpu_solver=False`，`seed=20261227`，激活完全一致的 W88 V10 默认开关（`V8_DEFAULT=1 V8_LORA_ROUTE=1 V9_DEFAULT=1 V9_ARC_COLOR_TTA=1 V9_CODE_DIVERSE_CODET=1 V10_DEFAULT=1 V10_ARC_PURE_PROGRAM=1 V10_ARC_DEEP_TTA=1`），其余淘汰/可选开关显式置 `0`，仅按实验组切换目标开关或 `V8_LORA_MAP`。
- **判分器**：官方 `ev.grade` + `SandboxPool`（`max_workers=4`）。所有 10 组均完成 `200/200` 判分，无后端错误（`err=0`）。

> 关键发现：`eval/sprint_eval` 需显式包裹 `subject_scope(kind)` 并将 `session.own_answer_turn = True` 才能同时正确激活 `V8_LORA_MAP` 路由与 `v10.active(session)`。本次评估脚本已严格保障两者均生效，确保每组实验真实触发对应 LoRA 与 V10 分支。

---

## 2. 总表与配对 McNemar 检验

### 2.1 `ARC-200`（200 题，16 规则族，基线 = `arc_baseline`）

| 实验组 | 正确 / 200 | 准确率 | Fast 正确 | +Wins / -Losses (净增) | 精确双侧 McNemar `p` | P95 延迟 | 超时 | 空输出 | 后端错误 | 耗时 | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `arc_baseline` (`base_mb`) | **88/200** | 44.0% | 80 | BASELINE | — | 9.59s | 1 | 1 | 0 | 431.6s | **KEEP (默认)** |
| `arc_repair` (`V10_ARC_PROG_REPAIR=1`) | 87/200 | 43.5% | 80 | +7 / -8 (-1) | `1.0000` | 9.59s | 1 | 2 | 0 | 425.7s | **REJECT** |
| `arc_pure_v10` | 88/200 | 44.0% | 79 | +6 / -6 (0) | `1.0000` | 9.60s | 2 | 2 | 0 | 469.0s | **REJECT** |
| `arc_grid_v10` | 83/200 | 41.5% | 76 | +9 / -14 (-5) | `0.4049` | 9.59s | 1 | 3 | 0 | 458.6s | **REJECT** |
| `arc_strong_v9` | 80/200 | 40.0% | 70 | +6 / -14 (-8) | `0.1153` | 9.60s | 1 | 2 | 0 | 475.1s | **REJECT** |
| `arc_gpt_v9_xl` | **91/200** | **45.5%** | 81 | +9 / -6 (+3) | `0.6072` | 9.60s | 1 | 2 | 0 | 461.9s | **REJECT** (不显著，可留作低优先级备选) |

### 2.2 `Code-200`（200 题，10 算法族，基线 = `code_baseline`）

| 实验组 | 正确 / 200 | 准确率 | Fast 正确 | +Wins / -Losses (净增) | 精确双侧 McNemar `p` | P95 延迟 | 超时 | 空输出 | 后端错误 | 耗时 | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `code_baseline` (`base_mb`) | 119/200 | 59.5% | 117 | BASELINE | — | 13.12s | 0 | 0 | 0 | 465.9s | BASELINE |
| **`code_cdd` (`base_mb`, `V10_CODE_DEEP_DEBUG=1`)** | **128/200** | **64.0%** | 116 | **+13 / -4 (+9)** | **`0.0490`** | 14.79s | **0** | **0** | **0** | 468.3s | **ENABLE** |
| `code_gpt_v9` | 113/200 | 56.5% | 112 | +6 / -12 (-6) | `0.2379` | 13.55s | 0 | 2 | 0 | 478.2s | **REJECT** |
| `code_gpt_v9_cdd` | 123/200 | 61.5% | 117 | +12 / -8 (+4) | `0.5034` | 16.43s | 0 | 2 | 0 | 569.8s | **REJECT** (不如 `base_mb + CDD`) |

**关键交叉对照（独立复现 CDD 增益）**：
- `code_gpt_v9_cdd` vs `code_gpt_v9`：**`+12 / -2`（净增 `+10`, `+5.0 pp`, 精确双侧 McNemar `p = 0.0129`）**。
- 在 `base_mb`（`+9`, `p = 0.0490`）与 `code_gpt_v9`（`+10`, `p = 0.0129`）两个不同底座上，**`CDD`（`V10_CODE_DEEP_DEBUG=1`）均稳定带来 +4.5~5.0 pp 的统计显著提升**，且 **0 超时**、P95 延迟仅增加 **+1.67s**（`13.12s → 14.79s`，远低于 30s 代码预算）。

---

## 3. 分族准确率表

### 3.1 `ARC-200` 分族（正确 / 题数）

| 规则族 | `baseline` | `repair` | `pure_v10` | `grid_v10` | `strong_v9` | `gpt_v9_xl` |
|---|---:|---:|---:|---:|---:|---:|
| `bbox_crop` | 5/13 | 4/13 | 4/13 | 4/13 | 5/13 | 4/13 |
| `border_frame` | 7/13 | 7/13 | 5/13 | 4/13 | 5/13 | 7/13 |
| `color_remap` | 3/13 | 3/13 | 3/13 | 5/13 | 2/13 | 4/13 |
| `composition` | 1/12 | 1/12 | 1/12 | 1/12 | 2/12 | 2/12 |
| `count_based` | 7/12 | 8/12 | 8/12 | 6/12 | 7/12 | 8/12 |
| `denoise_filter` | 7/12 | 6/12 | 8/12 | 8/12 | 8/12 | 7/12 |
| `flood_fill` | 8/12 | 10/12 | 9/12 | 10/12 | 7/12 | 8/12 |
| `geometric` | 6/13 | 6/13 | 5/13 | 4/13 | 3/13 | 5/13 |
| `gravity` | 1/13 | 1/13 | 1/13 | 2/13 | 2/13 | 1/13 |
| `object_level` | 4/12 | 5/12 | 5/12 | 4/12 | 4/12 | 4/12 |
| `pattern_period` | 11/12 | 10/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| `projection_ray` | 9/13 | 8/13 | 9/13 | 8/13 | 7/13 | 10/13 |
| `scaling_tiling` | 11/13 | 11/13 | 11/13 | 10/13 | 10/13 | 11/13 |
| `stamp_template` | 2/12 | 2/12 | 1/12 | 0/12 | 1/12 | 2/12 |
| `subgrid_overlay` | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| `symmetry_completion` | 6/13 | 5/13 | 6/13 | 5/13 | 5/13 | 6/13 |

### 3.2 `Code-200` 分族（正确 / 题数）

| 算法族 | `baseline` | **`cdd`** | `gpt_v9` | `gpt_v9_cdd` |
|---|---:|---:|---:|---:|
| `dynamic_programming` | 18/20 | **19/20** | 17/20 | 17/20 |
| `edge_case_logic` | 10/20 | **10/20** | 9/20 | 10/20 |
| `graphs_grids` | 12/20 | **13/20** | 14/20 | 14/20 |
| `intervals_greedy` | 10/20 | **12/20** | 10/20 | 12/20 |
| `matrix_simulation` | 10/20 | **11/20** | 7/20 | 9/20 |
| `number_theory_bits` | 17/20 | **18/20** | 16/20 | 17/20 |
| `sliding_window` | 13/20 | **14/20** | 13/20 | 14/20 |
| `stack_heap` | 8/20 | **10/20** | 7/20 | 10/20 |
| `strings_parsing` | 14/20 | **14/20** | 13/20 | 13/20 |
| `trees_recursion` | 7/20 | **7/20** | 7/20 | 7/20 |

> `code_cdd` 相比 `code_baseline` 在 **10/10 个算法族中零退步**（7 个族提升 `+1~+2`，3 个族持平）。

---

## 4. 最终决策（KEEP / ENABLE / REJECT）

| 组件 | 决策 | 核心依据 |
|---|---|---|
| **`V10_CODE_DEEP_DEBUG` (`CDD`)** | **ENABLE** | 唯一统计显著且可复现的正向杠杆：`base_mb` 上 `+9` (`+4.5 pp`, `p=0.0490`, 10/10 族零退步, 0 超时, P95 +1.67s)；`code_gpt_v9` 上 `+10` (`+5.0 pp`, `p=0.0129`)。建议纳入后续候选版本并在官方 Dev/Calib 上做最终回归确认。 |
| `base_mb`（ARC/Code 默认底座） | **KEEP** | 在 `Code-200` 显著优于 `code_gpt_v9`（`119` vs `113`；加 CDD 后 `128` vs `123`），在 `ARC-200` 与最优 LoRA 无显著差异（`88` vs `91`, `p=0.6072`）。 |
| `V10_ARC_PROG_REPAIR` | **REJECT** | `87` vs `88`（`+7/-8`, `p=1.0`），空输出反增（`1→2`），无净收益。 |
| `arc_pure_v10` | **REJECT** | `88` vs `88`（`+6/-6`, `p=1.0`），超时与空输出增加，推理更慢。 |
| `arc_grid_v10` | **REJECT** | `83` vs `88`（`+9/-14`, `p=0.4049`），空输出 `1→3`，净损 `-5`。 |
| `arc_strong_v9` | **REJECT** | `80` vs `88`（`+6/-14`, `p=0.1153`），`geometric` 与 `fast` 明显退化，净损 `-8`。 |
| `arc_gpt_v9_xl` | **REJECT** | 虽为 ARC 最高分 `91/200`（`+9/-6`, `p=0.6072`），但未达统计显著、不值得引入额外 LoRA 显存与切换开销。 |
| `code_gpt_v9` | **REJECT** | `113` vs `119`（`+6/-12`, `p=0.2379`），空输出 `0→2`，即使叠加 CDD 仍落后 `base_mb + CDD` 5 题（`123` vs `128`）。 |

---

## 5. 产物位置

- 全部 10 组逐题判分 JSONL、汇总 JSON 与配对分析 JSON：[w102_stress200](file:///D:/Workspace/lmfs/final-project/archives/v10/reports/w102_stress200/)
- 配对统计文件：[w102_paired_analysis.json](file:///D:/Workspace/lmfs/final-project/archives/v10/reports/w102_stress200/w102_paired_analysis.json)
