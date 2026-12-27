# LMFS 2026 Final Project — Codex 交接文档（截至 2026-12-23 20:41 +08:00）

> **2026-12-25 交接更新**　当前主版已于 11:49:30 冻结，见 [V7 封版](V7_FINAL.md)、[V8 接手说明](V8_HANDOFF.md) 和 [逐题复盘](LMFS_V8_REVIEW.html)。以下为 12 月 23 日的历史记录。

> **一句话现状**：**Gen-2（`champion_v3_gen2/`）已完成全流程验收与纯 CPU 封板（`manifest.sha256` `25/25 OK`）**，Gen-1 保底（`champion_v25_final/`）原封不动（`19/19 OK`）。同时 **RTX3090x2 上常驻 `Qwen4-35B-A3B Q4` 已成功开启原生多模态（Dev 28 实测 `117.86 / 160`）**，并已采集落盘 **`2,809` 条零泄漏 V4 增量数据（`datasets/v4_raw/`，`bank52_leakage_hits == 0`）**，可直接推进 **Blind 16 双盲验收** 或 **W10-V4 冲顶迭代**。

---

## 1. 当前封板与合规硬边界（必须严格遵守）

1. **赛制红线**：严格 **Zero-RAG**、**单合并 BF16 权重**（`Qwen3.5-4B-Base` 底座，0 残余 LoRA），运行时无离线图库/词典/RAG/在线权重更新。
2. **不可变封板目录（禁止写入或修改）**：
   - Gen-1 保底：`target5090:/data/lmfs2026/wzhgjz/final_project/champion_v25_final/` — **`19/19 SHA256 OK`**
   - Gen-2 当前冠军：`target5090:/data/lmfs2026/wzhgjz/final_project/champion_v3_gen2/` — **`25/25 SHA256 OK`**
3. **评测与防泄漏红线**：
   - **禁止**读取/打印 `Locked Holdout 12` 错题明细，**禁止**在 `Calib 12` 上重拟合 `T*`（沿用固定 **`T* = 2.394996992501495`**）。
   - 所有新建训练数据必须通过全部 52 套题库（832 题）归一化哈希与答案黑名单校验，确保 **`bank52_leakage_hits == 0`**。
   - **任何修改后交付前**需跑 `contracts / harness / serving` 对齐验证与 `sha256sum -c manifest.sha256`。

---

## 2. 服务器资源与关键踩坑提示

> 所有 SSH/传输均建议通过 `~/.agents/skills/ssh-skill/scripts/{ssh_execute,ssh_upload,ssh_download}.py` 调用（Windows 下上传/下载可加 `MSYS_NO_PATHCONV=1`），复杂逻辑写 `.py`/`.sh` 上传执行，避免多层引号转义。

### A. `target5090`（训练 / vLLM 评测 / 封板主节点）
- **空闲状态**：`wzhgjz` 的 Assignment-4 任务（`PID 2702895`）已于 ~20:05 正常结束；当前 **GPU 4 & GPU 5 均空闲（`2 MiB, 0%`）**。**请勿触碰 GPUs 0–3、6–7**（共享节点）。
- **网络限制**：`lmfs-w5-jump` 跳板机严重限速（**~60–85 KB/s** 且大文件易断流）；`target5090` 外网出站也限速（~1.2 KB/s）。因此**权重永远留在 `target5090` 本地**；上传 V4 图片建议传 `v4_math_specs.json` + `v4_picture_specs.json` + 渲染脚本在 `target5090` 本地确定性重绘（或分小包传 6.86 MB / 6.50 MB `.tar.gz`，按 80 KB/s 约需 ~3 分钟总计）。
- **DDP 训练踩坑**：**务必**使用 `.venv-train-fla/bin/python -m torch.distributed.run` 启动（直接 `source activate && torchrun` 会误落到 `.venv/bin/torchrun`，导致退化为慢速路径 `6.85 s/step`，正确 FLA 路径为 `24/24 FLA`, **`2.42 s/step`**）。
- **关键远端路径**：
  - Gen-2 封板：`/data/lmfs2026/wzhgjz/final_project/champion_v3_gen2/`
  - Gen-2 权重：`/data/lmfs2026/wzhgjz/final_project/runs/w9_v3_incremental_lr2e5/merged_ep1_s080/`
  - Gen-1 封板：`/data/lmfs2026/wzhgjz/final_project/champion_v25_final/`
  - 工作仓库：`/data/lmfs2026/wzhgjz/final_project/lmfs-champ-w9/`
  - 题库目录：`/data/lmfs2026/wzhgjz/final_project/benchmark/banks/`
  - 历史数据集：`/data/lmfs2026/wzhgjz/final_project/datasets/{w8_v25_full,v3_raw,w9_v3}/`
  - 底座权重：`/data/lmfs2026/base-models/Qwen3.5-4B-Base`

### B. `RTX3090x2`（`qwen4-35b-a3b` Q4 原生多模态强师节点）
- **连接**：优先直连别名 `RTX3090x2`（校园网）；不可达时 fallback `RTX3090x2-via-n100`。
- **服务状态**：Docker 容器 `qengine`，镜像 **`qengine-vision:1.7.4`**（基于原 `ghcr.io/bpx03/qengine:1.7.4` 补装 `torch 2.11.0+cu128`, `safetensors 0.8.0`, `pillow 13.0.0`, 保留 `numpy 2.3.5`），端点 `http://127.0.0.1:18080/v1`，网络 `lw-permanent`，`"input_modalities": ["text", "image"]`，`kv_pool_tokens: 1604608`，双 3090 空闲 `0%`。
- **关键踩坑**：
  1. **视觉请求必须 `MAX_WORKERS=1`**：`QE_VISION_ONDEMAND=1` 借还显存在并发 2 时会争抢（单并发 `872 ms` vs 并发 2 `16,015 ms`）。纯文本请求可用 `MAX_WORKERS=4`。
  2. **ARC 逆向合成必须 `enable_thinking=False`**：实测 12 题 pilot 中 `False` 达 `70.59% / 84.36 rows/min`，`True` 仅 `3.85% / 1.29 rows/min`（大量 `JSONDecodeError` 截断）。
  3. **若需重建 `qengine` 容器**：必须保留 `-e LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64`（否则容器内 `cuda-13.1/compat/libcuda.so.590.48.01` 会覆盖宿主机 `580.196.07` 触发 CUDA Error 804）和 `--network lw-permanent`。
  4. **中文字体**：`/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc` 可用；系统 Python 无 `PIL`，需新建临时 venv（如 `python3 -m venv /tmp/v4_factory_venv`）。

### C. `L40-via-wzh110`（备用评测机，当前空闲）
- GPUs 0（46 GB）与 1（49 GB）空闲，`/sata/public/zhw/lmfs-champ-v3/` 已搭好匹配 `.venv-vllm`（Python `3.12.14`, `vllm 0.35.0`, `transformers 5.25.1`）、代码与 Dev 28 题库（但因跳板机限速未同步 `model.safetensors`）。

---

## 3. 核心成绩总表（Dev 28，7 科满分 `160` + Object 20Q）

| 阶段 / 模型 | Dev 28 总分 (`/160`) | `arc` (20) | `poem` (20) | `riddle` (20) | `code` (30) | `math` (20) | `picture` (20) | `cast` (30) | Object 20Q (192局对称) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3.5-4B-Base` | `48.75` | — | — | — | — | — | — | — | — |
| `W6 V1 s=0.60` | `76.25` | — | — | — | — | — | — | — | — |
| **Gen-1 `champion_v25_final`** | `77.14` *(W9-I: `78.93`)* | `14` *(4s:`17`)* | — | — | `40` *(D3:`41`)* | `27` *(E3:`32`)* | — | — | EF `13.54% W / -1.042` *(AEF `+0.781`)* |
| **Gen-2 `champion_v3_gen2` (`s080`)** | **`84.46`** *(零求助叠满 **`~87.68`**)* | `14` *(4s:**`17`**)* | **`44`** | `26` | `45` *(CodeT:**`49`**)* | `28` *(E3 K4+H:**`32`**)* | `24` | `22` *(full:`33`)* | **AEF `30.21% W / +2.083`** |
| **`Qwen4-35B-A3B Q4` 强师 Clean** | **`117.86`** *(Strict `95.71`)* | **`28`** | `37` | **`30`** | **`49`** | **`53`** | **`53`** | **`37`** *(full:`50`)* | *(已用于造 3,000 条 W9-H1b)* |

> **关键发现**：`Qwen4-35B-A3B Q4` 在 **`picture` (`+29` 题 / `+10.36` 分)**、**`math` (`+25` 题 / `+8.93` 分)**、**`cast` (`+15` 题 / `+8.04` 分；整图 `50/56`)**、**`arc` (`+14` 救回 / `3` 退 / `+3.93` 分)** 上具备压倒性教师优势；**`poem` 上 V3 反超 `+7` 题，绝对不要用 35B Q4 蒸馏 `poem`**；`code` 上与 `CodeT-k6` 打平（`49/56` vs `49/56`，`5` 救/`5` 退）。
> - `arc` vs V3 4s 逐题交并：`both_right=14, v3_wrong_35b_right=14, v3_right_35b_wrong=3, both_wrong=25`。
> - `code` vs V3 CodeT-k6 逐题交并：`both_right=44, v3_wrong_35b_right=5, v3_right_35b_wrong=5, both_wrong=2`。

---

## 4. Gen-2 `champion_v3_gen2/` 封板明细与已知局限

### 核心指纹
- `model` symlink → `../runs/w9_v3_incremental_lr2e5/merged_ep1_s080`
- `model.safetensors` SHA256：`75488277eca1221350439ef588647e12b62850965e15fb22bf3c19f23b0fbef1`
- `w9_v3/v3_train.jsonl` SHA256：`80332bfca679ba69e9c674a14f62a4d8b1683e9e90078d619c382beac7f8fcac`（`12,776` 行，`total_hits=0`）
- 校验状态：`champion_v3_gen2/manifest.sha256` **`25/25 OK`**；`champion_v25_final/manifest.sha256` **`19/19 OK`**；本地↔远端代码 `21/21` 字节级一致。

### 锁定生产参数（已写入 `launch.sh` 并 `bash -n` 校验）
- `--cast-temperature 2.394996992501495`（继承自 Gen-1 Calib 12，零重拟合）
- `--arc-search-budget-s 4.0` · `--arc-cpu-solver` (**ON**) · `--arc-feedback-repair` (**OFF**)
- `--code-codet` (**ON**，默认 `high_temp_k6=True`)
- `--cast-ensemble` (**ON**) · `--cast-use-pick` (**OFF**)
- `--object-policy adaptive_ef` (**ON**)
- `--smart-help` (**ON**) · `--help-if-free` (**ON**)
- `--math-multi-calc` (**ON** — H1 通过 R13 全部 4 项门禁！)
- `--submit-margin-ms 300`

### H1 & H3 验收实测
- **H1 `math_e3`（Dev 56）**：`fast=17` · `A(K1)=28` · `B(K1+H)=29 (38 helps)` · **`C(K4+H)=32 (23 helps, -15 helps, p50=737.0ms, p95=1307.92ms < 3000ms, errors=0)`**；`C_no_help=27 >= A-1=27`（4/4 PASS）。
- **H1 Cast Controls（Dev 56，零重拟合）**：`orig=22/56 (39.29%)` · `shuffle=25/56 (一致率 85.71%)` · `all_blank=6/56 (10.71% <= 0.25)` · `swapped=5/56 (8.93% <= 0.25)`；`T=1.0 → T*=2.395`：NLL `2.183 → 1.646`、Brier `0.848 → 0.704`、**ECE `0.340 → 0.119`**、HiConf(`>=0.8`) err **`42.3% → 12.5%`**。
- **H3 3 场官方 `pk.py` 联调（Dev `01/03/06`）**：`48/48` 题，`all_health_transitions_ok=True`，`0` 崩溃 / `0` 非法 / `0` 超时 / `0` 付费求助，对手抢答打断 `357` 次；免费求助仅在 `math` 触发 3 次（`0/1/2`，非 `math` 浪费 `0`）；实时命中 `code 6/6, poem 6/6, math 5/6, arc 4/6, riddle 4/6, picture 2/6`。
- **R13 已知局限（诚实保留在 `README.md`）**：
  1. V3 `Adaptive-EF` 20Q `inapp=6.45%`（微妙语义预设，正则无法覆盖，未打补丁）。
  2. `arc_g2` `timeouts=26` 是后台搜索预算上限，并非提交超时（`answer_ready` P95 `1496.5ms`）。
  3. `eval_v3_s080` 有 `final_empty=1, regressed=1`。
  4. `T*=2.394996992501495` 继承自 Gen-1 Calib 12（未在 V3 重拟合）。
  5. `rehearse_live_pk.py` 逐题 `helps` 遥测数组会从 index 0 重扫 `g.events` 造成展示重复，但实际 `g.used` 为 `0/1/2`（共 3 次，全在 `math`）。

---

## 5. 已证伪 / 淘汰方向（不要重复试错）

- **`[PICK]` 选格头**：Dev 504 配对态 `-36/504 (-7.14%)` → 永久关闭。
- **`ARC k=8` 与 `feedback_repair`**：零额外解出，增加延迟 → 关闭。
- **`Candidate-first` / `Self-IG-Lite` / `Competitive-Self-IG`**：576 局对称赛均被 `Entropy-first` 碾压（`-3.52` / `-3.39`）→ 退役。
- **从 `Qwen4-35B Q4` 蒸馏 `Poem`**：V3 (`44/56`) 反超 35B Q4 (`37/56`) `+7` 题 → 跳过。
- **题型路由专用网络**：协议 `state["kind"]` 已经明文给出题型（100% 准、0ms），不需要神经网络路由。
- **Token-level MoE-LoRA / 从零重写推理引擎**：12k 样本极易路由坍塌；混合架构（ViT + M-RoPE + Gated DeltaNet）重写引擎风险极高且易变慢。若想冲更高上限，优先考虑 V4 数据蒸馏或 vLLM 原生 `--enable-lora` 硬路由消融（需先确认赛方是否允许运行时多 adapter）。

---

## 6. 已就绪 V4 零泄漏数据资产（`lmfs-champ/datasets/v4_raw/`）

已使用 `RTX3090x2` `Qwen4-35B-A3B Q4`（`qengine-vision:1.7.4`）在 30.7 分钟内采集并完成 52 题库复审（**`bank52_leakage_hits == 0`**，共计 **`2,809` 条**）：

| 文件 | 条数 | 前缀分布 | 验证通过率 | 字节大小 | 关键备注 |
|---|---:|---|---|---:|---|
| `v4_arc_prog.jsonl` | **596** | `[PROGRAM]: 596` | `74.44%` (600/806 沙箱) | 1.09 MB | 12 规则族、596 唯一 AST 骨架（审计删 4 对撞车） |
| `v4_arc_grid.jsonl` | **296** | `[GRID]: 296` | 与 `[PROGRAM]` 成对 | 0.35 MB | 已删 4 对撞车 |
| `v4_riddle.jsonl` | **550** | `[RIDDLE]: 550` | `25.68%` (550/2142 盲审) | 0.19 MB | 成语物谜169 · 脑筋急转弯142 · 字谜134 · 歇后语105 |
| `v4_math_diagrams.jsonl` | **1,164** | `[MATH/CALC/CHOICE]` 各 `388` | `77.60%` (388/500 双验证) | 0.67 MB | `v4_math_images.tar.gz` **6.86 MB** + `v4_math_specs.json` |
| `v4_picture_rebus.jsonl` | **203** | `[PICTURE]: 203` (153原+50首字) | `59.53%` (153/257 盲解) | 0.09 MB | `v4_picture_images.tar.gz` **6.50 MB** + `v4_picture_specs.json` |

**薄弱题型清单（扩量时优先针对）**：
- `math` 偏弱 4 类：`triangle_angle (21.4%)`、`lines_angles (45.2%)`、`polyomino_grid (50.0%)`、`circle_angles (52.4%)`（其余 8 类均 `83.3%–100%`）。
- `picture` 总量仍偏少（203 条），`xiehouyu_panel (43.24%)` / `layout_typo_idiom (59.15%)` 还有很大扩量空间。
- `cast`（2-tile `37/56`, `cast_full` **`50/56`**）尚未造 V4 蒸馏数据，是极高价值的下一步方向（Privileged Teacher 整图软标签 / 特征对齐）。

---

## 7. 给 Codex 的推荐后续执行路线

### Track 1 · 真双盲验收（低风险，优先确认 Gen-2 晋级）
1. 在锁定好的 `champion_v25_final` vs `champion_v3_gen2` 上运行 **Blind 16 配对盲测**（严格按双盲协议执行，不看明细调参）。
2. 输出配对胜负、各科得分对比与最终交付确认。

### Track 2 · `W10-V4` 冲顶迭代（高回报，利用现有强师与空闲算力）
1. **（可选，在 `RTX3090x2` 上扩量 ~40–60 分钟）**：
   - 复用 `lmfs-champ/data_factory/` 现有脚本：
     - 将 `picture` 从 `203` 条扩至 `800–1,000` 条（`MAX_WORKERS=1`）；
     - 优化 `triangle_angle / lines_angles / polyomino_grid / circle_angles` 渲染清晰度后补 `300+` 张 `math` 图（`MAX_WORKERS=1`）；
     - 补 `600` 条 `arc_prog`（`enable_thinking=False`, `MAX_WORKERS=4`）；
     - **高杠杆**：用 `qwen4-35b-a3b` 的 **`cast_full` (50/56)** 对训练集中 `cast` 样本做整图教师软概率 `A–I` KL 蒸馏，或用 35B 对 `V3 s080` 做 20Q **On-Policy DAgger** 纠偏（压低 `inapp=6.45%`）。
2. **构建 `w10_v4` 混合训练集（`target5090` 纯 CPU）**：
   - 复用 `train/build_v3_dataset.py` 的 fail-closed 泄漏审计逻辑，将 `v4_raw` 新样本 + `w8_v25_full` / `v3_raw` 高质量 Replay（**务必保留 `poem_protect` 与 `poem` 1.5× weight！**）合成 `v4_train.jsonl`，严检 `total_hits == 0`。
   - 图片传输：直接上传 `v4_math_specs.json`、`v4_picture_specs.json` 与渲染脚本到 `target5090` 本地重绘（极小流量，核对 PNG SHA256），或分小包上传 `.tar.gz`。
3. **`target5090` GPU 4 & 5 双卡 DDP 增量微调**：
   - 从 `runs/w9_v3_incremental_lr2e5/checkpoint-epoch-000001`（或底座 + V3+V4 全量）启动，**务必** `.venv-train-fla/bin/python -m torch.distributed.run`，`LR=1.5e-5 ~ 2e-5`、`task_weights={"poem": 1.5}`，预计 ~30–40 分钟。
4. **BF16 Merge + 全套门禁验收**：
   - 扫 `s=0.65 / 0.80 / 0.90`（`argmax_rate=1.0`, `0` 残余 LoRA），依次跑 Dev 28 Integrated + `code_d3` + `arc_g2` + `math_e3` + Cast controls + 192 局对称 20Q + 3 场 `pk.py` 联调；**全面战胜 `champion_v3_gen2`（`84.46` / `~87.68` / `30.21% W`）后才封板 `champion_v4/`**。

---

## 8. 本地关键文件索引

- **本交接文档**：`d:\Workspace\lmfs\CODEX_HANDOFF.md`
- **Gen-2 封板镜像与验收报告**：`d:\Workspace\lmfs\lmfs-champ\reports\w9_v3_seal\`
  - `gen2_config.json`, `launch.sh`, `README.md`, `manifest.sha256`
  - `v3_s080_math_e3.json`, `v3_s080_cast_controls.json`, `v3_gen2_live_rehearsal_3matches.json`
  - `run_h1.sh`, `run_h1_cast_controls.py`, `seal_h4.sh`
- **Qwen4-35B-A3B Q4 全 7 科摸底报告**：`d:\Workspace\lmfs\lmfs-champ\reports\qwen4_35b_probe\`
  - `qwen4_35b_dev28_full7_summary.json`, `qwen4_35b_dev28_summary.json`
  - `qwen4_35b_dev28_text_preds.jsonl`, `qwen4_35b_dev28_graded_details.jsonl`
  - `qwen4_35b_dev28_vision_preds.jsonl`, `qwen4_35b_dev28_vision_graded_details.jsonl`
  - 脚本：`smoke_test.py`, `smoke_vision.py`, `build_prompts.py`, `build_vision_prompts.py`, `probe_qwen4_35b.py`, `probe_qwen4_35b_vision.py`, `grade_and_compare.py`, `grade_vision_and_merge.py`
- **V4 数据资产与审计**：`d:\Workspace\lmfs\lmfs-champ\datasets\v4_raw\`
  - `v4_harvest_audit.json`, `bank52_exclusion_hashes.json`
  - `v4_arc_prog.jsonl`, `v4_arc_grid.jsonl`, `v4_riddle.jsonl`, `v4_math_diagrams.jsonl`, `v4_picture_rebus.jsonl`
  - `v4_math_specs.json`, `v4_math_images.tar.gz`, `v4_picture_specs.json`, `v4_picture_images.tar.gz`, `images/v4/{math,picture}/`
  - `pilot_off_stats.json`, `pilot_on_stats.json`, `v4_arc_stats.json`, `v4_riddle_stats.json`, `v4_math_stats.json`, `v4_picture_stats.json`
- **数据工厂脚本**：`d:\Workspace\lmfs\lmfs-champ\data_factory\`
  - `common.py`, `build_bank52_hashes.py`, `synth_arc_reverse.py`, `synth_v4_arc.py`, `synth_v4_riddle.py`, `synth_v4_visual_math.py`, `synth_v4_picture_rebus.py`, `audit_v4_harvest.py`
- **核心协议与训练/评测脚本**：`d:\Workspace\lmfs\lmfs-champ\{contracts,serving,harness,eval,train}\`
- **历史方案参考**：`d:\Workspace\lmfs\FINAL_PROJECT_PLAN.md`、`d:\Workspace\lmfs\TEAMMATE_DATA_TASKS.md`、`d:\Workspace\lmfs\TEAMMATE_V2_TASKS.md`
