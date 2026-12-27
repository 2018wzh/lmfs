# Qwen4 九候选软标签小试

**仅用于本地课程研究，暂不扩量。** 共 33 张训练底图、33 个双格遮罩、66 行两序样本，仅来自同一作品。每张底图的两行共享像素和角色概率。候选顺序不同，计数以底图为单位。没有运行学生模型、教师模型或训练，也没有读入任何评测题。

现有 Qwen4 日志记录了首个输出位置的候选 logprob，没有逐层 hidden states。这里蒸馏的是教师在 A–I 上的条件分布。原始推理请求采用贪心解码，返回 top 20 中的 A–I 项。构造概率时固定 T=1，沿用完整九项的相对大小。没有拟合温度，也没有修改比赛时的角色温度。

## 数据和质量

使用 [素材记录](../../DATA_SOURCES.md) 所列 DOI 10.17632/fzrj2xc9rt.2。仅在本地保留两格可见的训练输入。禁止把图片、训练文件或人物表放进参赛包。构建器不联网、不上传。原始训练 PNG 和两种候选顺序与已存教师请求包逐一核对，源文件哈希写在 [构建器](build_softcast.py) 和 [清单](pilot/manifest.json) 中。

| 顺序 | 检查 | 保留数 |
|---|---|---:|
| 1 | 110 张来源图，每图两种首格，每种有 8 个第二格 | 1,760 |
| 2 | 同图相同可见格集合去重，反向重复 110 个，分布一致 | 1,650 |
| 3 | 两序均有完整九项，数值有限，空图对照完整 | 1,649 |
| 4 | 还原姓名顺序后，两序 logprob 唯一首选均为训练标签 | 263 |
| 5 | 两序实际输出也都选中训练标签 | 238 |
| 6 | 空图两序的首选与输出均未命中，真类概率在两序均高于对应空图 | 172 |
| 7 | 每底图保留一个遮罩，按固定散列排序，不挑最高分 | 33 |
| 8 | 每图两种候选顺序，分词边界检查和 `train_gate.Checks.admit` 均通过 | 66 行 |

每个遮罩各取 `123456789` 与 `974812635` 两序的 A–I 对数概率，在各自九项内归一化，映射回相同角色后取算术平均，再按当前训练行的菜单顺序写入 `meta.teacher.probs`。硬标签来自训练集来源标注。实际学生输入只有 `prompt` 和遮罩图，原始标签与教师证据只供监督或审计。筛选规则仅依赖训练侧的标签和空图对照。准入时由现有门禁读取固定排除指纹和清单哈希。

[逐条件履历](pilot/selection.csv) 记录来源 ID、首格视角、格子、两序日志行号和筛选结果。行号从 1 开始，视角 0 对应 `rollouts.jsonl`，视角 1 对应 `second_view.jsonl`。`eligible` 是同底图限额后未选中的 139 条，`selected` 是实际保留的 33 条。清单含输入与产物哈希、筛选计数、类别覆盖和分布摘要。每行另存教师证据的来源行号、九项总质量、真类概率、空图概率、熵和两序 JSD。

首格来源分别贡献 18 和 15 张图。入选行中九项概率质量最低 0.9967。按底图统计，平均真类概率为 0.792，空图为 0.103，平均熵 0.977 bit，双序 JSD 均值 0.070 bit。7 张的真类概率超过 0.95，可供迁移的其他候选信息很少。筛选本身要求教师命中，因此这些数值不能当作准确率或泛化证据。

**结论**　可以验证训练接口。10 个角色类别中，两个大类占 16/33，三个类各只有 1 张。全部样本来自单一作品，且只保留了教师答对的情况。现阶段不应扩大训练权重或宣称提分。要检验收益，需在独立、经许可的多作品训练素材中按作品和底图分组留出，比较同预算的硬标签与蒸馏，分别报告净改对、误改、换序一致率与空图表现。

## 本地复核

在本目录执行以下命令。默认重新计算并逐文件比对，检查全部掩码像素和软标签。使用当前项目中的 Pillow、tokenizers 和 CPU PyTorch。

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '1'
python -B build_softcast.py
python -B test_softcast.py -v
```

仅在新的工作副本里没有 `pilot` 目录时，用 `python -B build_softcast.py --build` 首次生成。命令拒绝覆盖已有目录。字节复现依赖兼容的 PNG 编码库和本地源文件。

- `pilot/train.jsonl` 的 SHA-256 为 `e0228fd0d4ba35c8619b939a1f00fbfaee9e69a854479c8a8f3d6f0e964effda`。
- `train.train_lora.load_rows` 包含图片的训练数据指纹为 `e301c34268951aae0c6b86a518973b46629582aaf31bc9dd5a84c628d75388b7`。

## 单卡接入示例

两组共用 [同一训练文件](pilot/train.jsonl)、顺序、遮罩、初始化、优化器和步数。使用已有 `prepare(..., use_choice=True, root=...)` 和 `logits_to_keep=positions`，每行只监督一个字母，无 EOS。普通加载器忽略教师元数据。软标签组需要显式调用 [selected_cast_loss](cast_loss.py)，本次未改动原训练脚本。

```python
from cast_loss import selected_cast_loss

# Inside the single-row training loop, only for the admitted softcast records.
alpha = 0.2  # exploratory setting. Use 0.0 for the hard control.
teacher = row["meta"]["teacher"]
loss = selected_cast_loss(
    output.logits, labels, positions, candidate, [teacher["probs"]], alpha=alpha
).mean() * float(args.task_weights.get(row["kind"], 1.0))
```

损失为 `(1−α) CE(真类, 学生) + α KL(教师 || 学生)`，两项只取九个候选。学生分数用 FP32 计算，教师分布不参与反传。α=0.2 是示范值，默认 α=0。测试验证与原硬标签逐行一致、数值与梯度、BF16、错位和异常输入拒绝。保留全局训练脚本原有的梯度累积和任务权重。
