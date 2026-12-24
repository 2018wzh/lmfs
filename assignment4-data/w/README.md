# Assignment 4 正式方案 w

[正式训练记录](https://swanlab.cn/@2018wzh/assignment4-data/runs/uk1y9xul/chart) · [结果与文件指纹](result.json)

采用小写 `w`。从随机初始化训练 50,000 步，用时 5 小时 37 秒。最后一次验证 Loss 为 3.397239208，最后 8 次均值为 **3.430716306**。正式语料共 3,586,200,384 个 GPT-2 token，训练抽样量为 3,276,800,000 个 token。

## 筛选和增采样

1. 从指定的 1,996 个 WET 分片得到的 V4 缓存出发。两个 ModernBERT 质量模型都通过的文档才参与筛选。大部分使用 C4 清洗版。教程、讨论、评论和叙事文本在严格清洗后保留率低于 48%、质量分位均值高于 0.55 时保留轻清洗版。
2. 对候选去重并按文体计算偏好分位，再应用验证集重合排除掩码。用 Paloma 正例和随机筛选的网页负例训练一元及二元 token 特征分类器。每类 14,044 篇。Paloma 用于筛选和评估，预训练正文取自课程 WET。
3. Qwen 对 12,000 对样本分别按正序和逆序判断。保留翻转后偏好一致的 9,195 对，从 ModernBERT 嵌入差值拟合排序头。1,098 对有明确偏好的留出样本上一致率为 86.34%。
4. 每组按分类器分位加 0.01 倍 Gumbel 噪声选约 7,500 万 token，再按 68% 分类器分位和 32% 综合偏好选其中约 1,500 万 token 额外采样一次。综合偏好含 60% 新排序头分位和 40% 原质量、排序与保留率综合分。
5. 原打包流程检查文档哈希和连续 32 token 的重合，跨组去掉 75,316 条重复记录。最终 4,591,113 条记录中有 520,438 条是同一来源的计划内增采样。

## 提交文件

在课程训练服务器上，以下路径均相对于本组目录 `/data/lmfs2026/$(whoami)`。

| 内容 | 路径 |
|---|---|
| 正式语料与清单 | `data/train-smax-w.bin`、`data/train-smax-w.json` |
| 模型与检查点 | `outputs/model.pt`、`outputs/latest.pt` |
| 配置与验证结果 | `outputs/model_config.json`、`outputs/training_config.json`、`outputs/validation_results.json` |
| 训练日志与核验记录 | `outputs/formal-w.log`、`outputs/audit-w.json` |

L40 的中间数据已清理。下方复跑命令直接读取正式语料。若要从筛选阶段重新生成语料，需先恢复 V4 评分、标注、清洗视图和重合掩码，供 [权重拟合](fit_scores.py)、[选文](select_w.py) 和 [打包](pack.py) 脚本使用。

在仓库的 `assignment4-data` 目录下执行以下命令。

## 核对正式文件

```bash
export GROUP_DIR=/data/lmfs2026/$(whoami)
python w/verify.py --train-bin "$GROUP_DIR/data/train-smax-w.bin" --outputs "$GROUP_DIR/outputs"
```

仅运行 `python w/verify.py` 可在本地检查课程源码指纹和计分结果。完整检查还核对语料、模型和全部 25 个验证点。

## 独立复跑

使用本组分配的两张卡和已登录的 SwanLab 账号。每次使用新的输出目录，保留原始正式记录。

```bash
export GROUP_DIR=/data/lmfs2026/$(whoami)
export CUDA_VISIBLE_DEVICES=4,5
export PYTHONPATH="$PWD"
run_dir=$(mktemp -d "$GROUP_DIR/outputs-w-XXXXXXXX")
uv run --with swanlab==0.10.7 torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --train-bin "$GROUP_DIR/data/train-smax-w.bin" \
  --valid-bin /data/lmfs2026/paloma/paloma_c4_100_domain.bin \
  --model-output "$run_dir" --experiment-name "$(whoami)" --logger-backend swanlab
```
