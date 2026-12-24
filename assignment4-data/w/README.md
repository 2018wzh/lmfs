# Assignment 4 正式方案 w

[正式训练记录](https://swanlab.cn/@2018wzh/assignment4-data/runs/uk1y9xul/chart) · [结果与文件指纹](result.json)

采用小写 `w`。从随机初始化训练 50,000 步，用时 5 小时 37 秒。最后一次验证 Loss 为 3.397239208，最后 8 次均值为 **3.430716306**。正式语料共 3,586,200,384 个 GPT-2 token，训练抽样量为 3,276,800,000 个 token。

## 筛选和增采样

1. 从指定的 1,996 个 WET 分片得到的 V4 缓存出发。两个 ModernBERT 质量模型都通过的文档才参与筛选。大部分使用 C4 清洗版。教程、讨论、评论和叙事文本在严格清洗后保留率低于 48%、质量分位均值高于 0.55 时保留轻清洗版。
2. 对候选去重并按文体计算偏好分位，再应用验证集重合排除掩码。用 Paloma 正例和随机筛选的网页负例训练一元及二元 token 特征分类器。每类 14,044 篇。Paloma 用于筛选和评估，预训练正文取自课程 WET。
3. Qwen 对 12,000 对样本分别按正序和逆序判断。保留翻转后偏好一致的 9,195 对，从 ModernBERT 嵌入差值拟合排序头。1,098 对有明确偏好的留出样本上一致率为 86.34%。
4. 每组按分类器分位加 0.01 倍 Gumbel 噪声选约 7,500 万 token，再按 68% 分类器分位和 32% 综合偏好选其中约 1,500 万 token 额外采样一次。综合偏好含 60% 新排序头分位和 40% 原质量、排序与保留率综合分。
5. 原打包流程检查文档哈希和连续 32 token 的重合，跨组去掉 75,316 条重复记录。最终 4,591,113 条记录中有 520,438 条是同一来源的计划内增采样。

## 复现边界

从保留的评分与清洗缓存重建。运行环境为 Linux、Python 3.11+、NumPy 2.4.6、SciPy 1.17.1。数据、向量、标注和模型保存在服务器上。下列命令均在 `assignment4-data` 下执行。

L40 上的 `CACHE` 指向 `/sata/public/zhw/lmfs-a4-v4/a4-trials-1223`。它的父目录包含 `bins39`、`final-all`、`final-new`、`rank100full` 和 `score400full`。缓存中保留了文档视图 `views`、重合掩码 `odds-*.npz`、分类器输出 `linear-*.npy` 和 `teacher.npy`。

```bash
export CACHE=/sata/public/zhw/lmfs-a4-v4/a4-trials-1223
export OPENBLAS_NUM_THREADS=1
# 只读核对已保存的 40 组分片及最终 SHA-256
python w/pack.py "$CACHE"
# 从冻结评分重新选文并打包到新目录
work=$(mktemp -d)
python w/select_w.py "$CACHE" "$work"
python w/pack.py "$work" --output "$work/train-smax-w.bin"
```

可选的权重复核使用以下命令。分类器在已有 Paloma 的机器上运行，提供缓存中的 `set0/U.bin` 作为负例。重新拟合的权重用于对照，选文脚本直接读取原先冻结的分类器输出。

```bash
python w/fit_scores.py --output teacher-check.npy teacher "$CACHE/pairs"
python w/fit_scores.py --output linear-check.npy domain "$PALOMA" "$NEGATIVE_BIN"
```

## 核对正式文件

```bash
export GROUP_DIR=/data/lmfs2026/$(whoami)
python w/verify.py --train-bin "$GROUP_DIR/data/train-smax-w.bin" --outputs "$GROUP_DIR/outputs-smax-w"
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
