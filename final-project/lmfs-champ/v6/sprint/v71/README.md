# LMFS V7.1 运行包

这一版本从 V7 MB 继续训练，加入 Qwen4 语言与视觉隐藏层关系蒸馏，以及动态推理、单次局部重读、ARC 公开示例约束和计算精度保护。它是第一轮的实验候选。旧版 MB 的正式回退地位保持不变。

## 用途与边界

- runtime 为实际练习的启动目录源码，默认共享档。服务器上的完整模型文件由 runtime/manifest.sha256 指定。本包没有权重、原始输入、模型输出全文、训练集、激活矩阵或教师服务凭据。不要把 teacher、verification 或 evidence 目录接进比赛推理。
- evidence 包含两组种子的[配对成绩](evidence/paired.json)、[触发统计](evidence/observations.json)、[训练与合并核验](evidence/train_summary.json)、[隐藏层指标](evidence/hidden_metrics.json)、[教师导出记录](evidence/export_summary.json)、[初次探针失败](evidence/initial_probe.json)、[复核探针](evidence/probe.json)、[练习记录](evidence/trace_summary.json)和[共享配置](evidence/shared_profile.json)。首次测试发送的未带答案前缀的合成请求出现空文本，复核保留了这项失败。正确的提示边界需以训练协议为准。
- training 中的 [DESIGN.md](training/DESIGN.md)说明离线关系监督与运行时策略。脚本依赖指定版本的教师服务镜像、原始训练输入和学生环境。训练特征不能带进考试进程。
- deployment 为尚未实际授权运行的 A800 适配器。原运行包仅识别验收时获准的 5090 卡号与 UUID。A800 真实共租尚待验证，不可按 5090 的时延推定。
- verification 内的脚本用于复核，依赖原项目目录。不可把 Dev 结果当作训练材料。两次重复评测不代表两套独立样本。

## 离线核验

解压后运行 `python -B validate_snapshot.py <原压缩包路径>`。加上完整 model 目录作为第二个参数时会逐文件复核权重。需要 Python 3.11 或以上，不能关闭断言。SHA256SUMS 核对包内文件，runtime/manifest.sha256 覆盖服务器的完整启动目录。

训练模型使用单套 BF16 权重，SHA‑256 为 `3064e7f22a0dbbb5a3beab3d0ca8a6f04f1f5c5cf36f5231a1a7f21b5fa77ca5`。本包仅用于课程内部复核，未向外部服务发布。
