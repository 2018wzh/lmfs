# LMFS Assignment 3：双卡 A100 得分导向实施方案 v4

版本日期：2026-12-01。基础：已提供的作业要求、已确定的双卡硬件、v3 原文件，以及本轮用户补充分析。原 v3 文件不覆盖。

**v4 的中心决策：先用低成本、易验证的结构与配方改动建立强竞速基线；同时把 TP/PP 的高精度 GEMM、完整计时与反向调度做扎实。SSM、PEER、Engram 等广义架构继续保留，但不再优先占用实现预算。**

本文件是完整的实施与实验规格，不是已经跑通的提交训练系统。本轮完成了公开来源核验、计算量复算和 27 项 CPU 数值/工具测试；没有访问评测服务器，没有运行 A100 内核、双卡 NCCL 或八小时训练，也没有修改 GitHub 仓库。

文中的 R01–R26 对应 `evidence_delta_v4.json`。公开论文效果、本文算术估算、本次 CPU 测试、尚需在目标机器完成的实验四者严格区分。旧版广义架构证据在 `inherited_v3/` 原样保留，不代表本轮全部重新核验。

---

## 运行整数精度实验

以下命令从仓库根目录运行。提交默认仍是 `ieee`；`--policy` 可以指定一种 GEMM，也可以按 `forward:dx:dw` 固定三种。`int8_slicing1` 至 `int8_slicing4` 依次保留 HH、HL、LH、LL；`ozaki2_7/9/10/12/13/16` 的后缀是整数幅值位数。整数策略可加 `@32`、`@64` 或 `@128`，让各个 K 分块独立量化，再以 FP32 累加分块结果。

```bash
python -m assignment3-distributed.benchmarks.gemm --device cpu --shape 17 129 48 --policy int8_slicing3:ieee:ozaki2_13@64
python -m assignment3-distributed.parallel.precision_search --backend nccl --shapes official --policies ieee,tf32x3,fp16_compensated,int8_slicing3,int8_slicing4,fp16_acc32:int8_slicing4:ozaki2_16 --run runs/precision-a100
```

搜索只启动一个父进程，自行派生两个 rank。每个候选导出一个独立提交文件；先检查多组随机输入、异常值和相消样本，`official` 还检查官方 NPZ。所有输出和权重梯度均按 `atol=rtol=1e-3` 检查，这是本地筛选标准。通过后才计时：每次 TP、PP 调用各取较慢 rank 的墙钟时间，再将两项的中位数相加。权重编码计入调用，PP 的 `W` 和 `W.T` 分别编码，仅在本次调用的微批次间复用。`search.json` 记录每个候选、失败原因和通过者的耗时。

训练另用 `train --projection-precision int8`（BF16 dW）或 `int8_dw`（INT8 dW）。两个开关只改变投影，不替换 Attention；与 `baseline` 比较时保持数据、训练时长和验证集一致。

测试及 `scripts/a100.sh` 使用包名 `a3`。在课程 Python 环境运行 `python -m pip install --no-deps -e ./assignment3-distributed` 后，可从仓库根目录执行 `python -m pytest assignment3-distributed/tests/test_precision_policy.py`。

## 1. 两条评分赛道与不可改变的边界

### 1.1 训练：15 分

- 正式资源仅两张分配的 A100-SXM4-80GB；所在主机的其他六卡不进入正式训练预算。
- 八小时墙钟预算；序列长度 4096；每次正式验证按规定使用 256 个序列，汇总标准 next-token NLL。
- 成绩取最后八次验证 loss 的平均值，不能替换成最优八次、曲线平滑值或辅助目标。
- W&B 与本地日志包含真实时间、训练/验证 loss、梯度范数、验证 shape、有效 token 数和配置。
- 训练架构开放；不能使用预训练权重、外部教师模型或未获准的数据来把额外计算带进正式成绩。

### 1.2 TP/PP：合计 10 分

- TP 的参考 Transformer Block、PP 的八层 GeLU MLP仍按官方 `base.py` 与模板实现，训练架构创新不改变这里的数学问题。
- 自行实现前向和反向；输入、输出、所有权重梯度与真实评测约定一致。
- 精度与效率使用同一数值策略和同一 shape 路由，不得检测测试模式后切换精度。
- 已知精度系数：通过 1e-3 为 1，通过 1e-2 为 0.7，通过 1e-1 为 0.4，否则 0.1。0.7 是损失 30%，不是“腰斩”。
- `1e-3` 究竟对应哪些 atol/rtol、所有张量如何汇总，必须读取真实评测器；不得自行把它解释成某个 allclose 参数组合。

### 1.3 从零实现口径

提交实现采用普通类/函数、叶子 Tensor、显式参数注册与共享关系、基础数学/索引/矩阵乘法、自写 `autograd.Function`、Triton/CUDA 及通信原语。为减少争议，不依赖 `nn.Module`、`nn.Parameter`、`nn.init`、`F.xxx`、现成优化器或第三方高层模型/内核包完成要求的组件。

基础 autograd 引擎与底层矩阵乘法作为允许的底座；不通过 `torch._C._nn`、`torch.ops.aten.linear` 等别名绕过现成算子限制。CPU 对照测试与正式提交目录分开。静态检查只能辅助，不能证明整个依赖树合规。

## 2. 相对 v3 的调整

| v3 的重点 | v4 的调整 |
|---|---|
| 广泛试验 CoLA、AttnRes、MoE、记忆和递归结构 | 先建立 Dense speedrun 基线，广义架构与更强基线比较 |
| Value Residual、U-Net、x0 注入覆盖不足 | 三个独立开关，优先验证 Value Residual，按激活占用决定其余 |
| FFN 与注意力形式相对固定 | 同宽/同计算 ReLU² 两条对照；局部/全局、GQA、文档隔离分开测试 |
| Muon、基础时程为主 | 增加 Polar Express、CWD、Cautious Update、尾部权重平均和 μP 的明确边界 |
| TF32x3 是主要高精度候选 | 增加带缩放的补偿 FP16 GEMM；保留 IEEE/TF32x3，不预定胜者 |
| 泛化 Zero Bubble 建议 | 改成有限单次调用的 F/B/W 调度，明确 ZB-H1 不等于零气泡 |
| 从宏观架构论证收益 | 每项有数学测试、完整步骤计时、同时间收敛和验收门槛 |

开发起点确定为：**先建立 TP/PP 的精度与计时基准，同时打通 DDP 短程闭环。** 单人实施时，先冻结参考模型契约并写 FP32 正确性测试，再完成可记录、可恢复、可验证的 DP2 基线；不先重写 SSM，也不先做完整 CUDA Graph。

## 3. 对补充分析的核验与修正

| 补充观点 | 采用方式 | 必须纠正的边界 |
|---|---|---|
| Value Residual、U-Net、x0 是低成本增强 | 提高优先级 | 原始 V 残差和独立 value embedding 不是同一实现；skip 增加激活寿命与梯度依赖，不是零显存 |
| ReLU² 能多训练 15%–25% tokens | 保留同宽/同计算实验 | 论文没有证明该范围适用于本机；同宽少一个投影，同时也减少容量；激活为零不自动省 dense GEMM |
| QK-Norm、softcap、全零初始化能消除 spike | 独立稳定性消融 | 不能保证消除 spike；全零 LM head 第一更新会阻断主 loss 对整个骨干的梯度 |
| 滑窗/GQA 只改一行 | 保留前向机制 | 必须修改反向范围、边界、共享 dK/dV 归约和数据布局；局部窗口必须逐元素判断对角/边缘块 |
| Canon 短卷积稳定提升 NLL，几乎免费 | Canon-inspired K4 分支 | 真实 Canon 插入点不同；额外 HBM 读写、启动与反向仍须测量，无本机稳定增益承诺 |
| 文档掩码白捡加速 | 有真实文档元数据时开启 | OWT 文本是否保留真实边界不能猜；不能随便按空行切分或改变评分 token 分母 |
| MTP 额外开销不到 5% | P1 独立实验 | 原论文两预测头的示例可到约 1.07×/1.05×，作者将该实现开销归因于 FSDP 重叠不充分；仍不能保证本实现低于5%或一定改善小模型 NLL [R09] |
| μP 几个 1/width 缩放即可零重调迁移 | 用作调参效率工具 | 参数类别、输出/输入、epsilon、衰减、深度与优化器都相关，不能跨模型家族自动迁移 [R10–R11] |
| Polar Express 3–4 步优于 5 步 | 作为迭代次数搜索 | 所核验论文 GPT-2 对照采用统一五次迭代；较少迭代效果需重新测 [R12] |
| Cautious Update 与 Cautious Weight Decay 是同一掩码 | 拆成两个开关 | 前者比较更新与梯度，后者比较更新与参数；对 Muon 也不能把 momentum 直接当最终方向 [R13–R14] |
| CCE 一次省数 GB 显存并减少同步 | 保留 exact CCE | 单张 BF16 logits 在示例下约 0.610 GiB；读写流量与峰值显存不同；固定全局 batch 时 DDP 同步次数未必减少 |
| 整步 Graph 消除所有启动开销 | 分阶段捕获 | 主要减少 CPU 提交，不消除 GPU 工作；静态 Tensor 实现仍有地址、状态、RNG、collective 约束 |
| 三次 FP16 乘法保证 1e-6、104 TFLOPS | 提高研究优先级，不写保证 | 输入拆分、下溢、相消、累加舍入均重要。相关 A100 论文实际报告 51 TFLOPS 的 FP16 路径 [R21] |
| GeLU 必须用 PyTorch 默认 erf | 服从真实 base.py | 默认形式不是证据；参考是 tanh 时必须匹配 tanh，参考是 erf 时才使用 erf |
| ZB-H1 能让双卡气泡近零 | 输入梯度优先是主力 | 原论文 ZB-H1 仍有气泡；有限调用必须计 fill/drain 和全部延迟 dW [R24] |

上述修正不降低这些技术的研究价值，而是避免把理论优势写成尚未获得的成绩。

## 4. 重新排序：单位工程量的预期价值

排序是开发投资次序，不是把异质论文倍率放在一起比大小。

| 层级 | 训练项目 | TP/PP 项目 | 放行依据 |
|---|---|---|---|
| P0 正确基线 | 自写 Causal FA、数据/验证/恢复、DP2、融合基础算子 | 真实参考契约、手动 FP32 反向、完整计时 | 数学/梯度/因果/通信无误 |
| P0 低成本质量 | Value Residual；QK RMSNorm、输出 softcap 各自消融 | IEEE/TF32x3 的逐张量精度报告 | 标准 NLL 或精度系数达标 |
| P0 计算结构 | ReLU² 同宽/同预算；3:1 局部/全局；GQA8/4 | 带缩放补偿 FP16；dX/dW 重叠；有限 PP B/W | 端到端速度而非名义算力 |
| P0 训练配方 | 优化 batch、LR 与 tail cooldown，保持固定验证 | 微批次 1/2/4/8/16、row chunks 1/2/4 | 同一协议 A/B |
| P1 加强 | x0/U-Net、Canon-inspired、MTP、EMA/LAWA、CWD、Polar、μP | GeLU/布局融合，保守的精度分层，CUDA Graph | 扣除所有新增成本后的优势 |
| P1 条件系统 | exact CCE、图捕获、状态分片/选择性重计算 | 更深的 GEMM/通信融合 | 确认实际瓶颈 |
| P2 研究储备 | CoLA、AttnRes、MoE、nGPT、Looped-MoE、Engram、PEER、SSM/DeltaNet | 自定义 NVLink collective | 必须击败已增强的基础方案 |

Value Residual 最终 ACL 版本报告以 16.11% 更少参数、20.3% 更少训练数据达到相同验证 loss；这是论文设置的结果，不是本机同幅度收益 [R01]。modded-nanogpt 历史配方证明多个轻量机制能在竞速工程中组合，但混合纪录不是逐项因果消融 [R02–R03]。

## 5. 硬件、软件和基准环境

沿用确定硬件：两张 A100-SXM4-80GB、NV12 互联，现有驱动 535.54.03。只操作获准设备；存在调度器时不覆盖其设备映射。初始化时输出逻辑 rank、GPU UUID、Bus ID、NUMA 和 CPU 亲和性。

冻结 Python/PyTorch/CUDA Runtime/Triton/NCCL/编译器。`nvidia-smi` CUDA12.2 不等于实际 wheel 的 runtime。不能直接搬当前 H100 speedrun 的 FA3、FP8、CUDA13 依赖，也不能未经授权升级主机驱动。

目标机预检依次覆盖：基础矩阵乘法、BF16、IEEE FP32、TF32x3、补偿 FP16 的打包/计算/写回、自编 FA 前后向、双进程 AllReduce/ReduceScatter/AllGather/P2P、局部 graph、包含通信的 graph。每项独立记录成功、失败及回退路径。

NCCL 默认自动调度；先测真实消息大小，不依据 600 GB/s 双向标称值预报训练性能。通信与计算并行可能竞争 SM、HBM 和队列；没有完整步骤改善就不保留强制环境参数。仅在正式评测协议允许的范围内进行预热、编译和离线调优；运行内产生的编译/打包/转换不得从计时中消失。

## 6. 控制模型与增量配置

### 6.1 B0：稳定控制组

- 24 层，hidden=1024，Q heads=KV heads=16，head_dim=64。
- SwiGLU，d_ff=2816，RMSNorm、既有 RoPE 定义，完整 causal Attention。
- 输入与输出权重独立，既有非零初始化，先不加额外 skip、softcap、卷积和 MTP。
- 实际 tokenizer/词表不变，4096 长度；BF16 计算，FP32 主权重/梯度累加/优化器状态。
- DP2；每卡 microbatch=2，累积=4，全局 65536 tokens/update 为起点。
- 基础自写 AdamW，后续自写 Muon 是独立比较；不要提前切换所有优化器参数。

B0 名称沿用 D329，但词表变化会改变参数量。控制组必须保持原有初始化和运算语义，随后逐项改变。

### 6.2 不直接启用一个“全开超级配置”

第一轮独立实验为 V1、QK、CAP、RFAST、RMATCH、LOCAL1024、GQA8/4。x0、U-Net、zero/small init 也单独比较。确认两三项分别有效后，才测试组合；组合后的最优 LR 可能变化。

可重点关注的组合候选是：

`Value Residual + ReLU² + QK RMSNorm + 输出 softcap + 3:1 local/global + GQA`。

但它只是待测组合，不是最终默认。若局部窗口或 GQA 明显恶化 NLL，先回退该项，而不是用更激进 LR 掩盖退化。

更小/更大尺寸仍保留 D157、D581、D937，先挑两个有潜力的尺寸。相同物理微批次与相同统计 batch 是两种不同对照，应明确标记。

## 7. 低成本信息流增强

### 7.1 First-layer Value Residual

保存第一层投影值 `V1`，在后续层使用：

`Vmix_l = (1-lambda_l)*Vl + lambda_l*V1`。

第一版采用受约束的可学习混合，lambda 初值如 0.1；随后可测试 0.5 等配置。lambda 是提出的实验值，不是宣称论文唯一配方。

- `V1` 不 detach；多层分支的梯度全部返回第一层 V 投影。
- GQA 时 `V1` 与本层 KV 头数/维度必须一致，不能直接用 Q-head 布局混合。
- 只改变 V 的来源，不必改 Attention 的数学接口；应尽量融合线性组合写入，避免每层多次全张量复制。
- DDP 中第一层 V 参数梯度更晚就绪，分桶时不要让它阻塞大量已就绪参数。
- 原始 V 残差与额外可学习 value embedding 分开；后者增加词表相关参数、优化器状态与数据路径。

### 7.2 x0 注入与 U-Net skip

x0 注入采用声明清楚的 `h <- a_l*h + b_l*x0`，先以 a=1、b=0 初始化并独立比较。不能与残差前后 norm 重排一起改变，以免无法归因。

U-Net skip 固定浅/深层配对，`h_deep <- h_deep + alpha*h_shallow`，记录实际保存的 `[B,S,D]` 张量数量。alpha=0 提供基线等价的初值，但其后梯度与激活生命周期仍然存在。所有 skip 分支都进入主模型梯度，没有只在训练或只在评分启用的例外。

## 8. ReLU²、QK-Norm、softcap 与初始化

### 8.1 ReLU² 的两种公平比较

`relu2(z) = max(z,0)^2`；导数为 `2*max(z,0)`。

- 同宽比较：SwiGLU 的三个矩阵改为 ReLU² 的两个矩阵，2816 保持不变。FFN 主乘法减少约三分之一，参数容量也减少。
- 同 FFN 矩阵计算预算比较：`f_relu2 = 1.5*f_swiglu`，因此 2816 对应 4224。
- 4096 宽度作为接近等预算、布局便利的独立候选，不能同时称为完全参数匹配。

ReLU² 出现零值不会自动使普通 dense GEMM 跳过运算。第一版只融合激活及导数，不实现复杂动态稀疏 GEMM。

### 8.2 QK RMSNorm

在每个 head 的最后一维使用自写 RMSNorm，明确 epsilon、是否带尺度、与 RoPE 的顺序。初轮固定“投影 → headwise RMSNorm → RoPE → scaled attention”，与 control 只有该项不同。

RMSNorm 的 dtype、learned scale 和原 Attention 的 1/sqrt(head_dim) 必须一致记录。它改变模型而非等价重排；不能声称提高学习率就一定更好。记录 q/k RMS、attention score 分位数、grad_norm 与溢出情况，避免仅靠验证 loss 判断稳定性。

### 8.3 最终 logits softcap

测试 `z_cap = c*tanh(z/c)`，初值候选 c=30。它与 Gemma 的 Attention score cap 是不同开关 [R06]。训练和验证都使用同一主头变换。

CE 的 target logit 与所有 log-sum-exp 项均使用 capped logits。反向链式因子 `1-tanh(z/c)^2` 不能漏掉；分块 CCE 中也要一致实现。不要只截断目标项、仅验证时截断或通过 clamp 代替 tanh。

### 8.4 零初始化：必须隔离测试

全零输出矩阵并非无条件最佳。若 LM head W=0，则第一步 `dH=dLogits@W=0`，主 next-token loss 对整个上游骨干不给梯度；若某个残差支路的输出矩阵为零，则其更早投影的梯度也被暂时阻断。

保留以下独立配置：非零控制；仅残差输出零初始化；残差输出小非零；独立 LM head 零初始化。观察前若干步各层梯度和更新范数。输入输出若共享权重，不能把 LM head 清零而同时毁掉非零 embedding。

历史 speedrun 的零初始化说明它可以有用，不证明必须全零；后续公开纪录也尝试非零 Attention 初始化 [R03]。

## 9. Local/Global、GQA 与文档边界

### 9.1 窗口定义与数学预算

定义窗口 W 包括当前 token：仅允许 `0 <= q-k < W`。全局层使用完整因果下三角。第一版层模式为 `[local, local, local, global]`，先 W=1024，再 W=512。

长度 S 的有效 QK 对数：

`A_global = S(S+1)/2`

`A_local = S*W - W(W-1)/2`，其中 W<=S。

S=4096 时，3:1 混合的注意力对数相对全局：

| W | 局部层单独的对数比例 | 3:1 混合对数比例 | 注意力对数减少 |
|---:|---:|---:|---:|
| 1024 | 43.75% | 57.81% | 42.19% |
| 512 | 23.43% | 42.58% | 57.42% |

这些是注意力 QK/AV 部分的算术，不是全模型 tokens/s。4096 输入没有改变，但局部层可访问的直接上下文改变了，必须比较质量。

### 9.2 正确的分块前后向

仅设置 KV 循环起点不够。Query 块内不同行有不同窗口起点；块开始/结束需要正确对齐，并对部分块应用精确 causal+window 判断。未来块和完全在窗口外的块才能整体跳过。

dQ 只遍历允许的 K/V；dK/dV 只累加能访问当前 key 的 query。末尾不足整块、W 非整块、S<W、S=1 都应测试。局部和全局使用相同精度统计逻辑，避免把精度差异误认为结构效果。

### 9.3 GQA

Hq=16、Hkv=4 时，映射 `kv_head = q_head//4`。反向必须对同组 query-head 贡献求和得到共享 dK/dV；仅改前向索引无法得到正确训练。

QKV+O 的主参数/计算系数从 4d² 变成 `(2+2*Hkv/Hq)d²=2.5d²`。但 QK/AV 仍按 16 个 query heads 计算，不会随 KV heads 减少到四分之一。

先测试 Hkv=8，再 Hkv=4。与 Value Residual 组合时混合发生在 KV 布局上。参考测试可以展开 K/V 验证，但正式 kernel 不应真正复制共享 K/V，从而浪费省下的显存。

### 9.4 文档隔离

只有真实预处理元数据足以识别文档边界时，才启用 `doc_id_q == doc_id_k`。不能把文本空行、未知分隔符或每4096个token误当真实网页边界。

- 记录 EOS 的归属、窗口起始文档和 tokenizer 处理方式。
- Attention isolation 不自动改变主 CE 的 target、有效位置或分母；若跨文档预测的计分规则已有规定，应严格保留。
- 文档分组是连续 segment 时可以生成块级 metadata；混合多个文档的块不能一概跳过或认为全有效。
- 有因果卷积时同样隔离边界，否则 Attention 虽隔离，卷积仍会跨文档传信息。
- 训练与验证使用固定的同一边界定义；不利用验证内容建立查表记忆。
- FlashAttention 不能在允许自连接的有效 query 上产生全 -inf 行。

## 10. Canon-inspired 因果短卷积

初版仅在一个声明清楚的位置插入 K=4 的 depthwise causal 卷积，例如归一化后、Attention 投影前。不要把同时插入所有 Attention/FFN 位置的复合结构称为一个简单改动。

`y[t,c] = sum_{lag=0..3} k[lag,c] * x[t-lag,c]`

边界用零填充；doc_id 不同时不贡献。以当前项系数1、其余0进行 identity 初始化，可在起点保持控制组函数。之后测试微小非零旁路系数。

需要自写输入梯度和卷积权重归约，并验证 chunk 边界状态/复位。未来支持跨块流式处理时，保存的过去状态也必须与文档边界一致。

原 Canon 家族有不同插入点、归一化和配方，本分支仅借鉴短卷积机制，不宣称完成 Canon-ABCD 复现 [R08]。它的大矩阵计算增量很小，但额外存取/启动对小模型未必小，验收仍看完整 step 与 NLL。

## 11. 优化器：Muon、Polar Express、两种 Cautious

### 11.1 冻结基础优化器语义

保留自写 AdamW 与一种明确的 Muon+辅助 AdamW。FP32 主权重、梯度聚合、裁剪、参数分组、bias correction、epsilon、weight decay 位置均记录。不要在比较内核融合时同时换公式。

Muon 先聚合 DP 梯度，再处理完整逻辑矩阵；物理 QKV 合并和专家矩阵 batching 不改变逻辑更新边界。不同初始参数化/投影结构需要重新校准尺度，不能把 AdamW LR直接给 Muon。

### 11.2 Polar Express

先统一五次迭代比较论文所述多项式序列与既有 Muon 方法，再独立测试3/4/5次。保存具体系数、归一化方法、长宽转置、输入 dtype 和有限精度 safeguards。不能随意截断五步系数后认定仍具有原方法最优性。

指标不是仅看 `||Q^T Q-I||`，而是优化器总耗时、训练 step、标准 NLL—tokens 和 NLL—time。论文 GPT-2 实验的统一五次迭代不能变成“文献已证明三次足够” [R12]。

### 11.3 Cautious Update

统一记 U 为将被减去的下降方向，G 为当前聚合梯度：

`M = I(U*G > 0)`

`U_cautious = U*M / max(mean(M), floor)`。

floor 的值是实现约定，例如0.01，写入配置。Adam 的正分母使某些等价符号判断成立；Muon 的最终 U 不等于原始 momentum，因此应在正确位置应用掩码。

mean(M) 以完整逻辑张量为单位。参数状态分片时，必要的有效数和总数归约也要计入；不能假设永远零额外通信。若全不一致，更新应有限且为零。

### 11.4 Cautious Weight Decay

这是另一个算法：

`theta_new = theta - lr * (U + wd*I(U*theta >= 0)*theta)`。

它不掩掉 U，不使用 G 的符号来决定衰减。普通 Cautious Update 与 CWD 使用独立配置、单元测试和实验编号；初轮不要同时开启 [R13–R14]。

## 12. MTP：轻量但有条件的主线候选

保留标准主头，增加一个独立轻量 t+2 头：

`L_train = L_next_token + alpha * L_t_plus_2`。

从0、0.05、0.1、0.2开始筛选，必要时单独测试末段衰减alpha。辅助头的权重、优化器状态、词表投影、额外主干梯度与同步开销全部计时。

若模型输入为 token[0:S]，主目标为 token[1:S+1]；辅助只用 h[0:S-1] 预测 token[2:S+1]。辅助头不读取未来 token 的 embedding。除非另外实现并验证了严格的因果多阶段模型，不直接搬 teacher-forcing 的未来特征。

有文档元数据时，辅助位置要求 t、t+1、t+2 属于同一连续文档；主头计分保持原协议。辅助位置为零时输出图相连的零损失，不产生 NaN。

正式验证不计算辅助头，只计算主头标准 NLL。记录 primary/aux/total 三条 train loss，不能用总损失替代评分损失。独立线性辅助头不是原论文所有多层预测头的完整复现；原论文部分设置的开销大于5%，作者指出其中有 FSDP 实现因素；该数字既不是我们的开销预测，也不能推出免费计算。小模型效果并非普遍正向 [R09]。

## 13. WSD、统计 batch 与尾部权重平均

### 13.1 时程必须在正式运行前冻结

先比较 cosine、WSD 衰减到末端、WSD 在约80%预算处进入低LR平台。示例 WSD 的 warmup为1%–3%，稳定段到60%，衰减到80%，末段保持低LR；这些仅是候选。

让最后八个点更稳定是合理目标，但提前衰减可能损失后续学习，不能通过改变验证频率、重评同一 checkpoint 八次或删除较差记录获得优势。

若无额外固定验证要求，维持900秒间隔和预算内终评，全部候选一致。rank0以统一墙钟决定验证、LR和停止；启动下一步前为下一步、终评和保存预留实测余量。

### 13.2 Batch Size Warmup

先使用全程65536 tokens/update对照，再试32768→65536，最后才考虑→131072。切换位置用全局step/token/时间中一种明确规则表达，并记录。

物理 microbatch 增大不等于统计 batch 增大。DP2公式为 `2*microbatch*accum*4096`。例如2×2×4×4096和2×4×2×4096相同。较少微批次可能减少 launch，但已有“只在最后一次累积同步”的实现并不会因此少一次每更新的梯度归约。

GNS 提供有用分析，不给出本任务唯一最佳增长时程 [R16]。

### 13.3 EMA 与 LAWA

把 raw、EMA、固定窗口 checkpoint 平均作为三种模型选择政策，不混称 Model Soups。采用同一次从零训练的历史状态，不引入其他训练预算或未来权重 [R17]。

建议 EMA 使用 token 半衰期：

`beta = 2 ** (-tokens_since_update / half_life_tokens)`

`ema = beta*ema + (1-beta)*current_master`。

开始维护时从当前权重初始化，不从全零开始；每个优化器更新只更新一次。batch schedule 改变时，token定义保持平滑。

- FP32影子权重至少额外4P字节；分片、同步、访问成本应计入。
- 正式评分使用 raw还是EMA在运行前声明，不逐点取二者最小值。
- 可以同时记录诊断曲线，但额外验证成本不能免计。
- 验证采用函数式传入固定参数快照或安全影子视图，不能破坏优化器持有的参数地址；有CUDA Graph时尤须谨慎。
- 原始权重/优化器用于恢复，EMA或LAWA状态单独保存并可重现评分。
- 不使用未来checkpoint回填历史validation点；不对loss做移动平均冒充weight averaging。

## 14. μP / CompleteP：减少试验浪费，而非万能缩放

先固定一个模型家族，包括 FFN激活、QK归一化、门控、初始化、输出共享策略、优化器与Attention布局，再做宽度迁移。

显式参数注册表增加 role、fan_in/fan_out、基宽、宽度倍率、初始化尺度、LR尺度、epsilon/decay策略。输入embedding、hidden矩阵、readout、norm、标量gate不能统统按同一个1/width规则处理。

先进行坐标检查：对若干宽度运行相同数量更新，检查各层激活、梯度、更新RMS和输出变化是否符合选择的参数化。再用较小模型选LR，在大模型做邻近值确认，不承诺零重调。

CompleteP等深度迁移方案额外处理残差与参数类别；不能把宽度迁移结果直接用于D157/D329/D581/D937同时改变层数的所有配置。Muon、低秩因子化、MoE/共享矩阵也各有额外假设 [R10–R11]。

## 15. Exact CCE 与图捕获

### 15.1 CCE 的目标

在词表维分块计算 `h @ W^T`、目标logit和LSE，不把全部 `[N,V]` logits写入HBM。第一版不采用小梯度过滤、近似词表归一化或 sampled softmax [R18]。

示例N=32768、V=10000：一张BF16 logits约0.610GiB，FP32约1.221GiB。多个临时张量/读写可能更大，但不能把HBM流量说成峰值显存。N是一次前向的token行数，不是跨微批次累积的全局tokens。

有softcap时，每一词表块和target均应用相同变换，dH/dW包含tanh链式因子。一次完整Backward的dW归约、tile缓存/重算与梯度累加必须计入。

本包 `chunked_linear_ce` 是自动微分数学参考，会保留多个chunk计算图，不是低峰值显存的生产CCE。生产版需要自写前后向或正确的重计算路径，并用实际allocated/reserved峰值验证。小词表时保留普通fused CE对照，不预设CCE一定胜出。

### 15.2 CUDA Graph

按层次推进：静态计算图 → 计算+局部optimizer → 已验证的通信/完整step。保持张量地址、graph输入/输出、主权重、grad buffers和通信生命周期稳定。

- step、LR、bias correction、clip系数必须作为可更新设备状态或明确的captured参数，不能固化在首次捕获。
- replay前更新真实batch数据，不复用旧输入；dropout/RNG若启用须正确推进。
- microbatch/accum/window/global路径不同需要独立可验证的graph实例或固定合法布局。
- 文档mask数据可以变化，但使用数据相关的不同数量host launches会破坏固定图假设；改成固定grid或分别捕获。
- 共享V、延迟dW、异步通信不能在仍有消费者时复用buffer。
- 每次重捕获及初始化按规则计时，CPU日志/存档放在graph外且真实开销仍计入。

纯Tensor不自动意味着安全或有收益；Graph减少CPU调度，不消除GPU内核执行和collective工作 [R19–R20]。

## 16. TP/PP：精度策略从单一TF32x3改为真实竞赛

### 16.1 四条候选路径

| 路径 | 用途 | 风险 |
|---|---|---|
| IEEE FP32 | 正确性基线与回退 | 较低矩阵吞吐 |
| TF32x3，FP32统计/输出 | 第一条高精度Tensor Core基线 | 非逐位IEEE，完整梯度仍须验证 |
| FP16输入量化＋FP32累加 | 定位可接受的最低成本路径 | 输入量化、指数范围、相消、长归约 |
| 带缩放的补偿FP16 | 高优先研究候选 | 打包、缩放、残差下溢、累加舍入与成本 |

不能由FP32输出dtype推断内部是FP32计算。所有模式的实际数值路径写进日志；无“精度测试用慢路径、速度测试用快路径”。

### 16.2 残差拆分的数学与实现差距

最简近似：

`A≈A_h+A_l, B≈B_h+B_l`

`AB≈A_hB_h+A_hB_l+A_lB_h`。

省掉的低低项、输入指数范围、FP16 subnormal、内部累加舍入均可能影响误差。单次FP16的单位舍入量级不是完整矩阵积或八层反向的相对误差上界。近零结果和相消尤其不能用输入相对误差直接推断。

更稳妥的候选使用显式缩放：

`A/s_A ≈ A_h + A_l / 2^k`

`B/s_B ≈ B_h + B_l / 2^k`

`AB≈s_A*s_B*[A_hB_h+(A_hB_l+A_lB_h)/2^k]`。

幂二缩放和残差放大能够改善可表示范围，但不是充分的精度保证；tile还是tensor尺度、k、累加分块和范围回退均要测。缩放统计、high/low packing、额外乘法、输出重标定和layout转换全部纳入评测计时。允许缓存的静态权重转换严格遵循模板，不假设能在计时外预处理动态输入。

Ootomo/Yokota指出单纯残差修正还不够，需处理舍入和下溢；其A100实测是有限指数FP16路径约51TFLOPS、完整FP32指数的TF32路径约33TFLOPS，而不是312/3就得到的104TFLOPS实测 [R21]。完整Ozaki式分解有自己的条件，不能把任意三项展开统称为已实现Ozaki [R22]。

### 16.3 精度分层不是随意挑“非关键梯度”

以实际权重布局 `[out,in]`：

`Y=X@W.T`

`dX=dZ@W`

`dW=dZ.T@X`。

dW的归约长度常与batch*sequence相关，可能比局部forward更敏感。可以测试按运算角色采用不同精度，但该映射在正式评测前冻结，且所有输入/shape都采用同一声明规则。

单边两项修正不能修复另一操作数的量化误差。只有在明确数据范围、完整模型验证和安全余量支持时保留，不把“非关键”当作不需要精度测试的理由。

验收包含FP32/FP64小规模参考、真实评测权重与数据、多种种子/缩放、近零与相消样例、所有参数梯度。需要逐tensor记录max_abs、relative_L2、非有限值、按真实atol/rtol归一化的最大误差与失败比例。不能只测平均relative_L2。

### 16.4 GeLU与Attention的高精度语义

读取真实base.py后锁定exact erf或tanh近似。exact时：

`gelu(x)=0.5*x*(1+erf(x/sqrt(2)))`

`gelu'(x)=0.5*(1+erf(x/sqrt(2)))+x*exp(-x²/2)/sqrt(2*pi)`。

前向GEMM+GeLU epilogue可减少读写，但反向仍需preactivation或可证明等价的重算，不能用postactivation冒充preactivation。融合改变FMA/累加次序时重做精度测试。

TP的自写FlashAttention不得直接套训练BF16路径；应按参考mask、norm、dtype和scale实现相同精度等级。训练的GQA、窗口、softcap、value residual只在base明确包含时才进入TP测试。

## 17. TP：两种重叠，分别计时

### 17.1 Column Parallel反向

先计算本地dX并发起SUM AllReduce，再计算独立dW，消费者真正需要dX时等待：

```
dx = dy @ W_local
work = all_reduce(dx, SUM, async=True)
dw = dy.T @ X
work.wait()
```

TP对参数分片贡献求和，不除以2。Q/K/V的本地输入梯度可先合并，再进行一次通信；不要人为增加三次小collective。

`async=True`不保证重叠，更不保证完全隐藏。检查事件依赖、通信buffer生命周期和实际GPU时间线；dW与NCCL仍可能竞争资源。

### 17.2 Row Parallel前向分块

比较token维1/2/4块，每块局部GEMM完成后归约该块输出，下一块计算同时进行。切块计划由shape确定，两rank通信顺序一致，所有结果按原顺序恢复。

不能把完整Attention的token序列简单切成互不相干的Attention。只在保持其完整K/V依赖的阶段切分，或仅针对输出投影等可独立行计算的操作。

小矩阵效率下降、collective数量增长、同步事件和临时buffer都计入。若完整Block更慢，回退不分块。CoCoNet/FLUX是机制参考，不是本题现成加速倍数 [R25–R26]。

## 18. PP：有限单次调用的B/W调度

### 18.1 基线与负载

八层MLP先按连续四层/四层分配，测每阶段F、输入梯度B、权重梯度W和通信实际耗时。不能只因为八层就断言计算量很小，具体batch和hidden决定其规模。

测试microbatches=1/2/4/8/16；正确处理不能整除batch的尾块和loss reduction。如果参考上游梯度来自mean，按全局目标缩放，不能给每个小块独立mean后直接相加。

### 18.2 拆分B/W的正确位置

对本地层按反向依赖依次计算dZ和dX，尽快到达stage边界后发送给前一GPU；本地各层的dW作为可调度任务。不是每个内部层算出dX都发送，因为层仍属于同一个stage。

保存每个microbatch的X/preactivation/dZ和通信buffer。只有相关B、W和发送全部完成才释放或复用。可以合并多个微批次dW为更大GEMM，但整理数据和增大存储均计入，累加顺序改变后重新验精度。

### 18.3 ZB-H1不等于零气泡

论文表中：

`bubble_H1 = (p-1)*(T_F+T_B-T_W)`

`bubble_H2 = (p-1)*(T_F+T_B-2*T_W)`。

在理想F=B=W时H1仍非零；H2的零气泡表达依赖时间关系和额外buffer/调度条件 [R24]。本题单次有限调用还有填充/排空，不能借不存在的下一轮隐藏尾部任务。

实现采用实际时间驱动的有限任务DAG：优先不阻塞关键F/B；空闲时发W。比较GPipe、1F1B与B/W-priority，选择完整评测函数最短者。不要只报告稳态片段，也不把所有dW留到计时结束之后。

### 18.4 通信与融合

使用预分配buffer、配对的isend/irecv或batch_isend_irecv，通信顺序两卡一致。独立CUDA流之间用事件表达依赖，不在不对称分支加全rank barrier。

GEMM+参考GeLU、dGeLU+布局变换是后续融合项。返回前等待全部输出、权重梯度、必要结果收集及发送完成。函数签名和哪些输出需要收集以实际模板为准。

## 19. 计算量复算：不能用代理数字冒充吞吐

下表使用24层、hidden1024、序列4096、示例词表10000；忽略小参数。核心训练FLOPs代理包含主投影/输出头及理想因果QK/AV，不含norm、softmax、重计算、优化器、通信、额外skip/MTP/卷积等。

| 配置 | 主参数 | 核心GFLOPs/token |
|---|---:|---:|
| SwiGLU2816，全局MHA | 328.761M | 2.5153 |
| ReLU²2816，全局MHA | 259.555M | 2.1000 |
| ReLU²4224，全局MHA | 328.761M | 2.5153 |
| ReLU²4096，全局MHA | 322.470M | 2.4775 |
| ReLU²4096，16Q/4KV，3:1 W1024/global | 284.721M | 1.9961 |
| ReLU²4096，16Q/4KV，3:1 W512/global | 284.721M | 1.9041 |

按相同代理，最后两组相对控制组约减少20.6%和24.3%核心FLOPs；**不是20.6%/24.3%实测训练加速，更不是验证NLL同幅改善**。同时改变容量与上下文访问，必须结合质量判断。

预算脚本 `estimate_v4.py` 可按真实vocab重算。预估是否有时间收益可使用 `time_ratio≈work_to_same_loss_ratio/effective_compute_throughput_ratio`，最终仍以真实墙钟和标准NLL为准。

## 20. 分阶段实施与实验停止条件

### G0：契约与环境

读取实际base.py、NPZ元数据、模板和计时器，输出 `model_contract.json`；冻结设备、环境与原始数据哈希。此文件从评测机读取，不靠旧模型猜测。获取信息的脚本是实施任务，不向用户重新提问已有硬件信息。

### G1：两条正确性基线

TP/PP完成FP32显式反向、结果收集和统一计时；DDP完成随机数据短程与真实数据短程、固定验证、原子checkpoint、恢复。先拿到可追溯的正确结果，不在此阶段同时切换所有结构。

### G2：低成本候选

训练筛选Value Residual、QK/softcap、ReLU²、窗口/GQA；TP/PP筛选精度GEMM、dX/dW重叠与有限微批次。数学失败、非有限、死锁、内存不稳定配置立即退出，不以速度补偿错误。

### G3：配方与融合

在已胜出的家族上比较LR、WSD、Muon/Polar/CWD、MTP、EMA；根据profile加入CCE、卷积、Graph、深度skip。每个候选都有固定的run/config/data/code标识和额外开销记录。

### G4：组合与正式冻结

只组合2–3项有独立证据的变化；相近结果进行多种子或重复计时确认。高波动、复杂依赖且无明显收益的候选不进正式包。宏观架构研究只有在可用实验预算允许且胜过新基线时才保留。

### 搜索公平与时间预算

- 系统A/B固定模型、数据顺序、统计batch和学习率；架构试验用配套且预算相当的调参。
- 小实验同token与同时间曲线均记录，不能将已完成cooldown的模型与仍在平台期的模型按瞬时loss草率比较。
- 全部预实验如实记录，只有规则明确允许才视为独立开发预算；不能继承额外预训练后重置正式时钟。
- 不使用验证数据训练tokenizer或模型，不在验证时让MTP/状态学习读取待评分未来标签。
- 以最终last8标准NLL与TP/PP完整时间/精度系数选型，而非最高tokens/s、单kernel峰值或论文最大倍率。

## 21. 测试与提交验收

### 数学和因果性

检查各组件输入、参数梯度，精确GeLU/tanh契约；改变未来token不能影响过去输出；文档隔离也检查反向；GQA检查共享dK/dV；窗口检查端点/尾块；MTP检查两步标签和辅助全mask；Value/skip/共享参数检查全部分支梯度。

### 分布式语义

单卡全局batch与两卡分片更新比较，包含梯度累积、global clipping、空专家、共享参数和参数分片。已复制完整平均梯度的norm不再次跨卡求和；互斥梯度分片的平方和才跨卡SUM。模型初始化一致，数据采样流按rank区分。

### 稳定状态与日志

rank0统一停止/验证；W&B失败仍有本地日志。保存raw/EMA、优化器、数据位置、每rank RNG、LR阶段、已用墙钟、token计数、历史验证点和所有哈希。所有分片保存完成再发布manifest。恢复不得重置累计时间或改变EMA半衰期定义。

### 性能计时

以最慢rank完成时间计整体耗时。CUDA Event覆盖所有参与流的完成依赖，不仅测默认流；精度转换、输入整理、尾部dW和规定结果收集不漏计。既报告中位数也报告波动，独立run预热和正式timed区按模板执行。

### 本包已做与未做

已做：27项CPU数值/审查测试，涵盖激活/softcap、Value Residual、窗口/文档、GQA、因果卷积、MTP、分块CE数学、两种Cautious、token EMA、零head梯度、补偿GEMM误差反例、手动八层反向、模拟TP切分公式和预算计算。

未做：目标驱动栈兼容性、GPU Tensor Core舍入、实际分布式通信、SM80融合kernel、CCE峰值显存、Graph replay、真实评测allclose、八小时收敛。这些仍是G0–G4的实施验收事项，不在本包中伪装为通过。

## 22. 包内文件与使用

- `LMFS_A3_A100x2_implementation_plan_v4.md`：本方案。
- `evidence_delta_v4.json`：26项新增/重新排序的来源、支持点与局限。
- `experiment_matrix_v4.json`：32项声明式实验，不是可直接训练的配置解析器。
- `analytical_budget_v4.json`、`estimate_v4.py`：计算代理与复算脚本。
- `reference_primitives_v4.py`、`test_reference_v4.py`：CPU数学参考和27项测试。
- `audit_no_nn_f.py`：保守AST审查辅助，不证明运行时/编译扩展合规。
- `qa_results.json`、`static_review.json`、`test_output.txt`：本容器实际验证记录。
- `inherited_v3/`：v3原有宏观架构记录，非本轮全量重新核验。
- `SHA256SUMS.json`：包内文件校验；原v3文件保持不变。

复算与数值测试：

```bash
python estimate_v4.py --vocab-size 10000 --output my_analytic_budget.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest test_reference_v4 -v
python audit_no_nn_f.py reference_primitives_v4.py --output my_static_review.json
```

示例词表10000不是新的tokenizer要求。数学参考中展开K/V、Python循环、CPU缩放与autograd分块图只用于验证；不能据此宣称完成高吞吐GPU实现。

## 23. 关键参考入口

全部详细记录在证据表；这里只列优先阅读入口。

- R01 Value Residual：`https://aclanthology.org/2025.acl-long.1375/`
- R02 历史竞速结构：`https://github.com/KellerJordan/modded-nanogpt/blob/master/records/track_1_short/2024-12-04_ValueEmbed/train_gpt2.py`
- R04 Primer：`https://arxiv.org/abs/2109.08668`
- R06 Gemma2：`https://arxiv.org/html/2408.00118v1`
- R08 PhysicsLM4：`https://github.com/zhuzeyuan/PhysicsLM4`
- R09 MTP：`https://arxiv.org/html/2404.19737v1`
- R10 μP：`https://github.com/microsoft/mup`
- R11 CompleteP：`https://arxiv.org/html/2505.01618v4`
- R12 Polar Express：`https://arxiv.org/html/2505.16932v2`
- R13 Cautious Optimizers：`https://arxiv.org/abs/2411.16085`
- R14 Cautious Weight Decay：`https://arxiv.org/html/2510.12402v1`
- R17 OWT权重平均：`https://arxiv.org/abs/2306.03241`
- R18 CCE：`https://github.com/apple-aiml-research/ml-cross-entropy`
- R21 高精度Tensor Core：`https://arxiv.org/abs/2203.03341`
- R24 Zero Bubble：`https://arxiv.org/pdf/2401.10241`
- R25 CoCoNet：`https://arxiv.org/abs/2105.05720`

**最终选择原则：先守住语义、精度与计时，再争取低成本质量提升和真实吞吐。所有组合以目标双卡上的同时间NLL或完整TP/PP评分表现决定，而不是以加入了多少论文技术决定。**
