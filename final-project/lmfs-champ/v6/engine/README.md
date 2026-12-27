# V6 本机推理运行时

来源为 v5/evidence/candidate_v5_B4E2 清单内的 contracts、harness 和 serving 文件。未复制模型。以下命令均从 lmfs-champ/v6/engine 执行。

## 离线复核

```sh
python -B -m unittest -v test_engine
python -B probe.py
python -B -m harness.pk_server --help
```

tests.log 记录 9 项合成测试结果，probe.json 保存继承提示、数学投票和请求批次数。探针使用模拟后端、真实数学执行池和内存消息，无网络或题库。以合成的 2+2 为例，三份只换变量名的错误程序算一票。两种结果冲突时，有免费额度发 help，耗尽时发 4。输入不变的三组均只调用一批四路验证。

## 代理入口

当已有获准使用的回环后端且服务名为 team-model 时，可以将下列代理入口用于后续联调。当前仅执行过 --help。

```sh
python -B -m harness.pk_server --host 127.0.0.1 --port 18101 --backend-url http://127.0.0.1:18084/v1/ --model team-model --cast-temperature 2.394996992501495 --arc-search-budget-s 4.0 --arc-cpu-solver --code-codet --cast-ensemble --object-policy adaptive_ef --smart-help --help-if-free --math-multi-calc --submit-margin-ms 300
```

保留 B4E2 参数。九宫格选格头默认关闭。条件打分需要提供与服务权重一致的本地 tokenizer，模型版本必须由启动方核对。开关在创建代理前设置。

| 环境变量 | 默认 | 作用 |
|---|---|---|
| V6_POEM_WIDTH | 1 | 诗经修复和打分各自限制为 1–3 路，受会话上限约束 |
| V6_POEM_EARLY | 0 | 1 表示首个合法修复完成后取消其余分支 |
| V6_POEM_TOKENIZER | 未设 | 仅从指定本地目录加载，启用多个合法修复的正向条件打分 |
| V6_POEM_REVERSE | 0 | 1 表示前缺时追加已知后文的每字对数概率，后文在条件中被遮去。需要 tokenizer |
| V6_BALANCED_CAST | 0 | 1 在原三次集成内切换为每人覆盖三行三列的换序 |

## 行为和限制

- 提示、图像、格子、模型和题面等可观察内容变化会隔离旧会话。只有同一数学题从数字回答转入选项时传递旧数字证据。成功验证按该会话及其候选和排除项复用，失败、取消或无有效计算时允许重试。相同服务名下未显式报告的热换权重无法自动识别。
- 数学去重依据局部赋值名归一后的 AST，保留常量、运算顺序和 result。它无法判定一般程序语义等价。首答单独保留，真正不同的多路结果仍可能在最终排序中胜出。
- 图谜识别常见首字提示。若多次生成均违背提示，可能没有有效提交。诗经提示按完整新骨架处理。重试沿用旧缺字协议，未引入新训练格式。正反打分直接按每汉字平均对数概率求和，未做校准。无可用分数时回退到通过结构校验的候选。
- 合成测试未测实战精度、跨任务吞吐、实际 GPU 取消延迟或真实模型的 continuation 边界。未运行任何服务器或 GPU 作业。
