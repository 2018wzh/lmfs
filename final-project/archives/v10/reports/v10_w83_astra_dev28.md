# W83 · Official Dev 28 · gpt-6.3-astra (low)
严格正确 360/392，加权 **148.3929/160（92.75%）**，较 V10 Final +44.02 分。NEEDS_REVIEW 不得分。

每科 56 题。前五科各 20 分，Code 和 Cast 各 30 分。V10、V9 为两轮均值。

|模型或指标|ARC|Picture|Poem|Riddle|Math|Code|Cast|分数 /160|得分率|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|V10 Final 4B|13|45|51|30|32.5|48.5|32|104.38|65.23%|
|V9 Clean 4B|14|45|52|30|30|49.5|32|104.73|65.46%|
|DeepSeek V4.1 Flash|—|—|—|—|—|—|—|113.37 / 116.25|70.86% / 72.66%|
|Qwen4-35B-A3B strict|22|52|37|30|52|13|37|95.71|59.82%|
|Qwen4-35B-A3B clean|28|53|37|30|53|49|37|117.86|73.66%|
|gpt-6.3-astra (low)|56|55|42|40|56|56|55|148.39|92.75%|
|Astra 正确率|100.00%|98.21%|75.00%|71.43%|100.00%|100.00%|98.21%|—|—|
|Astra NEEDS_REVIEW|0|1|0|16|0|0|0|—|—|

- CLI 端到端延迟（含启动，最近秩）P50 13.66 s，P95 37.99 s。并发上限 8，单题 45 s。
- 空答 0，超时 0，其他错误 0，工具事件剔除 0。各类互斥，均计零分。
- contracts/split_manifest.json 的 dev 28 库逐库校验 SHA-256。排除 Object，calib_requests=0，locked_holdout_requests=0，Blind16=0。
- Codex CLI 独立临时会话，仅传原题及随题图片。CLI 自带系统上下文。去首尾空白后用 runtime_v10/eval/eval_dev.py 的 ev.grade 与 SandboxPool 判分。
- [W82](v10_w82_final_acceptance.md) · [W68](v9_w68_clean_compliant.md) · [Qwen 汇总](../../reports/qwen4_35b_probe/qwen4_35b_dev28_full7_summary.json)。DeepSeek 两值由任务提供，未核实分科与评分口径。
- [逐题结果](w83_astra_dev28/graded.jsonl) · [原始检查点](w83_astra_dev28/checkpoint.jsonl) · [调用脚本](w83_astra_dev28/run.py) · [评分脚本](w83_astra_dev28/grade.py)
