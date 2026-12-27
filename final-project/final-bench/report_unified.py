from pathlib import Path
import html
import pandas as pd
from unified_prompts import SUFFIXES
s=pd.read_csv('summary-unified.csv')
models=['Qwen3.5-4B-Base','gemma-3-4b-pt','ecnu-plus','ecnu-max']
names=['Qwen3.5-4B','Gemma 3 4B','Qwen4','DeepSeek V4.1 Flash']
kinds=['arc','picture','poem','riddle','math','code','cast','object','ALL7','ALL8']
labels=['ARC','看图猜词','诗经','脑筋急转弯','数学','Python 代码','九宫格','猜物首猜','七类平均','八类平均']
def table(headers, rows):
    def tr(row,tag):return '<tr>'+''.join(f'<{tag}>{html.escape(str(x))}</{tag}>' for x in row)+'</tr>'
    return '<div class="scroll"><table><thead>'+tr(headers,'th')+'</thead><tbody>'+''.join(tr(r,'td') for r in rows)+'</tbody></table></div>'
doc='''<!doctype html><html lang="zh"><meta charset="UTF-8"><title>LMFS Benchmark · 统一提示重测</title><style>
body{font:16px/1.6 system-ui,'Microsoft YaHei';max-width:1150px;margin:40px auto;padding:0 24px;color:#172B46;background:#f7f9fc}h1{font-size:2.4rem}h2{margin-top:36px}a{color:#06765e}img{max-width:100%;border-radius:8px}.scroll{overflow:auto}table{border-collapse:collapse;background:white;width:100%;font-variant-numeric:tabular-nums}th,td{padding:9px 12px;border-bottom:1px solid #d9e2eb;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#193743;color:#fff}p{max-width:93ch}
</style><h1>LMFS 全量统一提示重测</h1><p>52 套 × 16 题，四模型各 832 道。八类题统一输出要求，基座使用 BF16 和 EOS 结束，移除所有基于换行的 stop strings。基座在 H800 PCIe 上顺序运行，API 使用 ECNU 原有对应模型入口。上一轮 RTX 5090 历史结果作为比较基准。H800 重新下载的两基座共四个权重分片 SHA-256 与 Hugging Face 官方模型元数据逐一匹配。</p>
<p><a href="summary-unified.csv">最终汇总 CSV</a> · <a href="details-unified.csv">逐题结果</a> · <a href="single-unified.csv">单题延迟抽测</a> · <a href="format-audit-unified.csv">格式审计</a> · <a href="summary-final.csv">上一轮结果</a> · <a href="checkpoint-verification.csv">权重哈希校验</a></p>'''
doc+='<h2>重测结论</h2><p>严格七类得分由上轮的 30.91%、8.79%、55.36%、69.92% 变为 Qwen3.5-4B 31.32%、Gemma 3 4B 4.95%、Qwen4 56.18%、DeepSeek 68.96%。两个基座脑筋急转弯和猜物的空输出全部消失，但 Qwen 在 ARC、谜语和猜物中普遍出现可见思维链，Gemma 多次重复答案、标签或程序直至输出上限。Qwen、Gemma 分别 280、450 道触及输出预算。Gemma 的 104 道代码均发生语法失败。新提示与停止条件同时变化，结果属于联合重测。</p>'
for file,title in [('benchmark-unified-accuracy.png','各题型正确率'),('benchmark-unified-delta.png','严格正确率变化'),('benchmark-unified-latency.png','单题响应时间'),('benchmark-unified-efficiency.png','推理效率与显存'),('benchmark-unified-format-audit.png','格式失分变化'),('benchmark-unified-generation.png','输出预算与思维链')]:
    doc+=f'<h2>{title}</h2><img src="{file}" alt="{title}">'
for m,label in zip(models,names):
    g=s[s.model==m].set_index('kind').loc[kinds]
    rows=[]
    for k,l in zip(kinds,labels):
        r=g.loc[k]
        rows.append([l,int(r.n),f'{r.accuracy_pct:.2f}%',f'{r.reviewed_accuracy_pct:.2f}%',int(r.empty_output),f'{r.p50_s:.2f}',f'{r.p95_s:.2f}',f'{r.tokens_per_request_second:.2f}','—' if pd.isna(r.peak_GiB) else f'{r.peak_GiB:.2f}'])
    doc+=f'<h2>{label}</h2>'+table(['题型','题数','严格正确率','语义复核率','空输出','P50 (s)','P95 (s)','有效 tok/s','峰值显存 GiB'],rows)
doc+='<h2>评测口径</h2><p>共 3,328 条提交。每类 104 道，保留相同题库和图像，九宫格揭两格，猜物为首猜命中率。ARC 使用文本矩阵；API 已有 ARC 结果符合完全相同的强化提示，因此沿用。每类输出上限保持 ARC 1536、代码和诗经 768、数学 128、其余 64。基座为 BF16 贪心续写，追加答案标签，API 为 user 消息和 temperature=0。基座全量 batch=8（显存不足则按原算法缩减），每类另抽测第 01 套两题 batch=1。API 为单请求，响应时间含网络等待，API 显存不可见。硬件与历史 5090 不同，跨轮延迟变化不能归因于提示或停止策略。代码在无网络、只读 Docker 中运行断言。严格判分以原始裁判为准；额外语义复核只接受明确等义，格式审计的离线候选不直接计入主分数。</p>'
doc+='<h2>统一追加提示词</h2>'+table(['题型','提示'],[(label,SUFFIXES[k]) for k,label in zip(kinds,labels) if k in SUFFIXES])
Path('report-unified.html').write_text(doc,encoding='utf8')



