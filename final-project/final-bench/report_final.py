import html
from pathlib import Path
import pandas as pd
s=pd.read_csv('summary-final.csv')
models=['Qwen3.5-4B-Base','gemma-3-4b-pt','ecnu-plus','ecnu-max']
names=['Qwen3.5-4B','Gemma 3 4B','Qwen4','DeepSeek Flash']
kinds=['arc','picture','poem','riddle','math','code','cast','object']
labels=['ARC','看图猜词','诗经','脑筋急转弯','数学','Python 代码','九宫格','猜物首猜']
def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{html.escape(str(x))}</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{html.escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
doc='''<!doctype html><html lang="zh"><meta charset="UTF-8"><title>LMFS Benchmark · 最终版</title><style>
body{font:16px/1.6 system-ui,'Microsoft YaHei';max-width:1150px;margin:40px auto;padding:0 24px;color:#172B46;background:#f7f9fc}h1{font-size:2.4rem;letter-spacing:-.02em}h2{margin-top:40px}a{color:#06765e}img{max-width:100%;height:auto;border-radius:8px}.scroll{overflow:auto}table{border-collapse:collapse;background:white;width:100%;font-variant-numeric:tabular-nums}th,td{padding:9px 12px;border-bottom:1px solid #d9e2eb;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#193743;color:#fff}p{max-width:90ch}small{color:#587087}
</style><h1>LMFS 全量模型 Benchmark</h1><p>52 套 × 16 题，四模型各 832 道。ARC 使用统一强化 JSON 提示重新评测，其余题型保留原始作答及语义复核。猜物为首猜命中率，单独列出。</p>
<p><a href="summary-final.csv">最终汇总</a> · <a href="details-final.csv">逐题结果</a> · <a href="single-final.csv">单题响应抽测</a> · <a href="arc-diagnostic.csv">ARC 消融明细</a> · <a href="format-audit.csv">格式审计明细</a> · <a href="summary-reviewed.csv">原始基线</a></p>'''
for file,title in [('benchmark-final-accuracy.png','各题型正确率'),('benchmark-final-arc-ablation.png','ARC 输入提示消融'),('benchmark-final-latency.png','单题延迟'),('benchmark-final-efficiency.png','推理效率与显存'),('benchmark-final-format-audit.png','其他题型格式审计')]:
    doc+=f'<h2>{title}</h2><a href="{file}"><img src="{file}" alt="{title}"></a>'
doc+='<h2>分题型完整统计</h2>'
for m,label in zip(models,names):
    g=s[s.model==m].set_index('kind').loc[kinds]
    rows=[]
    for k,l in zip(kinds,labels):
        r=g.loc[k]
        rows.append([l,f"{r.accuracy_pct:.2f}%",f"{r.reviewed_accuracy_pct:.2f}%",int(r.recoverable_additional),f"{r.p50_s:.2f}",f"{r.p95_s:.2f}",f"{r.tokens_per_request_second:.2f}",'—' if pd.isna(r.peak_GiB) else f"{r.peak_GiB:.2f}"])
    doc+=f'<h3>{label}</h3>'+table(['题型','严格正确率','语义复核率','额外可恢复','P50 (s)','P95 (s)','有效 tok/s','峰值显存 GiB'],rows)
doc+='<h2>评测口径</h2><p>ARC 全部为矩阵文本，max_tokens=1536。四模型均追加中英文 JSON 格式约束；基座仍用 BF16 贪心续写并追加“答案：”，API 为用户消息、temperature=0。基座全量 batch=8，API 为单请求，延迟含网络不含重试。单题抽测取第 01 套。九宫格揭两格，诗经接受全文或完整缺失段，代码由断网只读 Docker 执行题库断言。格式审计使用离线参考答案辅助识别潜在可恢复内容，不能直接作为在线成功率。未判定语义匹配的提交计为错误。</p><p>原始模型 JSONL 与新 ARC JSONL 均保留。云端显存无数据，ECNU Max 具体版本快照无法独立验证。</p>'
Path('report-final.html').write_text(doc,encoding='utf8')
