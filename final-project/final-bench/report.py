from cases import *
import statistics as st,html,collections
from pathlib import Path
data=list(csv.DictReader(open('summary-reviewed.csv',encoding='utf-8-sig')))
models=list(dict.fromkeys(x['model'] for x in data))
kinds=dict(ALL7='七类直接作答',arc='ARC',picture='看图猜词',poem='诗经',riddle='脑筋急转弯',math='图形数学',code='Python',cast='九宫格',object='猜物首猜',ALL8='含首猜全部')
lookup={(r['model'],r['kind']):r for r in data}
doc="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><title>LMFS · 52 套基线评测</title><style>
body{font:16px/1.65 system-ui;color:#172b37;background:#f4f6f6;max-width:1160px;margin:4% auto;padding:0 18px}
table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:9px 12px;border-bottom:1px solid #e6ebef}th{background:#193743;color:white}td:first-child,th:first-child{text-align:left}strong{color:#04695d}h2{margin-top:36px}a{color:#076759}small{color:#556773}p{max-width:84ch}section{overflow:auto}tr:hover{background:#edf5f2}</style>
<small>LMFS　 /　 FINAL PROJECT　 /　 2026.12.21</small>
<h1>四个模型在 52 套模拟题上的表现</h1>
<p>每类 104 题。主指标覆盖 728 道直接作答题。另列 104 道只给类别的猜物首猜，未模拟双方轮流提问。无求助、无检索、无额外求解器，不按竞技场时限截断。</p>
<a href="summary.csv">汇总 CSV</a>　<a href="details.csv">逐题判分</a>　<a href="single.csv">单题抽测</a>　<a href="summary-reviewed.csv">语义复核汇总</a>　<a href="details-reviewed.csv">语义复核明细</a>"""
def table(headers,rows):
    global doc
    doc+='<section><table><tr>'+''.join('<th>'+html.escape(h)+'</th>' for h in headers)+'</tr>'
    for row in rows:doc+='<tr>'+''.join('<td>'+str(t)+'</td>' for t in row)+'</tr>'
    doc+='</table></section>'
doc+='<h2>自动判对率</h2><p>括号内为判对数。未通过自动匹配且需人工复核的答案计入分母，故这是严格口径。粗体标出该行最高值。</p>'
rows=[]
for k,label in kinds.items():
    g=[lookup[m,k] for m in models]
    vals=[float(a['accuracy_pct']) for a in g]
    cells=[]
    for a,v in zip(g,vals):
        s=f"{v:.1f}% ({a['correct']})"
        cells.append('<strong>'+s+'</strong>' if v==max(vals) else s)
    rows.append([label]+cells)
table(['题型']+models,rows)
doc+='<h2>语义复核后正确率</h2><p>接受明确的同义答案、别名和包含正确结论的回答。代码限制错误仍按严格口径统计。复核是本次独立判断，正式裁判结果可能不同。</p>'
table(['题型']+models,[[label]+[lookup[m,k]['reviewed_accuracy_pct']+'%' for m in models] for k,label in kinds.items()])
doc+='<h2>延迟、生成速度与显存</h2><p>基座按题型分批，每批 8 题，延迟为整批完成时间。API 各 3 路并发，延迟为成功请求耗时，含网络，不含失败重试和退避。每路速度按总输出 token 除以累计等待秒数，批吞吐按整批总输出计算。分词器不同，速度仅供参考。显存为 5090 上 PyTorch 峰值已分配量，包含权重。保留量含缓存池，可能继承前序题型的缓存。计时包含图文预处理、停止词处理和解码，不计模型加载。API 未返回显存。</p>'
single=[]
for m in models:
    records=[json.loads(l) for l in Path(m+'.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(records)==832 and len({r['id'] for r in records})==832
    counts=collections.Counter(r.get('model',m) for r in records)
    doc+='<h3>'+m+'</h3><p>'+html.escape(' / '.join(f'{n} × {v}' for n,v in counts.items()))+'</p>'
    table(['题型','待复核','延迟中位 s','P95 s','平均输出','每路 tok/s','批 tok/s','分配 GiB','保留 GiB'],[[label]+[lookup[m,k][col] or '—' for col in ('review','p50_s','p95_s','mean_tokens','tokens_per_request_second','batch_tps','peak_GiB','reserved_GiB')] for k,label in kinds.items()])
    if not m.startswith('ecnu'):
        records=[json.loads(l) for l in Path(m+'.single.jsonl').read_text(encoding='utf8').splitlines()]
    for k in list(kinds)[1:-1]:
        g=[r for r in records if r['id'].startswith('01-') and r['kind']==k]
        assert len(g)==2
        single.append(dict(model=m,kind=k,mean_s=round(st.mean(r['seconds'] for r in g),3),tps=round(sum(r['tokens'] for r in g)/sum(r['seconds'] for r in g),2),peak_GiB=round(max(r['peak'] for r in g)/2**30,3) if 'peak' in g[0] else 'NA'))
with open('single.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(single[0]));w.writeheader();w.writerows(single)
doc+='<h2>第 01 套单题抽测</h2><p>每类仅 2 题。基座另跑 batch=1，API 取同题原请求。单元格为平均秒数 / 每秒输出 token。</p>'
table(['题型']+models,[[kinds[k]]+[str(r['mean_s'])+' / '+str(r['tps']) for r in single if r['kind']==k] for k in list(kinds)[1:-1]])
doc+='<h2>评测口径</h2><p>基座采用 BF16 贪心续写，题后追加“答案：”。API 使用用户消息，温度为 0。ARC 只发文本。九宫格以题号为随机种子揭一格，再选中心，中心已开则选左上。诗经接受全文或完整缺失段。代码在断网只读 Docker 内执行题库断言。图谜、谜语和角色别名采用题库匹配规则。原始回复、用量与耗时保存在各模型 JSONL。API 名称按响应统计，无法独立确认 DeepSeek 具体快照。</p></html>'
Path('report.html').write_text(doc,encoding='utf8')


