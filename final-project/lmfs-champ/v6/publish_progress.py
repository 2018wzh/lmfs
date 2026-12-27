"""Generate an internal evidence table from completed Dev results only."""
from pathlib import Path
import json,sys
base=Path(__file__).resolve().parent
root=base.parents[1]
rows={}
weights={'poem':10,'math':10,'arc':10,'cast':15,'picture':10,'code':15,'riddle':10}
for fp in [base/'bases.json',*sorted(base.glob('phase_*.json'))]:
    snapshot=json.loads(fp.read_text('utf8'))
    for tag,record in snapshot.items():
        s=record.get('summary') or record.get('dev28/dev_v41_summary.json')
        if not s: continue
        assert s['total']==448 and len(set(s['unique_ids']))==448 and s['snapshot']=='local_bank_sha256'
        assert not s['locked_holdout_requests'] and not s['calib_requests'] and s['independent_total']==392
        data={k:s['by_kind'][k]['final_correct'] for k in weights}
        assert all(s['by_kind'][k]['count']==56 for k in weights)
        score=sum(weights[k]*n for k,n in data.items())/28
        assert abs(score-s['final_points'])<1e-7
        stats=record.get('delta') or record.get('vs_b4.json')
        assert stats and abs(score-stats['candidate']['final_points'])<1e-7
        lo,hi=stats['cluster_95']
        valid=s['http_400_count']==0 and not s['error_tag_counts'].get('BACKEND_ERROR') and not s['error_tag_counts'].get('TIMEOUT')
        valid=valid and data['poem']>=30 and data['code']>=42 and s['final_p95_ms']<8000
        mode='路由对照' if tag.startswith('route') or tag.endswith('_route') else '候选' if valid else '诊断'
        if tag in ('ref_b4','ref_a3'):mode='参照'
        rows[tag]=dict(score=score,counts=data,ci=(lo,hi),status=mode,empty=s['output_flags']['final_empty'],p95=s['final_p95_ms']/1000,review=s['review'],file=fp.name)
all_runs=sorted(rows.items(),key=lambda item:-item[1]['score'])
ordered=[item for item in all_runs if not item[0].startswith('p305')]
full=[item for item in all_runs if item[0].startswith('p305')]
top=next((x for x in ordered if x[1]['status']=='候选'),None)
page=['# V6 已完成的七科实验','','## 保持原篇目隔离的版本','']
if top:
    t,d=top
    gap=round((110-d['score'])*28)
    page+=[f"当前完成的普通 BF16 候选中，**{t} 为 {d['score']:.2f}/160**，共答对 {sum(d['counts'].values())}/392。"+(f"距离每套 110 分还差 {gap} 个原始计分点。" if gap>0 else "已在开发集达到冲刺线。")+"这是开发集选模记录，通过完整交付验收前保留 V5 回退。",'']
page+=['同一本地版 Dev 28，每科 56 题。只计算首次独立作答。表中区间是相对 B4E2 历史同版分数 90.36 的按套配对重采样结果，未校正多次选模。角色采用规定的两格输入。','',
'| 实验 | 七科 | 诗经 | 数学 | ARC | 角色 | 看图 | 代码 | 谜语 | 空答 | P95 秒 | 分差 95% 区间 | 用途 |',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
for t,d in ordered:
    a,b=d['ci']
    page.append(f"| [{t}](lmfs-champ/v6/{d['file']}) | {d['score']:.2f} | "+' | '.join(map(str,d['counts'].values()))+f" | {d['empty']} | {d['p95']:.2f} | {a:+.2f} 至 {b:+.2f} | {d['status']} |")
page+=['','## 另列的 P305 公开全集记忆版','',
'此组将公开的 305 篇正文全部列为参数记忆训练素材。诗经项目衡量已见正文的闭卷召回，不能据此宣称对未见篇目的泛化。未使用评测题面或其挖空答案作为新增监督。其余六科仍按相同口径计分。[逐篇覆盖清单](lmfs-champ/v6/pools/p305/coverage.json)','']
if not full:
    page.append('本组尚无完整七科结果。')
else:
    leader=next(((t,d) for t,d in full if d['status']=='候选'),None)
    if leader:
        t,d=leader
        page += [f"全集版当前领先的普通权重为 **{t}，{d['score']:.2f}/160**。七科答对 {sum(d['counts'].values())}/392，诗经 {d['counts']['poem']}/56。",""]
    page+=['| 实验 | 七科 | 诗经 | 数学 | ARC | 角色 | 看图 | 代码 | 谜语 | 空答 | P95 秒 | 用途 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for t,d in full:
        page.append(f"| [{t}](lmfs-champ/v6/{d['file']}) | {d['score']:.2f} | "+' | '.join(map(str,d['counts'].values()))+f" | {d['empty']} | {d['p95']:.2f} | {d['status']} |")
page+=['','## 读表说明','',
'- ref_b4 与 ref_a3 是两份旧权重复测。P0 与 P1 分别使用正序和倒句训练。P2 增加从片段回忆全文的任务。M0 和 M1 仅替换数学脚本监督。C1 增加单一作品的动漫角色素材。mix35 是两份适配器增量按比例合并。',
'- 无策略后缀的版本沿用 V5 统一评测。direct、reverse、k4 和 vote 使用阶段版并行策略。anchor 增加片段回忆，guard 单独测试数学冲突裁决。不同策略之间的分差不能直接归因为训练效果。',
'- P95 一列包含 448 条日志，另有按七科 392 条单算的[时间分析](V6_TIMING.md)。多适配器用于能力对照，不计入普通 BF16 候选。得分按未四舍五入的数值排名。',
'- 候选要求没有 HTTP 400、后端错误或超时，P95 小于 8 秒，诗经和代码相对 B4E2 分别最多退 2 题。此处是初筛，未包含猜物净分、协议对打、正式目标卡或独立盲测。',
'- [执行计划](V6_PLAN.md) · [运行记录](lmfs-champ/v6/RUNBOOK.md) · [数据核验与来源](lmfs-champ/v6/DATA_SOURCES.md) · [V5 回退](V5_DELIVERY.md)']
dest=root/'V6_PROGRESS.md'
tmp=dest.with_suffix('.tmp.md')
tmp.write_text('\n'.join(page)+'\n','utf8')
tmp.replace(dest)
print(len(all_runs),'experiments',{'BF16 isolated':top[0] if top else None,
     'BF16 public':leader[0] if full and leader else None,
     'routing control':next((t for t,d in all_runs if d['status']=='路由对照'),None)},dest)
