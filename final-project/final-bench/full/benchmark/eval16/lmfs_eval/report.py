import csv
import json
from pathlib import Path
from collections import defaultdict
from statistics import mean
from math import ceil

def write_csv(path,rows,fields=None):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stats(rows):
    n=len(rows)
    graded=sum(r['status'] in ('correct','wrong') for r in rows)
    correct=sum(r['status']=='correct' for r in rows)
    timed=sum(r['status']=='correct' and not r['late'] for r in rows)
    lat=sorted(r['seconds'] for r in rows if r['seconds'] is not None and r['status'] in ('correct','wrong','review'))
    calls=[c for r in rows for c in r['calls']]
    review=sum(r['status']=='review' for r in rows)
    possible=sum(r['status']=='review' and not r['late'] for r in rows)
    return dict(n=n,graded=graded,correct=correct,timed_correct=timed,
        wrong=sum(r['status']=='wrong' for r in rows),review=review,
        errors=sum(r['status']=='error' for r in rows),skip=sum(r['status']=='skip' for r in rows),
        hard_timeout=sum(r['status']=='timeout' for r in rows),
        late_return=sum(r['late'] and r['status'] in ('correct','wrong','review') for r in rows),
        timeout_rate=round(sum(r['status']=='timeout' or (r['late'] and r['status'] in ('correct','wrong','review')) for r in rows)/n,5),
        coverage=round(graded/n,5),
        accuracy_graded=round(correct/graded,5) if graded else '',
        raw_confirmed=round(correct/n,5),timed_confirmed=round(timed/n,5),
        timed_if_all_pending_pass=round((timed+possible)/n,5),
        help_count=sum(r['helped'] for r in rows),latency_n=len(lat),
        mean_s=round(mean(lat),4) if lat else '',p95_s=round(lat[ceil(.95*len(lat))-1],4) if lat else '',
        requests=len(calls),usage_missing=sum('total_tokens' not in c.get('usage',{}) for c in calls),
        reported_tokens=sum(c.get('usage',{}).get('total_tokens',0) for c in calls))


def summarize(out,rows,verdicts=None):
    out=Path(out)
    rows=[dict(r) for r in rows]
    if not rows:raise ValueError("没有已完成记录")
    by_id={r['id']:r for r in rows}
    if len(by_id)!=len(rows):raise ValueError("题目编号重复")
    m=json.loads((out/'run.json').read_text(encoding='utf8'))
    if any(r.get('run_id')!=m.get('run_id') for r in rows):
        raise ValueError('记录与运行编号不一致')
    if verdicts:
        reviewed=set()
        with Path(verdicts).open(encoding='utf-8-sig') as f:
            for v in csv.DictReader(f):
                if not v['verdict'].strip():continue
                i=v['id']
                if i not in by_id or by_id[i]['kind']=='object' or v.get('run_id')!=by_id[i]['run_id'] or i in reviewed or by_id[i]['status'] not in ('correct','wrong','review') or v['verdict'] not in ('correct','wrong'):
                    raise ValueError('复核条目错误 '+i)
                reviewed.add(i)
                by_id[i].update(status=v['verdict'],reason='manual')
    groups=defaultdict(list)
    for r in rows:
        for kind in (r['kind'],'ALL' if r['kind']!='object' else None):
            if kind is not None:
                groups[(r['scenario'],kind)].append(r)
    table=[]
    for (scenario,k),rs in groups.items():
        line={'scenario':scenario,'kind':k,**stats(rs)}
        line.update(object_mean_turns='',object_unresolved='',object_turn_timeouts='',object_net='')
        if k=='object':
            done=[r for r in rs if 'outcome' in r]
            line.update(object_mean_turns=round(mean(len(r['turns']) for r in done),2) if done else '',
                        object_unresolved=sum(r['outcome']=='unresolved' for r in done),
                        object_turn_timeouts=sum(r['turn_timeouts'] for r in done),
                        object_net=sum(r['object_net'] for r in done))
        table.append(line)
    write_csv(out/'summary.csv',table)
    if not (out/'review.csv').exists():
        fields=['run_id','id','status','reason','verdict']
        write_csv(out/'review.csv',[{k:r.get(k,'') for k in fields} for r in rows
                  if r['kind']!='object' and r['status'] in ('correct','wrong','review')],fields)
    with (out/'errors.jsonl').open('w',encoding='utf8') as f:
        for r in rows:
            if r['status']!='correct' or r['late']:
                f.write(json.dumps(r,ensure_ascii=False)+'\n')
    lines=['# LMFS 离线评测', '',f"运行 {m['provider']} / {m['model']} · {m['agent']} · {m['mode']}",
        f"状态 {m['status']}，已发起 {m['requests']} 次请求。",
        f"题库 {', '.join(m['banks'])}，已记录 {len(rows)} / {m['planned']} 条。"
        +('**未完成，请勿作为完整结果汇报。**' if len(rows)!=m['planned'] else ''),
        '人工复核已合并。' if verdicts else '原始自动判定，待核项未算对。',
        '','| 场景 | 题型 | 总数 | 已判对 | 限时对 | 待核 | 出错 | 跳过 | 超时含迟答 | P95 秒 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for v in table:
        lines.append('| '+' | '.join(map(str,[v['scenario'],v['kind'],v['n'],v['correct'],v['timed_correct'],
                     v['review'],v['errors'],v['skip'],v['hard_timeout']+v['late_return'],v['p95_s']]))+' |')
    lines+=['','每种场景单独统计。ALL 不含猜物。可判率、已确认答对下界和 Token 记录详见 summary.csv。'
            '本次为单题诊断，不推算双人胜率。延迟只统计有输出的作答阶段，不含预览、抢答及人工判题。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return table
