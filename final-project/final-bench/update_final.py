import csv, json, math, statistics, collections
from pathlib import Path
from cases import cases
def valid_grid(x):
    return isinstance(x,list) and bool(x) and isinstance(x[0],list) and bool(x[0]) and all(isinstance(r,list) and len(r)==len(x[0]) and all(type(v) is int and 0<=v<=9 for v in r) for r in x)
models=['Qwen3.5-4B-Base','gemma-3-4b-pt','ecnu-plus','ecnu-max']
kinds=['arc','picture','poem','riddle','math','code','cast','object']
cards={t['id']:c for t,c in cases()}
def read_csv(path):
    return list(csv.DictReader(open(path,encoding='utf-8-sig')))
def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf8').splitlines()]
def write_csv(path,rows):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
original={(r['model'],r['id']):r for r in read_csv('details-reviewed.csv')}
audit={(r['model'],r['id']):r for r in read_csv('format-audit.csv')}
summary=[]; details=[]; single=[]
for m in models:
    old=read_jsonl(m+'.jsonl')
    arc=read_jsonl(m+'-arc-constrained.jsonl')
    assert len(arc)==104 and len({r['id'] for r in arc})==104
    new=[r for r in old if r['kind']!='arc']+arc
    assert len(new)==832 and {r['id'] for r in new}==set(cards)
    for r in new:
        k=r['kind']; p=original[m,r['id']].copy()
        if k=='arc':
            try:
                matrix=json.loads(r['answer'])
                valid=valid_grid(matrix)
                correct=valid and matrix==json.loads(cards[r['id']]['reference'])
            except (ValueError,TypeError):valid=False;correct=False
            p.update(status='correct' if correct else 'wrong',reason='match' if correct else ('mismatch' if valid else 'matrix_format'),review_result='correct' if correct else 'wrong',tokens=r['tokens'],seconds=r['seconds'],batch=r['batch'],peak_bytes=r.get('peak',''),finish=r.get('finish',''),answer="'"+r['answer'])
        p['prompt_version']='reinforced-json' if k=='arc' else 'original'
        a=audit.get((m,r['id']),{})
        p['format_audit']=a.get('wrapper','')
        p['recoverable_output']=a.get('recovered','False')
        details.append(p)
        r['status']=p['status']
        r['review_result']=p['review_result']
        r['recoverable']=p['recoverable_output']=='True' and p['review_result'] not in ('correct','accepted_equivalent')
    for k in kinds+['ALL7','ALL8']:
        g=[r for r in new if k==r['kind'] or k=='ALL8' or (k=='ALL7' and r['kind']!='object')]
        n=len(g); ok=sum(r['status']=='correct' for r in g);reviewed=sum(r['review_result'] in ('correct','accepted_equivalent') for r in g)
        times=sorted(r['seconds'] for r in g);toks=sum(r['tokens'] for r in g);peak=max(r.get('peak',0) for r in g)
        extra=sum(r['recoverable'] for r in g)
        summary.append(dict(model=m,kind=k,n=n,correct=ok,review=sum(r['status']=='review' for r in g),accuracy_pct=round(ok*100/n,2),p50_s=round(statistics.median(times),3),p95_s=round(times[math.ceil(.95*n)-1],3),mean_tokens=round(toks/n,2),tokens_per_request_second=round(toks/sum(times),2),batch_tps=round(toks/sum(r['seconds']/r['batch'] for r in g),2) if peak else '',peak_GiB=round(peak/2**30,3) if peak else 'NA',reserved_GiB=round(max(r.get('reserved',0) for r in g)/2**30,3) if peak else 'NA',review_accepted=reviewed-ok,reviewed_accuracy_pct=round(reviewed*100/n,2),recoverable_additional=extra,diagnostic_accuracy_pct=round((reviewed+extra)*100/n,2)))
    sample=([r for r in new if r['id'].startswith('01-')] if m.startswith('ecnu') else [r for r in read_jsonl(m+'.single.jsonl') if r['kind']!='arc']+read_jsonl(m+'-arc-single.jsonl'))
    for k in kinds:
        g=[r for r in sample if r['kind']==k];assert len(g)==2
        single.append(dict(model=m,kind=k,mean_s=round(statistics.mean(r['seconds'] for r in g),3),tps=round(sum(r['tokens'] for r in g)/sum(r['seconds'] for r in g),2),peak_GiB=round(max(r['peak'] for r in g)/2**30,3) if 'peak' in g[0] else 'NA'))
write_csv('summary-final.csv',summary)
write_csv('details-final.csv',details)
write_csv('single-final.csv',single)
print('Validated',len(details),'rows and',len(single),'sample summaries')

