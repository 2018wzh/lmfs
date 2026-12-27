import csv,json,statistics
from pathlib import Path
from collections import Counter
import pandas as pd
models=['Qwen3.5-4B-Base','gemma-3-4b-pt','ecnu-plus','ecnu-max']
kinds=['arc','picture','poem','riddle','math','code','cast','object']
base=Path('.')
summary=pd.read_csv('summary-unified-strict.csv')
details=pd.read_csv('details-unified-strict.csv',keep_default_na=False)
assert len(details)==3328
prior=pd.read_csv('details-final.csv',keep_default_na=False)
accepted=set()
for row in prior.itertuples():
    if row.review_result=='accepted_equivalent':
        accepted.add((row.model,row.id,row.answer.strip()))
details['review_result']=[('accepted_equivalent' if (r.model,r.id,r.answer.strip()) in accepted and r.status=='review' else r.status) for r in details.itertuples()]
# Supplement exact prior-reviewed outputs with a separately reviewed whitelist.
whitelist=Path('unified-manual-accepted.txt')
if whitelist.exists():
    extra={tuple(line.strip().split(' ',1)) for line in whitelist.read_text(encoding='utf-8-sig').splitlines() if line.strip()}
    assert extra <= {(r.model,r.id) for r in details.itertuples() if r.status=='review'}
    details.loc[[((r.model,r.id) in extra) for r in details.itertuples()],'review_result']='accepted_equivalent'
details['prompt_version']='unified-v2'
details['hardware']=details.model.map({models[0]:'NVIDIA H800 PCIe',models[1]:'NVIDIA H800 PCIe',models[2]:'ECNU API',models[3]:'ECNU API'})
details['empty_output']=details.answer.map(lambda a:not a.removeprefix("'").strip())
for index,row in summary.iterrows():
    group=details[(details.model==row.model)&((details.kind==row.kind) if row.kind in kinds else ((details.kind!='object') if row.kind=='ALL7' else True))]
    assert len(group)==row.n
    reviewed=int(group.review_result.isin(['correct','accepted_equivalent']).sum())
    summary.loc[index,'review_accepted']=reviewed-row.correct
    summary.loc[index,'reviewed_accuracy_pct']=round(reviewed*100/row.n,2)
    summary.loc[index,'empty_output']=int(group.empty_output.sum())
    summary.loc[index,'hardware']=group.hardware.iloc[0]
single=[]
for m in models:
    f=m+('-unified.jsonl' if m.startswith('ecnu') else '-unified-single.jsonl')
    rows=[json.loads(l) for l in Path(f).read_text(encoding='utf8').splitlines() if l.strip()]
    rows=[r for r in rows if r['id'].startswith('01-')]
    assert len(rows)==16
    for k in kinds:
        g=[r for r in rows if r['kind']==k]
        assert len(g)==2
        single.append(dict(model=m,kind=k,mean_s=round(statistics.mean(r['seconds'] for r in g),3),tps=round(sum(r['tokens'] for r in g)/sum(r['seconds'] for r in g),2),peak_GiB=round(max(r['peak'] for r in g)/2**30,3) if 'peak' in g[0] else 'NA'))
summary.to_csv('summary-unified.csv',index=False,encoding='utf-8-sig')
details.to_csv('details-unified.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(single).to_csv('single-unified.csv',index=False,encoding='utf-8-sig')
print('Validated',len(details),'rows')
