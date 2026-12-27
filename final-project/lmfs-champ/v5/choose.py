"""Lock the evaluation pair before any of the sequestered questions are opened."""
import json,hashlib,subprocess
from pathlib import Path
from compare import compare

out=Path('qualification')
out.mkdir()
branches={'A3':'arc_only','B4E1':'b4_run/e1','B4E2':'b4_run/e2','B5':'b5_run'}
summary={}
eligible=[]
for tag,branch in branches.items():
    p=Path(branch)
    m=json.load(open(p/'merge.json'))
    assert not m['residual_lora'] and m['comparison']['argmax_rate']==1
    j=compare('arc_only',branch)
    (out/(tag+'.json')).write_text(json.dumps(j,indent=2))
    a=j['candidate']
    per={k:v['b'] for k,v in j['by_kind'].items()}
    score=a['final_points']
    protect=all(per[k]>=j['by_kind'][k]['a']-2 for k in ('poem','code'))
    accept=protect and a['http_400_count']==0 and a['final_p95_ms']<8000
    if accept:eligible.append((score,-a['output_flags']['final_empty'],-a['final_p95_ms'],tag))
    summary[tag]=dict(score=score,correct=sum(per.values()),kinds=per,p95=a['final_p95_ms'],empty=a['output_flags']['final_empty'],review=a['review'],
                      ci=j['cluster_95'],eligible=accept,folder=branch,sha=m['merged']['files']['model.safetensors'])
assert eligible
chosen=max(eligible)[-1]
ref='A3' if chosen!='A3' else 'C3'
if ref=='C3':
    summary[ref]={'folder':'full3_control','sha':json.load(open('full3_control/merge.json'))['merged']['files']['model.safetensors']}
pair={label:{k:summary[tag][k] for k in ('folder','sha')} for label,tag in [('candidate',chosen),('reference',ref)]}
with open('review7/frozen.json','x') as f:json.dump(pair,f,indent=2)
(out/'decision.json').write_text(json.dumps(dict(candidate=chosen,reference=ref,summary=summary),indent=2))
print(chosen,ref,pair,flush=True)
