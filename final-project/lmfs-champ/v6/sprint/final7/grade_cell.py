"""Quantify paired probability shifts for a single changed digit and an unchanged neighbouring digit."""
from pathlib import Path
import json,hashlib,math,statistics,collections
D=Path(__file__).resolve().parent
def mean(ns):return round(statistics.mean(ns),6)
def stats(groups):
    assert all(len(rows)==2 for rows in groups)
    values=[];both=valid=changed=correct=0;tv=[];shift=[];maxima=[]
    for a,b in groups:
        pair=[a,b]
        for x in pair:
            y=x['truth']['correct'];mass=x.get('mass',0.)
            valid+=int(x.get('decision')is not None)
            correct+=int(x.get('decision')==y)
            values.append(x.get('digits',[0]*10)[y])
            maxima.append(mass)
        both+=int(all(x.get('decision')==x['truth']['correct']for x in pair))
        changed+=int(a.get('decision')!=b.get('decision'))
        if 'digits'in a and 'digits'in b:
            va,vb=a['digits'],b['digits']
            tv.append((sum(abs(x-y)for x,y in zip(va,vb))+abs(a['mass']-b['mass']))/2)
            i,j=[x['truth']['correct']for x in pair]
            if i!=j:shift.append((va[i]-vb[i]+vb[j]-va[j])/2)
    return dict(n=len(values),pairs=len(groups),valid=valid,correct=correct,both=both,top_digit_changed=changed,
                mean_raw_target_probability=mean(values),mean_digit_mass=mean(maxima),mean_tv_with_other=mean(tv),shift_to_correct_digit=mean(shift)if shift else None)
def main():
    src=D/'cell_probs.jsonl';q=json.loads((D/'cell_truth.json').read_bytes())
    samples=list(map(json.loads,src.read_bytes().splitlines()))
    assert len(q)==500 and len(samples)==len({(t['id'],t['arm'])for t in samples})==1500
    assert all('error'not in t and len(t['digits'])==10 and 0<=t['mass']<=1.0001 for t in samples)
    by=collections.defaultdict(lambda:collections.defaultdict(list))
    for t in samples:
        v=q[t['id']];t['truth']=v
        for family in ['all',v['kind']]:by[(family,t['arm'],v['site'])][v['pair']].append(t)
    result={}
    for k,g in sorted(by.items()):
        r=stats(list(g.values()))
        result['_'.join(k)]=r
        if k[0]=='all':print(k,r)
    out=dict(scope='Training-only top-20 probability from QEngine. Missing digits conservatively use zero. Residual mass forms a common other bin. The location is supplied to the teacher, not localized by the model.',results=result,sha=hashlib.sha256(src.read_bytes()).hexdigest())
    (D/'cell_stats.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
