"""Descriptive statistics on new hidden features only. No model prediction, fitting or Dev inputs."""
from pathlib import Path
import zipfile,json,hashlib,statistics,collections
import numpy as np
D=Path(__file__).resolve().parent
def h(b):return hashlib.sha256(b).hexdigest()
def text_matrix(upper,n):
    i,j=np.triu_indices(n,1)
    assert len(i)==len(upper)
    x=np.eye(n,dtype=float)
    x[i,j]=upper;x[j,i]=upper
    return x
def visual_matrix(z):
    a=z.astype(float)
    a/=np.linalg.norm(a,axis=-1,keepdims=True)
    return a@a.T
def main():
    base=D/'h75';f=base/'features.npz'
    assert h(f.read_bytes())=='0537df8a32442ff87927adc2d156f53ff32e30f155e00a628d8d86cceb7586a8'
    with zipfile.ZipFile(base/'teacher_inputs.zip')as z:items=json.loads(z.read('rows.json'))
    refs={h(t['id'].encode()):t for t in map(json.loads,(D/'grids/truth.jsonl').read_bytes().splitlines())}
    q=[refs[r['key']]for r in items]
    n=len(q);assert n==250
    deps=collections.defaultdict(list)
    for i,r in enumerate(q):
        assert json.loads(items[i]['reader'][1])==r['cells']
        deps[r['group']].append(i)
    assert len(deps)==125 and all(len(x)==2 for x in deps.values())
    for i,j in deps.values():
        assert (np.array(q[i]['cells'])!=np.array(q[j]['cells'])).sum()==1
        assert q[i]['answer']!=q[j]['answer']
    key=lambda r:(r['kind'],len(r['cells']),len(r['cells'][0]))
    mats={}
    with np.load(f,allow_pickle=False)as a:
        for i,layer in enumerate([13,27]):mats['vision_'+str(layer)]=visual_matrix(a['visual'][:,i,:])
        for j,arm in enumerate(['reader','script']):
            for i,layer in enumerate([20,36]):mats[arm+'_'+str(layer)]=text_matrix(a['language'][j,i],n)
    summaries={}
    for name,m in mats.items():
        assert np.isfinite(m).all()
        rows=[]
        for idx,r in enumerate(q):
            partner=next(j for j in deps[r['group']]if j!=idx)
            valid=[j for j,v in enumerate(q)if key(v)==key(r)and v['group']!=r['group']]
            if not valid:continue
            scores=m[idx,valid];match=m[idx,partner]
            rows.append(dict(family=r['kind'],similarity=float(match),other=float(scores.mean()),
                        better=float((scores<match).mean()),top1=float((scores<match).all()),ties=float((scores==match).mean())))
        def summarize(rr):
            return dict(n=len(rr),**{k:round(statistics.mean(x[k]for x in rr),6) for k in ('similarity','other','better','top1','ties')})
        summaries[name]=dict(all=summarize(rows),by_kind={k:summarize([t for t in rows if t['family']==k])for k in sorted(set(t['family']for t in rows))})
        print(name,summaries[name]['all'])
    report=dict(scope='Pair identification within a fixed family and grid shape. Each direction counts once. Relations can reflect layout, lettering or response form. Correct action on a changed cell cannot be inferred from high pair similarity.',
      samples=250,pairs=125,sha=h(f.read_bytes()),measure='Text is the pooled centered cosine. Vision is the cosine over the 120 within-image pair similarities.',summaries=summaries)
    (D/'feature_stats.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
