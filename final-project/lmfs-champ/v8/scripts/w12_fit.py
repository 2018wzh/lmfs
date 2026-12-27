"""From v8 root with PYTHONPATH=runtime;status/w12deps. Training corpus only."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from lightgbm import LGBMClassifier

rows=list(map(json.loads,Path('status/w12_arc.jsonl').read_text().splitlines()))
assert len(rows)==len({r[1] for r in rows})==3616
assert all(r[1].startswith(('v8_arc_','arc_b01')) for r in rows)
groups=np.array([r[0] for r in rows])
X=np.array([[min(r[2]/1500,3),int(bool(r[4]))] for r in rows])
y=np.array([r[-1] for r in rows])
def metric(p):
    bins=np.minimum(9,(p*10).astype(int))
    return [float(np.mean((p-y)**2)),float(sum(abs((p-y)[bins==i].sum()) for i in range(10))/len(y))]
def train(model,x):
    p=np.zeros(len(y))
    for a,b in GroupKFold(5).split(x,y,groups):
        model.fit(x[a],y[a])
        p[b]=model.predict_proba(x[b])[:,1]
    return model.fit(x,y),metric(p)

def lr(m):
    return dict(intercept=m.intercept_[0],coef=m.coef_[0].tolist())

def tree(n):
    if 'leaf_value' in n:return n['leaf_value']
    assert n['decision_type']=='<='
    return [n['split_feature'],n['threshold'],tree(n['left_child']),tree(n['right_child'])]

prior,p=train(LogisticRegression(),X[:,:1])
logit,l=train(LogisticRegression(C=10),X)
gb,b=train(LGBMClassifier(n_estimators=45,num_leaves=4,min_child_samples=12,n_jobs=1,verbosity=-1,random_state=6101),X)
winner='lr' if l<=b else 'gb'
weights=dict(scope='v8ready/train ARC DSL + consistency CPU only',n=len(y),groups=len(set(groups)),
             oof=dict(prior=p,lr=l,gb=b),prior=lr(prior),winner=winner,
             model=lr(logit) if winner=='lr' else [tree(t['tree_structure']) for t in gb.booster_.dump_model()['tree_info']])
print(weights['oof'],winner,weights['groups'],int(y.sum()),int(X[:,1].sum()))
Path('runtime/harness/calib_weights.json').write_text(json.dumps(weights,allow_nan=False)+'\n')

