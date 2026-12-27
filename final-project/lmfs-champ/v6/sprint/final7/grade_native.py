"""Synthetic/training-side native behavior. Never consume official items or send a label to a model."""
from pathlib import Path
import collections,statistics,json,hashlib,sys
from decimal import Decimal,InvalidOperation
D=Path(__file__).resolve().parent
def fhash(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def same(a,b):
    try:return bool(a)and Decimal(a)==Decimal(str(b))
    except (InvalidOperation,ValueError,TypeError):return False
def ref():
    labels=json.loads((D/'native_audit_truth.json').read_bytes())
    assert len(labels)==45 and collections.Counter(t['action']for t in labels.values())=={x:5 for x in 'ABCDEFGHI'}
    labels.update({k:dict(answer=x['value'])for k,x in json.loads((D/'early_truth.json').read_bytes()).items()})
    labels.update({r['id']:dict(answer=r['meta']['answer'])for r in map(json.loads,(D.parent/'transfer_math/records.jsonl').read_bytes().splitlines())})
    labels.update({'toy_'+str(n):dict(answer=2*n+7)for n in range(1,17)})
    return labels
def cohort(tag):
    f=D/(tag+'.jsonl');cfg=json.loads((D/(tag+'.finish.json')).read_bytes())
    assert cfg['sha']==fhash(f)
    r=list(map(json.loads,f.read_bytes().splitlines()))
    labels=ref()
    early=json.loads((D/'early_truth.json').read_bytes())
    groups=collections.defaultdict(list)
    methods=set(t['method']for t in r)
    assert len(r)==len({(x['id'],x['method'])for x in r}) and len({x['id']for x in r})==cfg['n']==93
    assert len(r)==len(methods)*cfg['n']
    for x in r:
        key=x['id'];y=labels[key];x['ok']=same(x['answer'],y['answer'])
        if x['after_view']:
            assert x['first_active']and x['resumed'] and x['forwarded']and x['state']=='closed'
            assert x['view_sha']and x['view_sha']!=x['original_sha']and x['action']in 'ABCDEFGHI'
            assert x['thought_tokens']>0 and x['answer_tokens']>0 and x['continuation']!=x['preview']
        for name in ('all',('placement'if 'action'in y else 'simple'if key in early else 'diagrams')):
            groups[(name,x['method'])].append(x)
    out={}
    for (name,method),items in groups.items():
        d=dict(n=len(items),hit=sum(v['ok']for v in items),numeric=sum(bool(v['answer'])for v in items),
               closed=sum(x['state']=='closed'for x in items),dual_closed=sum(v['after_view']for v in items),
               correctly_located=sum(bool(x['action'])and labels[x['id']].get('action')==x['action']for x in items)if name=='placement'else None,
               skipped=sum(v['action']=='X'for v in items),actions=collections.Counter(v['action']or 'no_action'for v in items),
               state=collections.Counter(x['state']for x in items),mean_ms=round(statistics.mean(v['milliseconds']for v in items),3))
        out[name+'_'+method]=d
    if 'free'in methods and 'plain'in methods:
        a={x['id']:x for x in groups['all','plain']}
        v=groups['all','free']
        out['paired']=dict(won=sum(t['ok']and not a[t['id']]['ok']for t in v),lost=sum(not t['ok']and a[t['id']]['ok']for t in v),
           both=sum(t['ok']and a[t['id']]['ok']for t in v),on_requested=sum(t['after_view']for t in v))
    print(tag,'n hit closed dual location')
    for k,v in sorted(out.items()):
        if k.startswith(('all','placement','diagrams')):print(k,*[v[x]for x in ('n','hit','closed','dual_closed','correctly_located')])
    print(out.get('paired'))
    return dict(model=cfg['weight'],sha=cfg['sha'],counts=out)
def initial(tag):
    rows=list(map(json.loads,(D/(tag+'.pilot.jsonl')).read_bytes().splitlines()))
    labels=ref()
    out={}
    for mode in ('raw','template_off','template_on'):
        for visual in (True,False):
            a=[v for v in rows if v['method']==mode and v['visual']==visual]
            out[mode+('_image' if visual else '_text')]=dict(n=len(a),closed=sum(v['closed_nonempty']for v in a),
                truncated=sum(v['finish']=='length'for v in a),hit=sum(same(v['answer'],labels[v['id']]['answer'])for v in a))
    return out
if __name__=='__main__':
    result=dict(scope='The 45 held-aside synthetic placement images move a printed expression. 48 additional drawings come from two diagnostic suites. Partial closure is a failure. A two-image continuation must preserve the emitted prefix, have an actual second image and return non-empty student steps followed by a generated closing token and a non-empty answer.',
      initial={t:initial(t)for t in ('npmb2','npvh2')},paired={t:cohort(t)for t in sys.argv[1:]})
    (D/('native_'+('_'.join(sys.argv[1:]))+'.json')).write_text(json.dumps(result,indent=2))
