"""Offline integrity tests for the specific reviewed package and its controlled runs."""
import hashlib,json
from pathlib import Path
from batch60_rules import transform
P=Path(__file__).resolve().parent

def read(p):
    return [json.loads(l) for l in (P/p).read_text('utf8').splitlines()]

def test_intake_hashes_and_boundaries():
    sources=read('incoming/arc_fixed_60/items.jsonl')
    assert len(sources)==60
    manifest=json.loads((P/'extra60/manifest.json').read_text())
    seen={}
    for part in ('train','dev','check'):
        f=P/'extra60'/(part+'.jsonl')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==manifest[part]['sha256']
        for r in read(f):
            assert r['meta']['split']==part
            for k in ('origin_id','group_id'):
                assert seen.setdefault(r['meta'][k],part)==part
            assert 'private_checks' not in r['meta']
            if r['image']:
                assert hashlib.sha256((P/'extra60'/r['image']).read_bytes()).hexdigest()==r['meta']['image_sha256']
    for r in sources:
        assert r['id'] in seen
    assert len({r['meta']['origin_id'] for r in read('extra60/train.jsonl')})==58

def test_program_budget_and_counterexamples():
    lengths={l.split()[0]:int(l.split()[2]) for l in (P/'evidence/extra60/compact.log').read_text().splitlines() if '[PROGRAM]' in l and l.startswith('lm5_')}
    assert len(lengths)==24 and max(lengths.values())<=256
    for r in read('incoming/arc_fixed_60/items.jsonl'):
        if r['kind']!='arc':continue
        n=int(r['id'][-2:])
        m=r['meta']
        for t in m['examples']+m['private_checks']+[{'input':m['test_input'],'output':r['answer']}]:
            assert transform(n,t['input'])==t['output']
        first=m['examples'][0]
        wrong=m['examples'][m['counterexample']-1]
        assert transform(n,first['input'],True)==first['output']
        assert transform(n,wrong['input'],True)!=wrong['output']

def test_matched_arms():
    a=read('only_arc.jsonl')
    c=read('control60/train.jsonl')
    s=read('s3/train.jsonl')
    assert len(c)==len(s)==len(a)==376
    assert sum(x!=y for x,y in zip(c,a))==48
    assert sum(x!=y for x,y in zip(c,s))==94
    for x,y,z in zip(c,a,s):
        assert x['prefix']==y['prefix']==z['prefix']
        assert y==(z if x['kind']=='arc' else x)

def test_scoring():
    for name in ['pilot','full1/e1','full1/e2','full2','full3','full3_control','arc_only']:
        p=P/'evidence'/name
        r=json.loads((p/'dev28/dev_v41_summary.json').read_text())
        j=json.loads((p/'merge.json').read_text())
        assert r['snapshot']=='local_bank_sha256' and len(set(r['unique_ids']))==448
        assert not (r['calib_requests'] or r['locked_holdout_requests'])
        total=sum(v['final_correct']*(15 if k in ('code','cast') else 10) for k,v in r['by_kind'].items() if k!='object')
        assert abs(total/28-r['final_points'])<=1e-7
        assert j['comparison']['argmax_rate']==1 and j['residual_lora']==[]
