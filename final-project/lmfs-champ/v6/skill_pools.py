"""Fresh paired diagrams and rule-checked program/grid material with source-pinned protective replay."""
import random,json,hashlib,re,tarfile,sys
from collections import defaultdict,Counter
from train_gate import D,V,read,sha,Checks,pp,Tokenizer,SandboxPool
rng=random.Random(612244)
tok=Tokenizer.from_file(str(V/'evidence/candidate_v5_B4E2/model/tokenizer.json'))

def program_records(gate):
    base=read(V/'train.jsonl')
    assert sha(V/'train.jsonl')=='d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301'
    known={r['id']:r for r in base if r['prefix']=='[PROGRAM]'}
    per=defaultdict(list)
    for fn in ['arc_blind_ok','arc_twostep_ok','arc_accepted','arc_compact_ok']:
        for r in read(D/(fn+'.jsonl')):
            per[r['meta']['origin_id']].append(r)
    records=[]
    with SandboxPool(1) as sb:
        for name,models in sorted(per.items()):
            seed=known[name]
            g=[pp.compact_to_grid(v) for v in re.findall(r'(?:输入|输出)：\s*([0-9]+(?:\n[0-9]+)*)',seed['prompt'])]
            pairs=list(zip(g[:-1:2],g[1:-1:2]))
            assert len(pairs)==seed['meta']['n_train_pairs']
            check=sb.run_arc_program(seed['target'],pairs,g[-1],1.5)
            if check['status']!='done' or check.get('passed')!=len(pairs):continue
            target=pp.grid_to_compact(check['test_output'])
            if target.replace('\n','') in gate.ex['arc_grids']:continue
            model=min(models,key=lambda r:len(tok.encode(r['target'],add_special_tokens=False).ids))
            if not model['target'].strip().startswith(('def ','import ','from ')):continue
            accepted=sb.run_arc_program(model['target'],pairs,g[-1],1.5)
            if accepted['status']!='done' or accepted.get('passed')!=len(pairs) or accepted['test_output']!=check['test_output']:continue
            intro='根据输入输出示例推断变换规律。\n--Training Examples--\n'
            prompt=intro+''.join(f'--Example {i}--\nINPUT:\n{json.dumps(x)}\nOUTPUT:\n{json.dumps(y)}\n' for i,(x,y) in enumerate(pairs))+'--Test Input--\n'+json.dumps(g[-1])
            meta=dict(model['meta'],split='train',group_id='arc:'+seed['meta']['family'],verified='demos+test+2')
            r1=dict(model,meta=meta)
            r2=dict(model,id='v6grid_'+name,prefix='[GRID]',prompt=pp.build_arc_grid_prompt(prompt),target=target,meta=meta)
            if all(gate.admit(x,D) for x in (r1,r2)):records.extend([r1,r2])
    return records

def geometry_records(gate):
    folder=D/'diagrams'
    sources=read(folder/'records.jsonl')
    assert len(sources)==308 and len({r['meta']['group_id'] for r in sources})==154
    result=[]
    for r in sources:
        assert r['meta']['split']=='train'
        q=r['prompt'].split('\n')[1]
        direct=dict(r,id=r['id']+'_answer',target=str(r['meta']['answer']),prefix='[MATH]',prompt='[MATH]\n'+q)
        for task in (r,direct):
            if len(tok.encode(task['target'],add_special_tokens=False).ids)>159:continue
            if gate.admit(task,folder):
                result.append(dict(task,image='images/diagram/'+r['image']))
    return result

def build(tag):
    assert tag in ('a4','d1')
    guards=Checks()
    new=program_records(guards) if tag=='a4' else geometry_records(guards)
    primary=new[0]['kind']
    prev=read(D/'pools/p0/train.jsonl')
    assert sha(D/'pools/p0/train.jsonl')=='f9374ae9b20fe7fba821c0d6ad30adeabd014c210a6b3203044f108af98dd70b'
    rng.shuffle(prev)
    anchor=[r for r in prev if r['kind']=='poem' and r['meta'].get('mode')=='context']
    chosen=[r for r in prev if r['kind']!='poem' and r['kind']!=primary]
    if len(chosen)+len(new)>1440:raise ValueError('bad replay budget')
    common=chosen+anchor[:1440-len(chosen)-len(new)]
    for r in common:assert guards.admit(r,V/'s1')
    records=new+common
    assert len(records)==1440 and len({r['id'] for r in records})==len(records)
    assert all(r['meta']['split']=='train' for r in records)
    rng.shuffle(records)
    dest=D/'pools'/tag
    dest.mkdir(exist_ok=True,parents=True)
    out=dest/'train.jsonl'
    data=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records).encode('utf8')
    if out.exists():assert out.read_bytes()==data
    out.write_bytes(data)
    res=dict(n=len(records),tag=tag,prefix=Counter(r['prefix'] for r in records),new=len(new),
        problems=len({r['meta'].get('origin_id',r['meta'].get('image_sha256')) for r in new}),
        sha256=sha(out))
    (dest/'manifest.json').write_text(json.dumps(res,indent=2)+'\n','utf8')
    files={}
    for x in records:
        if not x['image']:continue
        f=D/'diagrams'/x['image'].split('/')[-1] if x['image'].startswith('images/diagram/') else V/'s1'/x['image']
        assert sha(f)==x['meta']['image_sha256'] and '..' not in x['image'] and x['image'].startswith('images/')
        files[x['image']]=f
    archive=D/(tag+'.tgz')
    with tarfile.open(archive,'w:gz',compresslevel=1) as t:
        for k,v in sorted(files.items()):t.add(v,arcname=f'pools/{tag}/'+k)
        for fn in ('manifest.json','train.jsonl'):t.add(dest/fn,arcname=f'pools/{tag}/'+fn)
    print(res,sha(archive),flush=True)
if __name__=='__main__':build(sys.argv[1])
