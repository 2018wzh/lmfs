"""Prepare preference pairs only where the reason for rejection is an exact verifier mismatch."""
import random,shutil,tarfile,hashlib
from collections import Counter,defaultdict
from train_gate import *
from diagram_facts import ground
from check_long import solve
def build():
    target=D/'pools/preference'
    target.mkdir(parents=True,exist_ok=True)
    rng=random.Random(660305)
    refs=read(D/'pools/a4/train.jsonl')
    assert sha(D/'pools/a4/train.jsonl')=='7fa1e1e2a0e853b6e88b6461c071f25c419179937d7cf881700e50d60037f7ac'
    labels={x['id']:x for x in read(D/'arc_grids.jsonl')}
    gate=Checks()
    parts=defaultdict(list)
    old=read(V/'train.jsonl')
    program={x['id']:x for x in old if x['prefix']=='[PROGRAM]'}
    with SandboxPool(1) as pool:
        for r in refs:
            if r['prefix']!='[GRID]':continue
            rid=r['meta']['origin_id'];y=labels[rid]
            if y.get('finish')!='stop' or not y.get('grid'):continue
            try: bad=pp.grid_to_compact(pp.compact_to_grid(pp.strip_markdown_fences(y['grid'])))
            except (ValueError,TypeError):continue
            label=r['target']
            if bad==label or [len(x) for x in bad.splitlines()]!=[len(x) for x in label.splitlines()]:continue
            # Only one component of the score changes: both sides have the same exact serialization and shape.
            if bad.replace('\n','') in gate.ex['arc_grids']:continue
            ref=program[rid]
            grids=[pp.compact_to_grid(x) for x in re.findall(r'(?:输入|输出)：\s*([0-9]+(?:\n[0-9]+)*)',ref['prompt'])]
            pairs=list(zip(grids[:-1:2],grids[1:-1:2]))
            verified=pool.run_arc_program(ref['target'],pairs,grids[-1],1.5)
            if verified.get('status')!='done' or verified.get('passed')!=len(pairs) or pp.grid_to_compact(verified['test_output'])!=label:continue
            if not gate.admit(r,V):continue
            parts['arc'].append(dict(r,rejected=bad))
    q={x['id']:x for x in read(D/'diagram_long.jsonl')}
    frames=read(D/'diagrams/records.jsonl')
    nums={}
    for r in frames:
        a=q[r['id']]['direct'];t=r['meta']['answer']
        gold=str(t)
        bad=a['text'].strip().rstrip('%')
        if a['reason']!='stop' or not re.fullmatch(r'\d{1,6}(?:\.\d{1,4})?',bad):continue
        if same(t,bad) or abs(len(bad)-len(gold))>1:continue
        if not same(t,solve(r['meta']['family'],ground(r),r['prompt'])):continue
        if not same(float(pp.normalize_numeric_answer(gold)),t):continue
        p='[MATH]\n'+r['prompt'].split('\n')[1]
        pos=dict(r,id='directpair_'+r['id'],target=gold,prefix='[MATH]',prompt=p)
        nums[r['id']]=pos
        if not gate.admit(pos,D/'diagrams'):continue
        parts['math'].append(dict(pos,rejected=bad))
    n=min(96,len(parts['arc']),len(parts['math']))
    n=n//4*4
    if n<64:raise ValueError({k:len(v) for k,v in parts.items()})
    output=[]
    for rows in parts.values():
        rng.shuffle(rows)
        output.extend(rows[:n])
    rng.shuffle(output)
    assert all(r['meta']['split']=='train' and r['target']!=r['rejected'] for r in output)
    p=target/'pairs.jsonl'
    raw=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in output).encode()
    if p.exists():assert p.read_bytes()==raw
    p.write_bytes(raw)
    stats=dict(admitted={k:len(v) for k,v in parts.items()},n=len(output),kinds=Counter(x['kind'] for x in output),
        sha256=sha(p),regime='only_synthetic_and_legacy_training_no_poems')
    (target/'manifest.json').write_text(json.dumps(stats,indent=2)+'\n','utf8')
    print(stats)
    with tarfile.open(D/'pref.tgz','w:gz',compresslevel=1) as z:
        z.add(p,arcname='pools/preference/pairs.jsonl')
        for r in output:
            if r['image']:
                img=D/'diagrams'/r['image']
                assert img.parent==D/'diagrams' and sha(img)==r['meta']['image_sha256']
                z.add(img,arcname='pools/preference/'+r['image'])
    print(sha(D/'pref.tgz'))
if __name__=='__main__':build()
