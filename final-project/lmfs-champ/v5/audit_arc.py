"""Validate blind Qwen4 ARC solutions against known training programs on extra grids."""
import json,sys,re,hashlib
from pathlib import Path
from collections import Counter
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from train.build_v4_dataset import vd,v3,hit,exclusions,PINNED
from harness.sandbox import SandboxPool
from contracts import prompt_protocol as pp
raw=here.parent/'datasets/v4_raw'
idx=raw/'bank52_exclusion_hashes.json'
assert v3.file_sha256(idx)==PINNED['v4_raw/bank52_exclusion_hashes.json']
ex=exclusions(json.loads(idx.read_text('utf8')))
ph,ih,ng=vd.load_eval_fingerprints()
assert ph and ih and ng
def load(p):
    return [json.loads(s) for s in (here/p).read_text('utf8').splitlines()]
rows=load('train.jsonl')
tasks={r['id']:r for r in rows if r['prefix']=='[PROGRAM]'}
gold={r['id'].removesuffix('_grid'):pp.compact_to_grid(r['target']) for r in rows if r['prefix']=='[GRID]'}
guided='--guided' in sys.argv
tag='arc_guided' if guided else 'arc'
answers={r['id']:r for r in load('arc_guided.jsonl' if guided else 'arc_teacher.jsonl')}
assert tasks.keys()==answers.keys()
out=[]
stats=Counter()
ids,pt=set(),set()
with SandboxPool(1) as pool:
    for key,r in tasks.items():
        x=answers[key]
        if not x['code'] or x['finish']!='stop':
            stats['empty_or_truncated']+=1
            continue
        code=re.sub(r'\A\x60{3}(?:python|py)?\s*|\s*\x60{3}\Z','',x['code'].strip()).strip()
        grids=[pp.compact_to_grid(v) for v in re.findall(r'(?:输入|输出)：\s*([0-9]+(?:\n[0-9]+)*)',r['prompt'])]
        if len(grids)!=r['meta']['n_train_pairs']*2+1:
            stats['parse_failed']+=1
            continue
        pairs=list(zip(grids[:-1:2],grids[1:-1:2]))
        test=grids[-1]
        def run(src,grid):
            res=pool.run_arc_program(src,pairs,grid,1)
            return res.get('test_output') if res['status']=='done' else None
        pred=run(code,test)
        if pred is None:
            stats['failed_examples']+=1
            continue
        ref=run(r['target'],test)
        if ref!=pred or (key in gold and gold[key]!=pred):
            stats['failed_test']+=1
            continue
        variants=[test[::-1],[a[::-1] for a in test],list(map(list,zip(*test))),test[1:]+test[:1]]
        checked=[]
        for g in variants:
            if g in checked or g==test or any(g==a for a,b in pairs):continue
            expected=run(r['target'],g)
            if expected is None:continue
            if run(code,g)!=expected:break
            checked.append(g)
            if len(checked)==2:break
        if len(checked)<2:
            stats['variant_rejected']+=1
            continue
        prompt='根据输入输出示例推断变换规律。\n--Training Examples--\n'
        for i,(a,b) in enumerate(pairs):
            prompt+=f'--Example {i}--\nINPUT:\n{json.dumps(a)}\nOUTPUT:\n{json.dumps(b)}\n'
        prompt+='--Test Input--\n'+json.dumps(test)
        row=dict(r,id=key+'_q4blind',prompt=pp.build_arc_program_prompt(prompt),target=code,meta=dict(family=r['meta']['family'],source='q4_blind',origin_id=key))
        if guided:
            row['id']=key+'_q4guided'
            row['meta']['source']='q4_rule_guided'
        if hit(row,ex) or vd.validate_record(row,1,raw,ph,ng,ids,pt,eval_image_hashes=ih):
            stats['excluded']+=1
            continue
        out.append(row)
        stats['matched_two_variants']+=1
p=here/(tag+'.jsonl')
p.write_text(''.join(json.dumps(y,ensure_ascii=False)+'\n' for y in out),'utf8',newline='\n')
report=dict(counts=stats,sha256=v3.file_sha256(p),n=len(tasks),admitted=len(out))
(here/(tag+'_audit.json')).write_text(json.dumps(report,indent=2),'utf8')
print(report)
