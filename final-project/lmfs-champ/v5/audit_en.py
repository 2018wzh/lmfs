"""Admit English variants after independent visual CALC and frozen checks."""
import json,math,re,sys
from pathlib import Path
from collections import Counter
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from harness.sandbox import SandboxPool
from contracts import prompt_protocol as pp
from train.build_v4_dataset import vd,hit,exclusions,PINNED,v3
raw=here.parent/'datasets/v4_raw'
idx=raw/'bank52_exclusion_hashes.json'
assert v3.file_sha256(idx)==PINNED['v4_raw/bank52_exclusion_hashes.json']
ex=exclusions(json.loads(idx.read_text('utf8')))
ph,ih,ng=vd.load_eval_fingerprints()
assert ph and ih and ng
def load(name):
    return [json.loads(s) for s in (here/name).read_text('utf8').splitlines()]
assert v3.file_sha256(here/'train.jsonl')=='d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301'
byid={r['id']:r for r in load('train.jsonl') if r['prefix']=='[MATH]'}
teacher={r['id']:r for r in load('teacher.jsonl')}
accepted=[]
stats=Counter()
ids,pt=set(),set()
def nums(s):
    return sorted(re.findall(r'\d+(?:\.\d+)?',s))
with SandboxPool(1) as pool:
    for x in load('en_solutions.jsonl'):
        r=byid[x['id']]
        en=x['en'].strip()
        assert en==teacher[r['id']]['en'].strip()
        if x['finish']!='stop' or not x['code']:
            stats['truncated']+=1
            continue
        code=re.sub(r'\A\x60{3}(?:python|py)?\s*|\s*\x60{3}\Z','',x['code'].strip()).strip()
        res=pool.eval_math_calc(code,1.5)
        try:
            ok=res['status']=='done' and math.isclose(float(res['result']),float(r['target']),rel_tol=1e-6,abs_tol=1e-6)
        except (TypeError,ValueError,KeyError):
            ok=False
        if not ok:
            stats['wrong_or_invalid']+=1
            continue
        if nums(en)!=nums(r['prompt']) or re.search(r'[\u4e00-\u9fff]|\x60|<\||the answer is|solution:',en,re.I) or len(en.split())<4:
            stats['translation_flag']+=1
            continue
        pair=[]
        for prefix,prompt,target in [('[MATH]','[MATH]\n'+en,r['target']),('[CALC]',pp.build_math_calc_prompt(en),code)]:
            meta=dict(r['meta'],origin_id=r['id'],v5_verified=True,subtask=prefix)
            y=dict(r,id=r['id']+'_en_'+prefix[1:-1],meta=meta,prefix=prefix,prompt=prompt,target=target)
            if hit(y,ex) or vd.validate_record(y,1,raw,ph,ng,ids,pt,eval_image_hashes=ih):break
            pair.append(y)
        if len(pair)!=2:
            stats['excluded']+=1
            continue
        accepted.extend(pair)
        stats['admitted_pairs']+=1
stats['missing_translation']=sum('en' not in teacher[k] for k in byid)
assert stats.total()==len(byid) and accepted, stats
path=here/'en.jsonl'
path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in accepted),encoding='utf8',newline='\n')
report=dict(english=stats,sha256=v3.file_sha256(path),rows=len(accepted))
for kind in ('picture','math'):
    batch=[r for r in teacher.values() if r['kind']==kind]
    report[kind]=dict(n=len(batch),**{k:sum(bool(x.get(k)) for x in batch) for k in ['error','correct','en_correct','text_correct']})
(here/'teacher_audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(report)
