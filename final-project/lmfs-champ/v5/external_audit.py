"""Revalidate Qwen4 text additions, keeping only private-entity-safe rows."""
from pool import *
from harness.sandbox import SandboxPool
from train.build_v4_dataset import normalize_replay
import tarfile,ast
gate=Gate(HERE/'q4_text')
facts=ROOT/'experiments/object20'
reserved=v3.load_object_target_set(facts/'unseen_targets_48.json')|v3.get_unseen_12_target_set()|v3.load_object_target_set(facts/'object_facts_train.json')
seen=Counter()
with tarfile.open(HERE/'object.tgz') as f:
    for fn in ('object/object_ask.jsonl','object/object_guess.jsonl'):
        for ln in f.extractfile(fn):
            x=normalize_replay(json.loads(ln))
            target=x['meta']['target_name']
            names=[v3.norm_text(z) for z in [target,*x['meta']['aliases']] if v3.norm_text(z)]
            if set(names)&reserved or any(n in v3.norm_text(x['prompt']) for n in names):continue
            if x['prefix']=='[ASK]' and (any(n in v3.norm_text(x['target']) for n in names) or x['target'].count('？')+x['target'].count('?')!=1):continue
            if x['prefix']=='[GUESS]' and (x['target']!=target or x['prompt'].count(' -> ')<3):continue
            if seen[target,x['prefix']]>=4:continue
            x['id']='v5_teacher_'+x['id']
            x['meta']['group_id']='object:'+target
            if gate.add(x,'train'):seen[target,x['prefix']]+=1
if (HERE/'code.jsonl').is_file():
    with SandboxPool(1) as pool:
        for r in load(HERE/'code.jsonl'):
            cases=r['meta']['tests']
            data=pool.verify_code(r['target'],cases,2)
            if not(len(cases)>=5 and data['status']=='done' and data['passed']==len(cases)):continue
            r['id']='v5_teacher_'+r['id']
            r['meta']['group_id']='q4_code:'+r['meta']['family']
            gate.add(r)
gate.save()
