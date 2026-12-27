"""Resume only technically invalid games, retaining all prior valid losses and degraded turns."""
from object_local import BASE,ROOT,tunnel,models
import hashlib,os,sys,asyncio,json
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(ROOT))
from experiments.object20 import run_student_gate4 as game
os.environ['NO_PROXY']='127.0.0.1,localhost'
os.chdir(ROOT)
p=BASE/'evidence'
targets=ROOT/'experiments/object20/unseen_targets_48.json'
assert hashlib.sha256(targets.read_bytes()).hexdigest()=='588a130607f2bd17152d9aecb4392fde59cf26e06e6b950bcdd0d5fc72ace3f4'
assert hashlib.sha256((ROOT/'harness/object_policy.py').read_bytes()).hexdigest()=='79f9f034bdaf6fc408e63837d7eeee6bc727dbfa5594e6cc5dc3d0b54fbb449b'
ids=tuple(g['game_id'] for g in game.build_schedule(tuple(game.load_unseen_targets(targets)),strategies=('Adaptive-EF',)))
assert len(set(ids))==len(ids)==192
complete={}
batches=[]
def include(d):
    summary=json.loads((d/'summary.json').read_text('utf8'))
    assert summary['scoring_errors']==summary['leakage_errors']==summary['train_overlap_count']==0
    assert summary['max_qengine_concurrency']<=4 and summary['student_model']=='team-model'
    data=(d/'games.jsonl').read_bytes()
    rows=list(map(json.loads,data.decode('utf8').splitlines()))
    assert [r['game_id'] for r in rows]==[i for i in ids if i not in complete]
    assert len(rows)==summary['total_games'] and sum(r['valid'] for r in rows)==summary['valid_games']
    for r in rows:
        if not r['valid']:continue
        assert r['game_id'] not in complete and not r.get('scoring_error') and not r['leakage_errors']
        complete[r['game_id']]=r
    batches.append(dict(batch=d.name,raw_sha256=hashlib.sha256(data).hexdigest(),total=len(rows),
        retained=summary['valid_games'],elapsed=summary['elapsed_s'],max_qengine_concurrency=summary['max_qengine_concurrency']))
    print('valid games',len(complete),'remaining',192-len(complete),flush=True)

include(p/'obj_title')
assert len(complete)==127
o=game.build_schedule
def outstanding(*args,**kwargs):
    result=o(*args,**kwargs)
    assert tuple(r['game_id'] for r in result)==ids
    return [r for r in result if r['game_id'] not in complete]
game.build_schedule=outstanding
for n in range(1,5):
    if len(complete)==192:break
    d=p/f'obj_title_resume{n}'
    if (d/'summary.json').exists():
        include(d)
        continue
    services=[]
    try:
        teacher=tunnel('RTX3090x2-via-n100',18080,services)
        assert models(teacher)=='qwen4-35b-a3b'
        student=tunnel('L40-via-wzh110',18575,services)
        assert models(student)=='team-model'
        d.mkdir(exist_ok=False)
        asyncio.run(game.run_benchmark(student,teacher,d/'summary.json',d/'games.jsonl',strategies=('Adaptive-EF',),targets_json=targets))
        include(d)
    finally:
        for s,t in reversed(services):s._shutdown();t.join(timeout=3)
assert len(complete)==192
out=p/'obj_title_complete'
out.mkdir(exist_ok=False)
with (out/'games.jsonl').open('x',encoding='utf8',newline='\n') as f:
    for i in ids:print(json.dumps(complete[i],ensure_ascii=False),file=f)
summary=dict(total_games=len(ids),valid_games=len(complete),elapsed_s=round(sum(t['elapsed'] for t in batches),2),
             scoring_errors=0,leakage_errors=0,max_qengine_concurrency=max(t['max_qengine_concurrency'] for t in batches),
             scope='Only technically invalid games retried. Elapsed time includes invalidated attempts.',
             batches=batches,with_degradation=sum(bool(g['degraded_turns']) for g in complete.values()))
(out/'summary.json').write_text(json.dumps(summary,indent=2),'utf8')
print(summary,flush=True)
