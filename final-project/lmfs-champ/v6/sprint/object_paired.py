"""Paired simulator only. Several independent game contexts, no private target IDs in the student."""
import asyncio, collections, hashlib, json, os, random, statistics, sys, time, types, importlib.util
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from object_local import ROOT, models, tunnel
sys.path.insert(0,str(ROOT))
from experiments.object20 import run_student_gate4 as game
os.environ['NO_PROXY']='127.0.0.1,localhost'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
file=D/'runtime/harness/object_policy.py'
targets=ROOT/'experiments/object20/unseen_targets_48.json'
assert sha(file)=='2628fc2e61c2f5a0c022c6e7534151e55333e71dc06d74f1abf0b1ee4e86ab40'
assert sha(Path(game.__file__))=='a9c1cbb3a1715d66e05056b1f239907776312ab62d150728c6435b7746796501'
assert sha(targets)=='588a130607f2bd17152d9aecb4392fde59cf26e06e6b950bcdd0d5fc72ace3f4'
assert sha(Path(game.pp.__file__))=='0a804d5648cae2dc8429df2682b38631ef6207494ed1f31c8b8a2de7f2362473'
def policy(early):
    name='_arm_early' if early else '_arm_current'
    spec=importlib.util.spec_from_file_location(name,file)
    m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m
    spec.loader.exec_module(m)
    # Each loaded module has its own environment view. No global switch in the asynchronous loop.
    m.os=types.SimpleNamespace(getenv={'V7_OBJECT_EARLY':str(int(early))}.get)
    return m.ObjectPolicy
arms=[policy(False),policy(True)]
def schedule():
    ts=tuple(game.load_unseen_targets(targets))
    game.assert_no_train_overlap(ts)
    jobs=game.build_schedule(ts,strategies=('Adaptive-EF',),opponents=('guesser',))
    assert len(jobs)==96 and len(ts)==48
    random.Random(122416).shuffle(jobs)
    return {t['name']:t for t in ts},jobs

def summarize(rows):
    byarm={}
    for a in (0,1):
        sub=[r for (i,j),r in rows.items() if j==a]
        byarm[['current','early'][a]]=dict(outcomes=collections.Counter(r['outcome'] for r in sub),
            mean_net=round(statistics.mean(r['net_score'] for r in sub),4),
            no_guess=sum(not r['student_guess_count'] for r in sub),
            repeat=sum(r['repeat_guess_count'] for r in sub),
            median_first=statistics.median([r['first_guess_turn'] for r in sub if r['first_guess_turn']] or [-1]),
            triggered=sum(r['triggered'] for r in sub))
    clusters=collections.defaultdict(list)
    for i,j in sorted(rows):
        if j:continue
        l=rows[i,0];r=rows[i,1]
        assert l['target_name']==r['target_name'] and l['seat']==r['seat']
        clusters[l['target_name']].append(r['net_score']-l['net_score'])
    assert len(clusters)==48 and all(len(v)==2 for v in clusters.values())
    means=[statistics.mean(v) for v in clusters.values()]
    rng=random.Random(122415)
    bs=sorted(statistics.mean(rng.choices(means,k=48)) for _ in range(6000))
    return dict(by_arm=byarm,mean_paired_net=statistics.mean(means),clustered95=[bs[149],bs[5849]])
async def run(student,teacher,out):
    ts,jobs=schedule()
    q=game.ChatClient(endpoint=teacher)
    judge=game.Judge(q)
    gate=asyncio.Semaphore(4)
    sem=asyncio.Semaphore(2)
    rows={};start=time.monotonic()
    fileout=out/'games.jsonl'
    if fileout.exists():
        for r in map(json.loads,fileout.read_text('utf8').splitlines()):
            if not r['valid']:continue
            k=(r['i'],r['arm'])
            assert k not in rows and not r['leakage_errors'] and not r['scoring_error']
            rows[k]=r
    async def one(i,a,o):
        async with gate:
            if (D/'object.stop').exists():raise RuntimeError('operator stop')
            s=game.StudentVllmPolicy('Adaptive-EF',endpoint=student,model='team-model',turn_budget_s=2.5)
            s.object_policy=arms[a](mode='adaptive_ef')
            s.semaphore=sem
            s.hits=0
            orig=s.act
            async def act(state,public_prompt=None,*,game_id=None):
                ans=await orig(state,public_prompt,game_id='isolated')
                s.hits+=int(s.last_diagnostics.get('guess_trigger')=='first_response_to_two_guesses')
                return ans
            s.act=act
            spec=dict(jobs[i],game_id='isolated')
            row=await game.play_student_game(spec,ts[spec['target_name']],judge,s,game.BeliefEngine(q.complete))
            assert not row['leakage_errors'] and not row.get('scoring_error') and q.max_active<=2
            row.update(i=i,arm=a,attempt=o,triggered=int(s.hits>0))
            with fileout.open('a',encoding='utf8') as fp:print(json.dumps(row,ensure_ascii=False),file=fp)
            if row['valid']:
                rows[i,a]=row
                if len(rows)%8==0:print('completed',len(rows),round(time.monotonic()-start),flush=True)
    for attempt in range(3):
        pending=[(i,a) for i in range(96) for a in ((0,1) if i%2 else (1,0)) if (i,a) not in rows]
        if not pending:break
        await asyncio.gather(*(one(i,a,attempt) for i,a in pending))
    assert len(rows)==192
    result=dict(scope='48 synthetic targets. Aggressive proxy opponent only, both seats. Independent asynchronous draws. No course evaluation.',
        student='P305T',policy_sha256=sha(file),games=192,attempts=len(fileout.read_text('utf8').splitlines()),
        teacher_peak=q.max_active,session_seconds=round(time.monotonic()-start),games_sha256=sha(fileout),**summarize(rows))
    (D/'object_summary.json').write_text(json.dumps(result,indent=2)+'\n','utf8')
    print(result,flush=True)
if __name__=='__main__':
    print('targets',len(schedule()[1]),flush=True)
    if '--check' in sys.argv:sys.exit(0)
    services=[];d=D/'paired_object';d.mkdir(exist_ok=True)
    assert not (D/'object_summary.json').exists()
    try:
        teacher=tunnel('RTX3090x2-via-n100',18080,services)
        assert models(teacher)=='qwen4-35b-a3b'
        student=tunnel('L40-via-wzh110',18575,services)
        assert models(student)=='team-model'
        asyncio.run(run(student,teacher,d))
    finally:
        for s,t in reversed(services):
            s._shutdown()
            t.join(timeout=3)
