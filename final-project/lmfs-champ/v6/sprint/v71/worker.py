"""Single-device, immutable inputs. Inference is limited to the frozen local Dev 28."""
from pathlib import Path
import os,json,hashlib,fcntl,subprocess,sys,time,socket,shutil,zipfile,re,datetime
from collections import Counter
TZ=datetime.timezone(datetime.timedelta(hours=8))
P=Path('/data/lmfs2026/wzhgjz/final_project')
G=P/'v6_review_1224'
L=Path('/sata/public/zhw/lmfs-v6')
HOUSE=Path(__file__).resolve().parent
if HOUSE.name=='v71':HOUSE=HOUSE.parent
LOCAL=HOUSE.parent==L
assert HOUSE.parent in (L,G) and __debug__
UUIDS=({0:'GPU-7680f438-f96d-00f7-766d-b0787597d204',1:'GPU-7ea835ed-bf5d-b1d1-ec4d-04d44effb0a2'} if LOCAL else {4:'GPU-7b5daa81-aa14-2db9-e9b1-f097a3b79e9a',5:'GPU-15a61bfa-4f8b-031c-7d60-812ac363d7c8'})
MODELNAME='NVIDIA L40' if LOCAL else 'NVIDIA GeForce RTX 5090'
OPTIONS={'V6_ARC_RULES':'2','V6_BALANCED_CAST':'1','V6_POEM_WIDTH':'3','V6_VERSE_MODE':'title','V6_POEM_REVERSE':'1','V6_POEM_EARLY':'0','V6_MATH_SINGLE':'guard','V6_MATH_VIEWS':'1','V6_CODE_TESTS':'1'}
ARMS={k:'V7_'+k.upper()+'_ALT' for k in ['math','picture','poem','riddle','code','cast']}
ARMS.update(vote='V6_NUMERIC_VOTE',arc='V7_ARC_EXTRA',parallel='V7_ARC_BATCH',opening='V7_OBJECT_EARLY',
            facts='V7_MATH_FACTS',flex='V71_FLEX',images='V71_IMAGES',colors='V71_ARC_CHECK',exact='V71_EXACT')
def now():return datetime.datetime.now(TZ).isoformat(timespec='seconds')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def conf(g):
    assert g in UUIDS
    if LOCAL:
        base=L/'policy08'/('slot'+str(g));model=L/'candidate_v6_p305t_trace2'
        banks=L.parent/'lmfs-v5/benchmark/banks';py=(L/'env').resolve()/'bin/python'
        lock=L/f'gpu-{g}.lock'
        marker='9f39d594b424af8810852b304db4fc45b297b2a8fbfa946101ad4656610ef087'
    else:
        base=G/'payload'/('slot'+str(g));model=P/'champion_v3_gen2';banks=G/'payload/dev'
        py=P/'.venv-vllm/bin/python';lock=G/f'slot-{g}.lock'
        marker='385dea4c797d4b8836a53c40ca1faac48a35ce0b647ac5499e6b51a5959e8aaf'
    assert sha(model/'manifest.sha256')==marker
    assert sha(base/'eval/eval_dev.py')=='1ec444a3f8036b9aec66e655cb39a9c699efc7a702c52cca75f43aecc5949d3f'
    assert sha(base/'contracts/split_manifest.json')=='166a7f93067eeb0ea26083f75edfd08020ca42cde0a1a1ed11551153ba275d2d'
    return base,model,banks,py,lock
def idle(g):
    assert g in UUIDS
    s=subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=name,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
    name,uuid,memory,use=s.strip().split(', ')
    if name!=MODELNAME or uuid!=UUIDS[g]:raise RuntimeError('unassigned hardware')
    return int(memory)<=(40 if LOCAL else 4) and int(use)==0
def valid_name(s):
    if not re.fullmatch('[a-z0-9_]{2,48}',s):raise ValueError(s)
    return s
def stage(version,signature):
    name=valid_name(version)
    src=HOUSE/(name+'.zip')
    assert sha(src)==signature and not (HOUSE/name).exists()
    with zipfile.ZipFile(src) as z:
        assert z.testzip() is None
        for n in z.namelist():
            assert (HOUSE/name/n).resolve().is_relative_to(HOUSE/name)
            assert n.endswith(('.py','.jinja','.json','.sh'))
        z.extractall(HOUSE/name)
    print(now(),'verified',version,signature,flush=True)
def guard(g,lock):
    f=lock.open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for i in range(2):
        if not idle(g):raise RuntimeError('busy')
        if i==0:time.sleep(3)
    return f
def run(g,tag,version,seed,arms,custom=''):
    base,model,banks,py,lock=conf(g)
    valid_name(tag); valid_name(version)
    assert not (HOUSE/tag).exists() and not (HOUSE/'stop').exists()
    assert datetime.datetime.now(TZ)<datetime.datetime(2026,12,25,21,0,tzinfo=TZ)
    assert shutil.disk_usage(HOUSE).free>40*2**30
    lock_file=guard(g,lock)
    cfg=dict(OPTIONS)
    for key in arms.split(','):
        if key!='none':cfg[ARMS[key]]='1'
    seed=int(seed);port=18820+g
    assert 0<seed<100000
    with socket.socket() as s:s.bind(('127.0.0.1',port))
    if custom:
        assert not LOCAL
        model=HOUSE/valid_name(custom)
        meta=json.loads((model/'approved.json').read_text())
        assert meta['argmax_rate']==1 and meta['clean'] and sha(model/'model/model.safetensors')==meta['weight']
    d=HOUSE/tag
    d.mkdir()
    (d/'pid').write_text(str(os.getpid()))
    try:
        dest=d/'runner';dest.mkdir()
        code=HOUSE/version
        for f in ('harness','serving','contracts'):
            shutil.copytree(code/f,dest/f)
        (dest/'eval').mkdir()
        for f in ('serving/launch_vllm.py','eval/eval_dev.py','contracts/build_split_manifest.py','contracts/split_manifest.json','evaluate_v6.py'):
            shutil.copyfile(base/f,dest/f)
        shutil.copyfile(code/'sprint_eval.py',dest/'sprint_eval.py')
        opts={k:v for k,v in os.environ.items() if not k.startswith(('V6_','V7_','V71_','LMFS_','SPRINT_'))}
        opts.update(cfg,TZ='Asia/Shanghai',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(g),
            OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',PYTHONPATH=str(dest),PYTHONDONTWRITEBYTECODE='1',
            SPRINT_SEED=str(seed))
        limit=int(os.getenv('SPRINT_SHARED','0'))
        assert limit in (0,2,3,4)
        questions=int(os.getenv('SPRINT_QUESTIONS','4'))
        assert questions in (1,2,4)
        if limit:
            total=subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True).strip()
            opts.update(LMFS_SHARED='1',LMFS_MAX_ACTIVE=str(limit),SPRINT_DEVICE_MIB=total)
        recipe=dict(tag=tag,version=version,seed=seed,arms=arms,model=model.name,slot=g,uuid=UUIDS[g],port=port,start=now(),
          active_limit=limit,questions_in_flight=questions,
          settings=cfg,runtime={p.relative_to(dest).as_posix():sha(p) for p in sorted(dest.rglob('*')) if p.is_file()})
        (d/'recipe.json').write_text(json.dumps(recipe,indent=2))
        assert idle(g)
        print('begin',tag,g,now(),flush=True)
        args=[str(py),'-B','-u','sprint_eval.py','--split','dev','--manifest',str(dest/'contracts/split_manifest.json'),
            '--banks',str(banks),'--model',str(model/'model'),'--port',str(port),'--max-model-len','8192',
            '--concurrency',str(questions),'--use-w7c-guards','--enable-arc-cpu-solver','--out',str(d/'dev28')]
        with (d/'eval.log').open('x') as log:
            subprocess.run(args,cwd=dest,env=opts,stdout=log,stderr=subprocess.STDOUT,check=True)
        if limit:
            prof=json.loads((d/'observed_profile.json').read_text())
            assert prof['max_sequences']==limit and prof['nominal_budget_mib']<=16384
            recipe['profile']=prof
            (d/'recipe.json').write_text(json.dumps(recipe,indent=2))
        report(d)
    except BaseException as e:
        (d/'exit').write_text('failed '+type(e).__name__+' '+now())
        raise
    (d/'exit').write_text('done 0 '+now())
    print('done',tag,now(),flush=True)
    lock_file.close()
def report(d):
    p=d/'dev28'
    run=json.loads((p/'dev_v41_run.json').read_text())
    s=json.loads((p/'dev_v41_summary.json').read_text())
    assert s['total']==448 and s['independent_total']==392 and s['snapshot']=='local_bank_sha256'
    assert len(set(s['unique_ids']))==448 and not any(x[k] for x in (run,s) for k in ('calib_requests','locked_holdout_requests'))
    assert run['split']=='dev' and run['vllm_version']=='0.35.0' and run['dtype']=='bfloat16'
    assert len(run['cancel_pressure'])==5 and all(x['cancelled'] and x['generation_token_delta']>0 and x['running_requests_after']==0 for x in run['cancel_pressure'])
    rows=sorted((x for x in map(json.loads,(p/'dev_v41_details.jsonl').open()) if x['kind']!='object'),key=lambda x:x['id'])
    assert len(rows)==392
    stats={}
    for k in ('poem','math','arc','cast','code','picture','riddle'):
        sub=[x for x in rows if x['kind']==k]
        assert len(sub)==56
        stats[k]=dict(s['by_kind'][k],empty=sum(not x['final'] for x in sub),
            requests=sum(len(x['requests']) for x in sub),token_count=sum(len(z.get('token_ids',[])) for x in sub for z in x['requests']),
            selected=Counter(x['diagnostics'].get('final_source','empty') for x in sub),
            errors=Counter(x['diagnostics']['solver_error']['type'] for x in sub if 'solver_error' in x['diagnostics']))
    final=sum(v['final_correct']*(15 if k in ('code','cast') else 10) for k,v in stats.items())/28
    assert abs(s['final_points']-final)<1e-7
    result=dict(recipe=json.loads((d/'recipe.json').read_text()),summary={k:s[k] for k in ('snapshot','total','independent_total','final_points','fast_points','final_p95_ms','error_tag_counts','output_flags','http_400_count','calib_requests','locked_holdout_requests')},
      by_kind=stats,metadata={k:run[k] for k in ('model_checkpoint_hash','vllm_version','dtype','prompt_protocol_version','processor_hash','tokenizer_hash','startup_s','inference_seconds','total_seconds','dev_model_requests','peak_observed_gpu_mib','cancel_pressure')},
      completed=now(),id_fingerprint=hashlib.sha256('\n'.join(x['id']+x['kind'] for x in rows).encode()).hexdigest())
    (d/'report.json').write_text(json.dumps(result,indent=2))
    print('score',round(final,4),{k:v['final_correct'] for k,v in stats.items()},s['error_tag_counts'],flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='stage':stage(*sys.argv[2:])
    elif sys.argv[1]=='run':run(int(sys.argv[2]),*sys.argv[3:])
    else:raise ValueError('unsupported')
