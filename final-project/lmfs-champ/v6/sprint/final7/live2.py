"""Explicit launch and archive of the selected single model. Default mode is a dry run.
Never contacts a remote judge. The weights stay on the designated server.
"""
from pathlib import Path
import json,zipfile,sys,hashlib,subprocess,os,datetime,shutil
import rank
from rank import Z,D
from paired import now,F,sha
W=D.parent
ROOT_PINS={
 'sprint7/final7/entrypoints.py':'5fffe70ae70e2aa63a62a9538eef6d19d4448cd00afb0a86117245cdebcaeba8',
 'sprint7/trace_check.py':'30e042602f238bed37d9e875905412ca500089ce23dc5c4619c2569dcf6e8ea7',
 'sprint7/trace_profile.py':'c4303872e19be8a15a4c45b71a7536772a9db195c17c4eafdfccbb65aea9417f',
 'sprint7/final7/prep_live2.py':'5ba3e4b50f5bde05364ef49ec699545f82faa9864c2e880e02e714e4498cd4bf',
 'sprint7/final7/accept_final.py':'b20fb1d886e5b6ff5f6e898b67d81513f275a829f4dc4577be7a2d9109dc12e0',
 'sprint7/v71/worker.py':'4685a8c45faa8c274b78d9ea33a12e5186dbdaf5ceac4bd844d944527a2605e9',
 'support/live/rehearse.py':'a8fe81350d8c53f86035b22948942188110554f213028c97973af4a73ebe684f',
 'support/practice/pk.py':'ac8c7a9684d3a3434209496bc0c38918426be2344c8331817d59ab1689a8eae9',
 'replay_clock.py':'0e0edf814fd93f2563797d8c98dd1a8416c2f8f8e3a78d88ed32ff3f782638a7',
 'replay_audit.py':'9414fc69b3461e8c2cb6ee5c821e2939fed30399b8a5f87c9f965ef0cc031690'}
def check(tag,trial,gpu):
    import re
    assert __debug__ and D==Path('/data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7')
    assert gpu in (4,5) and re.fullmatch('v7final[a-z0-9_]{0,24}',trial)
    assert re.fullmatch('z7[a-z0-9_]+_[ab]|mb_tuning2?',tag)
    assert not (Z/'stop').exists()and not(D/'stop').exists()
    for p,h in ROOT_PINS.items():assert sha(W/p)==h,p
    r=json.loads((D/tag/'report.json').read_bytes())
    rec=r['recipe']
    assert rec['slot']==gpu and rec['tag']==tag and rec['profile']['nominal_budget_mib']==16384
    assert rec['profile']['max_sequences']==4 and rec['profile']['max_batch_tokens']==4096
    assert rec['profile']['context']==8192 and rec['profile']['quota_bytes']==20000000000
    assert rec['active_limit']==4 and rec['questions_in_flight']==2
    key=tag[:-2]if tag.startswith('z7')else'base'
    a=rank.gather()
    assert (key=='base'or a['paired'][key]['candidate_gate'])
    rt=rec['runtime']
    assert all(sha(D/tag/'runner'/name)==h for name,h in rt.items())
    for name in rt:
        if name.startswith(('harness/','serving/')) and not name.endswith('/launch_vllm.py'):
            assert sha(D/rec['version']/name)==rt[name]
    launch=(D/rec['version']/'launch.py').read_text()
    compile(launch,'launch.py','exec')
    assert 'if gpu not in allowed'in launch and '    gpu=os.getenv('in launch
    for s in rec['settings']:assert s in launch,s
    cfg=json.loads((D/rec['model']/'approved.json').read_bytes())
    assert cfg['clean']and cfg['argmax_rate']==1
    assert sha(D/rec['model']/'model/model.safetensors')==cfg['weight']
    gate=a['paired'][key]
    print(now(),'preflight',tag,gpu,cfg['weight'],gate['scores'],gate['retained'],flush=True)
    return r,gate
def bundle(tag,trial,r,gate):
    root=W/('candidate_v6_'+trial)
    logs=W/('protocol_'+trial)
    t=json.loads((logs/'trace_summary.json').read_bytes())
    s=t['match_summary'];events=t['events'];meta=json.loads((root/'candidate.json').read_bytes())
    assert s==json.loads((logs/'result.json').read_bytes()) and s['health']and s['ports_closed']
    assert s['cards']==48 and s['cast_submitted']==6 and not any(s[n]for n in ('illegal','timeouts','paid','no_buzz','other_protocol_errors'))
    assert not any(s['actions']['stale'].get(k,0)for k in ('ask','answer'))
    assert not any(t['same_answer'].values())
    assert events['connected']==events['sealed']==6 and events['model_begin']==events['model_end']
    assert events['decision']==events['submissions_with_decision'] and events.get('visible_outputs',0)>0
    assert not events.get('request_error',0)
    probe=json.loads((logs/'probe.json').read_bytes())
    assert probe['contract_numeric_correct']and probe['contract_nonempty']and probe['contract_finish']=='stop'
    assert (logs/'exit').read_text().strip()=='done 0'
    assert meta['dev_tag']==tag and meta['settings']==r['recipe']['settings']and s['weights']==meta['weights_sha256']
    assert (W/s['logdir']).resolve().parent==W
    shared=W/s['logdir']/'shared_profile.json'
    assert json.loads(shared.read_bytes())==r['recipe']['profile']
    assert not any(f.is_symlink()for f in root.rglob('*'))
    packaged={}
    manifest=root/'manifest.sha256'
    pins={n:h for h,n in [x.split('  ',1)for x in manifest.read_text().splitlines()]}
    assert {str(f.relative_to(root))for f in root.rglob('*')if f.is_file()}==set(pins)|{'manifest.sha256'}
    assert pins['model/model.safetensors']==s['weights']
    assert sum(k.startswith('model/')for k in pins)==7
    for f,h in pins.items():
        assert (root/f).resolve().is_relative_to(root) and sha(root/f)==h,f
        if f.startswith('model/'):continue
        if '/'in f:assert r['recipe']['runtime'][f]==h
        assert f.endswith(('.py','.sh','.jinja','.json'))
        packaged['runtime/'+f]=(root/f).read_bytes()
    packaged['runtime/manifest.sha256']=manifest.read_bytes()
    for n in ('trace_summary.json','result.json','probe.json'):
        packaged['evidence/'+n]=(logs/n).read_bytes()
    packaged['evidence/shared_profile.json']=shared.read_bytes()
    packaged['evidence/dev.json']=json.dumps(r,indent=2).encode()
    packaged['evidence/gate.json']=json.dumps(gate,indent=2).encode()
    packaged['evidence/profile.json']=subprocess.check_output([sys.executable,'-B','trace_profile.py',str(logs)],cwd=D)
    json.loads(packaged['evidence/profile.json'])
    arc=Z/(trial+'_runtime.zip')
    with zipfile.ZipFile(arc,'x')as z:
        for path,b in sorted(packaged.items()):
            info=zipfile.ZipInfo(path,(2026,12,25,0,0,0))
            info.external_attr=(0o100700 if path.endswith('.sh')else 0o100600)<<16
            z.writestr(info,b,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(arc)as z:assert z.testzip()is None
    result=dict(tag=tag,trial=trial,model_path=str(root),model_hash=s['weights'],manifest=sha(manifest),
        rehearsal=sha(logs/'trace_summary.json'),runtime=sha(arc),count=len(pins),calls=events['model_begin'],
        actions=events['decision'],cards=s['cards'],repeats=t['same_answer'],stale=s['actions']['stale'],dev=gate)
    with (Z/(trial+'_result.json')).open('x')as f:json.dump(result,f,indent=2)
    print(now(),'archive verified',result,flush=True)
if __name__=='__main__':
    os.umask(0o077)
    tag,trial,gpu=sys.argv[1:4];gpu=int(gpu)
    mode=sys.argv[4]if len(sys.argv)>4 else 'check'
    assert mode in ('check','rehearse','archive')
    if mode!='check':assert now()<datetime.datetime(2026,12,25,22,tzinfo=F)
    r,gate=check(tag,trial,gpu)
    if mode=='rehearse':
        assert now()<datetime.datetime(2026,12,25,20,tzinfo=F)
        assert not (W/('candidate_v6_'+trial)).exists() and not (W/('protocol_'+trial)).exists()
        subprocess.run([sys.executable,'-B','-u','final7/prep_live2.py',str(gpu),tag,trial,'final7/accept_final.py','trace_check.py'],cwd=D,check=True)
    if mode!='check':bundle(tag,trial,r,gate)
