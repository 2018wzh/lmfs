"""Acceptance in a single local environment. Never registers an agent externally."""
from pathlib import Path
import subprocess,json,os,time,signal,hashlib,sys,shutil,socket,re
import httpx

W=Path('/sata/public/zhw/lmfs-v6')
V=W.parent/'lmfs-v5'
def have(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(('127.0.0.1',port))==0
def launch(tag,out):
    assert re.fullmatch('[a-z0-9_]+',tag)
    root=W/('candidate_v6_'+tag)
    assert root.resolve().parent==W and out.parent==W
    meta=json.loads((root/'candidate.json').read_text())
    assert meta['name']==root.name
    assert meta['policy'] in ('policy06','policy07','policy08','policy09','policy10','policy11','policy12') and meta['settings'].get('V6_CODE_TESTS')=='1'
    permit=os.getenv('V6_CONFIRM_LOCKED')=='1'
    if permit:
        lock=json.loads((W/'chosen'/f'{tag}.json').read_text())
        assert lock['tag']==tag and lock['weights']==meta['weights_sha256']
        assert lock['sha256']==hashlib.sha256((root/'manifest.sha256').read_bytes()).hexdigest()
    assert Path(sys.prefix).resolve()==(W/'env').resolve() and os.getenv('CUDA_VISIBLE_DEVICES')=='0'
    env=dict(os.environ,PK_HOST='127.0.0.1',PK_PORT='18101',JUDGE_IP='',PYTHONPATH=str(root),
            CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',
            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1')
    env.update(meta['settings'],V6_POEM_TOKENIZER=str(root/'model'))
    assert all(not have(port) for port in (18084,18101,18102))
    assert hashlib.sha256((V/'practice/pk.py').read_bytes()).hexdigest()=='ac8c7a9684d3a3434209496bc0c38918426be2344c8331817d59ab1689a8eae9'
    def health(port,proc):
        with httpx.Client(trust_env=False,timeout=3) as h:
            for _ in range(620):
                if proc.poll() is not None:raise RuntimeError('server exited')
                try:
                    reply=h.get(f'http://127.0.0.1:{port}/health')
                    if reply.status_code==200 and reply.headers.get('x-lmfs-agent')=='1' and reply.text=='ready':return
                except httpx.HTTPError:pass
                time.sleep(1)
        raise TimeoutError('service readiness')
    def stop(proc):
        if proc is None:return
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try: proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait(timeout=10)
    first=None;second=None
    try:
        with (out/'launcher.log').open('x') as stream:
            first=subprocess.Popen(['bash','start.sh'],cwd=root,env=env,start_new_session=True,stdout=stream,stderr=subprocess.STDOUT)
        health(18101,first)
        print('real entry ready',time.strftime('%H:%M:%S'),flush=True)
        with httpx.Client(trust_env=False,timeout=40) as h:
            assert h.get('http://127.0.0.1:18084/v1/models').json()['data'][0]['id']=='team-model'
            res=h.post('http://127.0.0.1:18084/v1/completions',json=dict(model='team-model',prompt='[MATH]\n2+2=?',temperature=0,max_tokens=10))
            res.raise_for_status()
            assert res.json()['choices'][0]['text'].strip()
        with (out/'peer.log').open('x') as stream:
            second=subprocess.Popen([sys.executable,'-B','-m','harness.pk_server','--host','127.0.0.1','--port','18102',
                '--backend-url','http://127.0.0.1:18084/v1/','--model','team-model','--submit-margin-ms','300',
                '--cast-temperature','2.394996992501495','--arc-search-budget-s','4.0','--object-policy','adaptive_ef',
                '--arc-cpu-solver','--code-codet','--cast-ensemble','--smart-help','--help-if-free','--math-multi-calc'],
                cwd=root,env=env,start_new_session=True,stdout=stream,stderr=subprocess.STDOUT)
        health(18102,second)
        with (out/'matches.log').open('x') as stream:
            subprocess.run([sys.executable,'-B',str(W/'replay_audit.py'),str(out)],cwd=V/'live',
                           env=dict(env,PYTHONPATH=str(V)),check=True,timeout=1680,stdout=stream,stderr=subprocess.STDOUT)
        games=json.loads((out/'report.json').read_text())
        assert len(games)==3
        result=dict(tag=tag,score_recorded=meta['score'],weights=meta['weights_sha256'],
            cards=sum(len(g['cards']) for g in games),illegal=sum(g['illegal'] for g in games),
            timeouts=sum(g['counts'].get('timeout',0) for g in games),
            no_buzz=sum(g['counts'].get('no_buzz',0) for g in games),paid=sum(g['paid'] for g in games),
            health=all(g['health_ok'] for g in games),
            cast_submitted=sum(card['counts'].get('answer',0)>0 for g in games for card in g['cards'] if card['kind']=='cast'))
        # Never overlap a synthetic load test with a timed match.
        with (out/'bench.log').open('x') as stream:
            subprocess.run([sys.executable,'-B',str(W/'bench_local.py'),str(out/'bench.json')],
                cwd=root,env=env,timeout=270,stdout=stream,stderr=subprocess.STDOUT,check=True)
        if os.getenv('V6_SPECIALTIES')=='1':
            with (out/'specialties.log').open('x') as stream:
                subprocess.run([sys.executable,'-B',str(W/'specialties.py'),tag,str(out)],
                    cwd=root,env=env,timeout=7300,stdout=stream,stderr=subprocess.STDOUT,check=True)
            result['specialties']=list(json.loads((out/'specialties.json').read_text())['runs'])
        if permit:
            with (W/'chosen'/(tag+'.attempt')).open('x') as stamp:
                stamp.write(str(out)+'\n')
            with (out/'confirm.log').open('x') as stream:
                subprocess.run([sys.executable,'-B',str(W/'confirm.py'),tag,str(out/'confirm.jsonl')],
                    cwd=root,env=env,timeout=600,stdout=stream,stderr=subprocess.STDOUT,check=True)
            result['internal_n']=len((out/'confirm.jsonl').read_text().splitlines())
            assert result['internal_n']==(60 if tag.startswith('p305') else 70)
    finally:
        stop(second);stop(first)
    result['ports_closed']=all(not have(s) for s in (18084,18101,18102))
    logmatch=re.search(r'^ready (.+)$',(out/'launcher.log').read_text(),re.M)
    assert logmatch
    logs=Path(logmatch.group(1)).resolve()
    assert logs.parent==W and re.fullmatch('agent-[0-9]{8}-[0-9]{6}',logs.name)
    messages=[line.strip() for f in [logs/'18101.log',out/'peer.log'] for line in f.read_text().splitlines() if 'protocol_error' in line]
    result['stale']=sum(line=='protocol_error stale' for line in messages)
    result['other_protocol_errors']=len(messages)-result['stale']
    result['actions']=json.loads((out/'action_counts.json').read_text())
    assert sum(result['actions']['stale'].values())==result['stale']
    result['timings']=json.loads((out/'clock.json').read_text())
    result['logdir']=logs.name
    with (out/'package_check.log').open('x') as stream:
        subprocess.run(['sha256sum','-c','manifest.sha256'],cwd=root,check=True,stdout=stream,stderr=subprocess.STDOUT)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)
    assert result['cards']==48 and result['health'] and result['ports_closed'] and result['cast_submitted']==6
    assert result['illegal']==result['timeouts']==result['paid']==result['other_protocol_errors']==0
if __name__=='__main__':launch(sys.argv[1],Path(sys.argv[2]).resolve())
