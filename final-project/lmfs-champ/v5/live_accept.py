"""Temporary L40 evaluation only. No external listener. Keep testing data outside candidate."""
from pathlib import Path
import os,sys,subprocess,json,hashlib,time
base=Path(__file__).resolve().parent
live=base/'live'
def run():
    name=sys.argv[1]
    if name not in ('full1/e1','full1/e2','pilot','full2','full3','arc_only','b4_run/e1','b4_run/e2','b5_run'):raise ValueError(name)
    model=base/name/'merged'
    m=json.loads((model.parent/'merge.json').read_text())
    assert m['comparison']['argmax_rate']==1.0 and not m['residual_lora']
    assert all(hashlib.file_digest((model/f).open('rb'),'sha256').hexdigest()==h for f,h in m['merged']['files'].items())
    assert hashlib.sha256((base/'practice/pk.py').read_bytes()).hexdigest()=='ac8c7a9684d3a3434209496bc0c38918426be2344c8331817d59ab1689a8eae9'
    assert 'cast_refresh' in (live/'harness/pk_server.py').read_text()
    src=(live/'launch.py').read_text()
    src=src.replace("MODEL = ROOT / 'model'",'MODEL = Path('+repr(str(model))+')')
    src=src.replace("URL+'/health', 180","URL+'/health', 600")
    src=src.replace("['rehearse.py',str(out)]","[str(ROOT/'live_accept.py'),'checks',str(out)]")
    assert str(model) in src and "'checks'" in src and "CUDA_VISIBLE_DEVICES='0'" in src
    sys.argv=['launch.py','--dev']
    ctx={'__file__':str(live/'launch.py'),'__name__':'__main__'}
    exec(compile(src,ctx['__file__'],'exec'),ctx)
def checks(out):
    # The agents are independent subprocesses started from live/ with the patch.
    subprocess.run([sys.executable,'-B','rehearse.py',str(out)],check=True)
    games=json.loads((out/'report.json').read_text())
    assert len(games)==3
    result=dict(cards=sum(len(m['cards']) for m in games),illegal=sum(m['illegal'] for m in games),
                timeouts=sum(m['counts'].get('timeout',0) for m in games),
                no_buzz=sum(m['counts'].get('no_buzz',0) for m in games),
                paid=sum(m['paid'] for m in games),health=all(m['health_ok'] for m in games),
                cast_submitted=sum(c['counts'].get('answer',0)>0 for m in games for c in m['cards'] if c['kind']=='cast'),
                proxy_cast_correct=sum(c['counts'].get('correct',0) for m in games for c in m['cards'] if c['kind']=='cast'))
    print('LIVE',result,flush=True)
    (out/'live_summary.json').write_text(json.dumps(result,indent=2))
    env=dict(os.environ,PYTHONPATH=str(base))
    for task in ('math_e3','arc_g2','code_d3','cast_controls'):
        print('START',task,time.time(),flush=True)
        argv=([str(live/'cast_controls.py'),'--split','dev','--banks',str(base/'benchmark/banks'),'--out',str(out/'cast_controls.json')] if task=='cast_controls'
            else [str(live/'bench_w9_dev28.py'),'--task',task,'--banks-dir',str(base/'benchmark/banks'),'--out-dir',str(out)])
        subprocess.run([sys.executable,'-B',*argv,'--port','18084','--model','team-model'],env=env,cwd=base,check=True,timeout=1500)
if __name__=='__main__':
    if sys.argv[1]=='checks':checks(Path(sys.argv[2]))
    else:run()
