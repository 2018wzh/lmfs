"""Run predeclared validation controls with the physical slots exchanged, retaining each launcher pin."""
from pathlib import Path
import os,json,subprocess,sys,time,fcntl,datetime,hashlib
from paired import D,Z,ready,check,sha,wait_job,log,now,F
from phase3 import defaults
def rerun(g,source,tag):
    x=json.loads((D/source/'recipe.json').read_bytes())
    meta=json.loads((D/source/'report.json').read_bytes())
    assert meta['recipe']==x
    assert g in (4,5)and x['model']in ('mb','vh71','z7ce','z7lang','z7vis','z7pt','z7reader','z7script','z7hreader','z7hscript')
    refs={'fix04':('worker_fix04.py','b94071e217f161f8cfa7d21d760e709f749e3219aa311ba594501c10b4be10f0'),
          'proof74':('final7/worker74.py','96f88fa82800607a79a6e5c1d226d53b02b82b539a476bdbff187ac89d236420'),
          'anchor73':('final7/worker72.py','a98c3a88acdaf032296aefe9ad10423c28d56321aee3129b0e97063f8d6ac519'),
          'roles77':('final7/worker77.py','89f8b46e3e0784ce16b84b8250961d6997f62fdf21b77cdcbf1270ffd7f19737')}
    version=x['version'];entry,sig=refs[version]
    assert sha(D/entry)==sig and x['questions_in_flight']==2 and x['active_limit']==4 and x['seed']in (6101,6102)
    launch='serving/launch_vllm.py'
    same_slot=json.loads((D/('vh71_a' if g==4 else 'vh71_b')/'recipe.json').read_bytes())
    expected=dict(x['runtime']);expected[launch]=same_slot['runtime'][launch]
    for k,s in x['runtime'].items():assert sha(D/source/'runner'/k)==s
    for k,s in expected.items():
        p=D/version/k
        if p.is_file()and k!=launch:assert sha(p)==s,k
    assert not (D/tag).exists()and not (D/(tag+'.log')).exists()
    ready(g);check()
    log('validate',source,tag,g,x['seed'])
    with (D/(tag+'.log')).open('x')as fp:
        subprocess.run([sys.executable,'-B','-u',entry,'run',str(g),tag,version,str(x['seed']),x['arms'],x['model']],check=True,stdout=fp,stderr=subprocess.STDOUT,timeout=2100)
    wait_job(tag,8)
    y=json.loads((D/tag/'report.json').read_bytes())
    assert meta['metadata']['model_checkpoint_hash']==y['metadata']['model_checkpoint_hash']
    assert y['recipe']['runtime']==expected
    assert all(x[k]==y['recipe'][k]for k in ('settings','seed','model','questions_in_flight','active_limit','version','arms'))
    assert y['recipe']['uuid']==same_slot['uuid']
    log('validated',tag,round(y['summary']['final_points'],4))
def run(g):
    defaults()
    assert Path.cwd()==D and __debug__ and g in (4,5)
    with (Z/f'swap{g}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log('await transfer',g)
        while True:
            check()
            if now()>=datetime.datetime(2026,12,25,11,30,tzinfo=F):raise TimeoutError('pt')
            if (Z/f'pt{g}.log').read_text().strip().endswith('done '+str(g)) or (Z/'pt.space').exists() and (Z/f'phase3_{g}.log').read_text().strip().endswith('phase3 complete '+str(g)):break
            time.sleep(60)
        suffix='a' if g==5 else 'b'
        entries={'base':'mb_tuning2'if g==5 else 'mb_tuning'}
        entries.update({k:'z7'+k+'_'+suffix for k in ['arconly','mathonly','proof','safe','jointparallel']})
        for k,src in entries.items():
            if (Z/'swap.stop').exists():return
            rerun(g,src,'z7swap'+k+'_'+suffix)
        log('swap complete',g)
if __name__=='__main__':run(int(sys.argv[1]))
