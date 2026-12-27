"""After each slot has completed all four VH71 policy trials, run matched MB controls and diagnostics."""
from pathlib import Path
import hashlib,sys,os,subprocess,time,fcntl,shutil,json,zipfile
from paired import D,Z,ready,check,sha,wait_job,checked_inputs,log
from matrix import report
V='anchor73'
SIG='fef4a0ad0dd30398dbf192462a30212e0526bced813d703807b78d36199dc463'
PINS={'worker72.py':'a98c3a88acdaf032296aefe9ad10423c28d56321aee3129b0e97063f8d6ac519',
      'fit73.sh':'ada20f9561f366a33a2b340447e77777b821a9e3b5e17faf1557b68e38499605',
      'branch_probe.py':'2290525973225ed9a05e63f949ea8a92f5f473f618c6f94a434cc643dd58b0ec',
      'picture_probe.py':'543b75e1b2b16008a758cea7cb21616156aeb6b67f559c98d6f5ea7ad94100f8',
      'picture_train.zip':'ece56d0f731e098f5f0ad6935ff44fa07317896cf349db6969fbe94b725f52e1'}
def preflight(stage=False):
    check()
    assert Path.cwd()==D and __debug__ and D==Path('/data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7')
    for f,h in PINS.items():assert sha(Z/f)==h,f
    if stage:
        assert sha(Z/(V+'.zip'))==SIG
        if not (D/(V+'.zip')).exists():shutil.copyfile(Z/(V+'.zip'),D/(V+'.zip'))
        if not (D/V).exists():
            subprocess.run([sys.executable,'-B',str(Z/'worker72.py'),'stage',V,SIG],check=True)
    assert sha(D/(V+'.zip'))==SIG
    with zipfile.ZipFile(D/(V+'.zip'))as z:
        for n in z.namelist():assert (D/V/n).read_bytes()==z.read(n)
def trial(g,name,model,extra):
    preflight();ready(g);check()
    key='a' if g==4 else 'b';seed=6101 if g==4 else 6102
    tag='z7'+name+'_'+key
    opts='arc,parallel,picture,cast,poem,riddle,facts,code'+extra
    log('eval',tag,g,seed,model,opts)
    with (D/(tag+'.log')).open('x')as f:
        subprocess.run([sys.executable,'-B','-u','final7/worker72.py','run',str(g),tag,V,str(seed),opts,model],
                       stdout=f,stderr=subprocess.STDOUT,check=True,timeout=2000)
    wait_job(tag,10);report(tag)
def study(g,kind):
    assert g==4 and kind in ('script','reader')
    preflight();ready(g);check()
    log('training',kind)
    with (Z/('train_'+kind+'.log')).open('x')as f:
        subprocess.run(['bash','final7/fit73.sh',kind],check=True,timeout=1800,stdout=f,stderr=subprocess.STDOUT)
    wait_job('z7'+kind,10)
    log('trained',kind)
def diagnostic(g,tag,model,script):
    preflight();ready(g);check()
    assert script in ('branch_probe.py','picture_probe.py')
    env={k:v for k,v in os.environ.items() if not k.startswith(('LMFS_','SPRINT_','V6_','V7_','V71_','V72_','V73_'))}
    env.update(CUDA_VISIBLE_DEVICES=str(g),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',TOKENIZERS_PARALLELISM='false')
    log('diagnostic',g,tag,model,script)
    with (Z/(tag+'.log')).open('x')as f:
        subprocess.run([str(D.parents[1]/'.venv-vllm/bin/python'),'-B','-u',str(Z/script),str(g),model,tag],
                       env=env,check=True,stdout=f,stderr=subprocess.STDOUT,timeout=2400)
    result=json.loads((Z/tag/'finish.json').read_bytes())
    assert result['weight']==json.loads((D/model/'approved.json').read_bytes())['weight']
    log('diagnostic complete',tag,result['rows'])
def wait_for_matrix(g):
    key='a'if g==4 else 'b'
    end=time.monotonic()+11000
    while time.monotonic()<end:
        check()
        if all((Z/('z7'+arm+'_'+key+'.coverage.json')).is_file()for arm in ('ff','dz','fz','df')):
            return
        time.sleep(20)
    raise TimeoutError('matrix')
def queue(g):
    assert g in (4,5)
    with (Z/f'wave{g}.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        preflight()
        log('awaiting matrix',g);wait_for_matrix(g)
        trial(g,'safe','mb',',colors,exact')
        if g==5:
            diagnostic(5,'b_vh','vh71','branch_probe.py')
            diagnostic(5,'b_mb','mb','branch_probe.py')
            diagnostic(5,'pic_mb','mb','picture_probe.py')
            diagnostic(5,'pic_vh','vh71','picture_probe.py')
        else:
            study(4,'reader')
            study(4,'script')
        trial(g,'arcguard','mb',',colors')
        trial(g,'jointparallel','vh71',',colors,exact,images')
        log('done',g)
if __name__=='__main__':
    os.umask(0o077)
    os.environ.update(TZ='Asia/Shanghai',CUDA_DEVICE_ORDER='PCI_BUS_ID',SPRINT_SHARED='4',SPRINT_QUESTIONS='2',PYTHONDONTWRITEBYTECODE='1')
    if sys.argv[1]=='stage':preflight(True);log('preflight complete')
    else:queue(int(sys.argv[1]))
