"""Second matched queue. Stop on provenance or integration failure, preserve all evidence."""
from pathlib import Path
import json,hashlib,sys,os,zipfile,subprocess,fcntl,time,shutil
from paired import D,Z,ready,check,sha,wait_job,log,now,F
from matrix import report
from datetime import datetime
V='proof74'; VS='6232bd36b081da41d766ddc15640e2ba00e135be84cef7c0f4c5494f6c0d8c69'
PINS={'worker72.py':'a98c3a88acdaf032296aefe9ad10423c28d56321aee3129b0e97063f8d6ac519',
      'fit75.sh':'62ca796cc5afb8949060944f38ebf51d00f41289b950c6c2f25da99cf12d6e1e',
      'train_joint.py':'b44957fa8f188114a0a03b9c834c3e9521b8af74ab42a44d8bcb7bc1af98f7de',
      'joint_loss.py':'dfc54a43151a8a5152507697139e5b2aa39aee93c5020abb15412ad7805e84a8',
      'probe75.py':'9a342caca65a53c5ad9f63e8da3c905b5bd445f50cf94420eb95e004b3a3bbce',
      'h75/features.npz':'0537df8a32442ff87927adc2d156f53ff32e30f155e00a628d8d86cceb7586a8',
      'h75/features.json':'92e7350e689f02860bfc2a1dfe803a1d500aafb1aa1ccf4eb118bd3561bd135b'}
base='arc,parallel,picture,cast,poem,riddle,facts,code,colors,exact'
CHOICES={
 'arconly':('mb',',objects'),
 'mathonly':('mb',',numeric'),
 'proof':('mb',',objects,numeric'),
 'fastjoint':('vh71',',objects,numeric'),
 'floor':('vh71',',flex,images,original,minimum'),
 'floorzoom':('vh71',',flex,images,minimum'),
 'flexproof':('mb',',objects,numeric,flex,images,minimum'),
 'reader':('z7reader',',numeric,objects,reader'),
 'script':('z7script',',numeric,objects,reader'),
 'hreader':('z7hreader',',numeric,objects,reader'),
 'hscript':('z7hscript',',numeric,objects,reader')}
def prepare(stage=False):
    check()
    assert __debug__ and D==Path('/data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7') and Path.cwd()==D
    for name,h in PINS.items():assert sha(Z/name)==h,name
    assert sha(Z/(V+'.zip'))==VS
    source=(Z/'worker72.py').read_text()
    source=source.replace("'V72_','LMFS_'","'V72_','V73_','V74_','LMFS_'")
    source=source.replace("def now():","ARMS.update(objects='V74_OBJECTS',numeric='V74_NUMERIC',minimum='V74_MINIMUM',reader='V74_READER')\ndef now():")
    compile(source,'worker74.py','exec')
    path=Z/'worker74.py'
    if stage:
        if not path.exists():
            with path.open('x')as f:f.write(source)
        if not (D/(V+'.zip')).exists():shutil.copyfile(Z/(V+'.zip'),D/(V+'.zip'))
        if not (D/V).exists():subprocess.run([sys.executable,'-B',str(path),'stage',V,VS],check=True)
    assert path.read_text()==source and sha(D/(V+'.zip'))==VS
    with zipfile.ZipFile(Z/(V+'.zip'))as z:
        for n in z.namelist():assert (D/V/n).read_bytes()==z.read(n)
def waitlog(name,marker,hours=4):
    path=Z/name
    end=time.monotonic()+hours*3600
    while time.monotonic()<end:
        check()
        if path.exists()and path.read_text().strip().endswith(marker):return
        time.sleep(30)
    raise TimeoutError(name)
def trial(g,name):
    prepare();model,flags=CHOICES[name]
    key='a'if g==4 else'b';seed=6101 if g==4 else 6102;tag='z7'+name+'_'+key
    if model.startswith('z7h')and (Z/(model+'.deferred')).exists():log('deferred',model);return
    if model.startswith('z7'):wait_job(model,6400)
    assert not (D/tag).exists()
    ready(g);check();log('trial',tag,g,model,flags)
    with (D/(tag+'.log')).open('x')as f:
        subprocess.run([sys.executable,'-B','-u','final7/worker74.py','run',str(g),tag,V,str(seed),base+flags,model],check=True,stdout=f,stderr=subprocess.STDOUT,timeout=2050)
    wait_job(tag,10);report(tag)
def train(kind):
    assert kind in ('reader','script')
    prepare()
    wait_job('z7'+kind,4600)
    ready(4);check()
    # Allow space for the full trainer checkpoint and BF16 merge, plus existing backup and verification headroom.
    if shutil.disk_usage(D).free<86*2**30 or now()>=datetime(2026,12,25,12,tzinfo=F):
        with (Z/('z7h'+kind+'.deferred')).open('x')as f:f.write(str(now())+' '+str(shutil.disk_usage(D).free))
        log('deferred for headroom or time',kind);return
    log('dual teacher loss',kind)
    with (Z/('fit75_'+kind+'.log')).open('x')as f:
        subprocess.run(['bash','final7/fit75.sh',kind],check=True,timeout=2100,stdout=f,stderr=subprocess.STDOUT)
    wait_job('z7h'+kind,10);log('finished dual teacher loss',kind)
def probe(g,model):
    assert model in ('vh71','z7reader','z7script','z7hreader','z7hscript')
    if (Z/(model+'.deferred')).exists():log('deferred',model);return
    wait_job(model,6000)
    prepare();ready(g);check()
    label='pr_'+model
    env={k:v for k,v in os.environ.items()if not k.startswith(('LMFS_','V6_','V7_','V71_','V72_','V73_','V74_','SPRINT_'))}
    env.update(CUDA_VISIBLE_DEVICES=str(g),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',TOKENIZERS_PARALLELISM='false')
    log('probe',label,g)
    with (Z/(label+'.log')).open('x')as f:
        subprocess.run([str(D.parents[1]/'.venv-vllm/bin/python'),'-B','-u','final7/probe75.py',str(g),model,label],
                       check=True,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=2500)
    r=json.loads((Z/label/'finish.json').read_bytes())
    assert r['rows']==96 and r['weight']==json.loads((D/model/'approved.json').read_bytes())['weight']
    log('probe done',label)
def queue(g):
    assert g in (4,5)
    with (Z/f'phase2_{g}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare();log('await wave',g);waitlog(f'wave{g}.log','done '+str(g))
        if g==4:
            train('reader');train('script')
        for name in (['arconly','mathonly','proof','fastjoint'] if g==4 else ['fastjoint','proof','mathonly','arconly']):trial(g,name)
        if g==5:
            for name in ['vh71','z7reader','z7script','z7hreader','z7hscript']:probe(g,name)
        for name in (['floor','floorzoom','flexproof','reader','script','hreader','hscript'] if g==4 else ['hscript','hreader','script','reader','flexproof','floorzoom','floor']):trial(g,name)
        log('phase2 complete',g)
if __name__=='__main__':
    os.umask(0o077)
    os.environ.update(TZ='Asia/Shanghai',CUDA_DEVICE_ORDER='PCI_BUS_ID',SPRINT_SHARED='4',SPRINT_QUESTIONS='2',PYTHONDONTWRITEBYTECODE='1')
    if sys.argv[1]=='stage':prepare(True);log('ready')
    else:queue(int(sys.argv[1]))
