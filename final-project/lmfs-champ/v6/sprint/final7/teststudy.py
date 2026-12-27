"""Run the final paired test-target trial only within the training window and disk reserve."""
import fcntl,sys,os,subprocess,datetime,time,shutil
from phase3 import Z,D,defaults,log,ready,wait_job,check,now,F,CORE,sha,trial
from confirm78 import job
def main(g):
    defaults()
    assert __debug__ and g in (4,5) and D==__import__('pathlib').Path.cwd()
    with (Z/f'teststudy{g}.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log('await confirmations',g)
        while not (Z/f'confirm{g}.log').read_text().strip().endswith('confirmations done '+str(g)):
            check()
            if now()>=datetime.datetime(2026,12,25,11,45,tzinfo=F):raise TimeoutError('confirm')
            time.sleep(60)
        if g==4:
            ready(4);check()
            if shutil.disk_usage(D).free<=71*2**30 or now()>=datetime.datetime(2026,12,25,11,55,tzinfo=F):
                with (Z/'case_deferred').open('x')as f:f.write(str(now())+' '+str(shutil.disk_usage(D).free))
                log('hold for space or time');return
            assert sha(Z/'fit79.sh')=='11cb35932301352a236eef47cd47e0581d67531720a5609380e692f81e0ede66'
            assert sha(Z/'stage79.py')=='c4af58f409d1bbd3750644d900865bfa37ef4a2c7011ea55106862cd50415bd8'
            log('training test triples')
            with (Z/'fit79.log').open('x')as fp:
                subprocess.run(['bash','final7/fit79.sh'],stdout=fp,stderr=subprocess.STDOUT,check=True,timeout=1500)
        while not (D/'z7tests/exit').is_file():
            check()
            if (Z/'case_deferred').exists():log('deferred');return
            if now()>=datetime.datetime(2026,12,25,12,15,tzinfo=F):raise TimeoutError('tests')
            time.sleep(25)
        wait_job('z7tests',5)
        key='a' if g==4 else 'b';seed=6101 if g==4 else 6102
        for name,flags in [('ref',''),('case',',numeric,cases'),('mix',',numeric,objects,cases')]:
            trial(g,'z7t'+name+'_'+key,'z7tests',CORE+flags,seed)
        for name,flags in [('core',',numeric,objects,evidence,cases'),('flex',',numeric,objects,evidence,cases,flex,images,minimum,original')]:
            job(g,'z7t'+name+'_'+key,'z7tests',CORE+flags,seed)
        log('study complete',g)
if __name__=='__main__':main(int(sys.argv[1]))
