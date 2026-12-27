"""A single permitted P305T/MB transfer trial after the controlled main comparisons."""
from pathlib import Path
from datetime import datetime
import sys,time,subprocess,fcntl,shutil
from phase3 import Z,D,now,F,check,ready,sha,defaults,prepare,trial,CORE,wait_job,log
def main(g):
    assert g in (4,5)
    defaults()
    prepare()
    assert sha(Z/'fitpt.sh')=='c7cc05c3166064cca4725a03ee866fa6ff21e05f98a3e5cfe376473a1e523690'
    assert sha(Z/'pt_stage.py')=='fbeabeac032cc82fe15cdd95bb6ca0a3db27066995089c3e487307a6561a5758'
    log('await roles',g)
    while True:
        check()
        if now()>=datetime(2026,12,25,10,tzinfo=F):raise TimeoutError('phase3')
        if (Z/f'phase3_{g}.log').read_text().strip().endswith('phase3 complete '+str(g)):break
        time.sleep(55)
    if g==4:
        ready(4);check()
        if shutil.disk_usage(D).free<=70*2**30:
            with (Z/'pt.space').open('x')as f:f.write(str(now())+' '+str(shutil.disk_usage(D).free))
            log('deferred, check storage');return
        log('training picture',g)
        with (Z/'train_pt.log').open('x')as f:
            subprocess.run(['bash','final7/fitpt.sh'],stdout=f,stderr=subprocess.STDOUT,timeout=1800,check=True)
    else:
        while not (D/'z7pt/exit').exists():
            if (Z/'pt.space').exists():log('awaiting storage');return
            check()
            if now()>=datetime(2026,12,25,11,tzinfo=F):raise TimeoutError('pt')
            time.sleep(30)
    wait_job('z7pt',10);log('evaluate',g)
    trial(g,'z7pttransfer_'+('a'if g==4 else'b'),'z7pt',CORE,6101 if g==4 else 6102)
    log('done',g)
if __name__=='__main__':
    g=int(sys.argv[1]);assert g in (4,5)
    with (Z/f'pt{g}.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(g)
