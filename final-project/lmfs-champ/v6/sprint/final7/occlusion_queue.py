"""Independent image-only causal audit, queued after matched command-format checks."""
from phase3 import D,Z,check,ready,now,F,log,defaults,sha
from pathlib import Path
import sys,datetime,fcntl,time,subprocess,json,os
def main(g):
    assert g in (4,5) and __debug__
    with (Z/'native'/f'intervention{g}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=Z/'native'/f'after{g}.log'
        log('waiting for control audit',g)
        while not marker.read_text().strip().endswith('ready '+str(g)):
            check()
            if now()>datetime.datetime(2026,12,25,15,tzinfo=F):raise TimeoutError('controls')
            time.sleep(40)
        assert sha(Z/'intervene.py')=='a120e059264d5b57f40dc743c0e12ec95fa518a3725c265b6dc402259c5f0e7b'
        for name in (['z7native','z7native3','z7native4'] if g==4 else ['z7native2','z7retain','z7retainlow']):
            tag='mask_'+name
            if not(D/name/'approved.json').is_file():continue
            ready(g);check()
            with (Z/'native'/(tag+'.log')).open('x')as fp:
                log('intervention',name,g)
                subprocess.run([str(D.parents[1]/'.venv-vllm/bin/python'),'-B','-u',str(Z/'intervene.py'),str(g),name,tag,'108'],
                   cwd=Z,stdout=fp,stderr=subprocess.STDOUT,timeout=900,check=True)
            r=json.loads((Z/tag/'finish.json').read_bytes())
            assert r['n']==108 and sha(Z/tag/'fine.jsonl')==r['sha']
            log('finished',tag)
        log('intervention done',g)
if __name__=='__main__':defaults();main(int(sys.argv[1]))
