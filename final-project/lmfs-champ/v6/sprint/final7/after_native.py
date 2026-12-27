"""Recheck the full raw+chat challenge, then the originally pending switched-slot controls."""
import json,sys,time,os,datetime,fcntl,subprocess
from native_compare import defaults,now,F,check,D,Z,ready,log,sha
def run(g):
    defaults();assert g in (4,5)
    marker=Z/'native'/f'compare{g}.log'
    with (Z/'native'/f'after{g}.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log('waiting for native comparisons',g)
        while not marker.read_text().strip().endswith('comparisons complete '+str(g)):
            check()
            if now()>=datetime.datetime(2026,12,25,14,0,tzinfo=F):raise TimeoutError('previous comparisons')
            time.sleep(40)
        assert sha(Z/'probe85.py')=='51753871cc5a73007bc753419535ad43ca33e5d205012a058a1e1be5b413b9b6'
        model='z7native'if g==5 else'mb'
        tag='probe85_'+model
        ready(g);check();log('audit',tag,g)
        with (Z/'native'/(tag+'.log')).open('x')as f:
            subprocess.run([str(D.parents[1]/'.venv-vllm/bin/python'),'-B','-u',str(Z/'probe85.py'),str(g),model,tag,'24'],
                check=True,stdout=f,stderr=subprocess.STDOUT,timeout=1800)
        r=json.loads((Z/tag/'finish.json').read_bytes())
        assert r['n']==93 and r['sha']==sha(Z/tag/'out.jsonl')
        log('audit complete',tag)
        from phase81 import cross
        key='b'if g==4 else'a'
        cross(g,'z7ezoom_'+key,'z7swapezoom_'+key)
        log('ready',g)
if __name__=='__main__':run(int(sys.argv[1]))
