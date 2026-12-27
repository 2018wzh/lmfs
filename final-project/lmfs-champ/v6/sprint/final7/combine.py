"""Qualification follow-ups. No access to response text, grades or bank identity in the execution path."""
import sys,os,fcntl,subprocess,time,datetime,shutil
from phase3 import Z,D,ready,now,F,check,sha,log,trial,defaults,CORE,prepare
from swap import rerun
MODELS={
    'qcase':('mb',',numeric,cases'),
    'pcase':('mb',',numeric,objects,cases'),
    'pcheck':('mb',',numeric,objects,cases,tails'),
    'proles':('mb',',numeric,objects,cases,tails,clues,word'),
    'pzoom':('mb',',numeric,objects,cases,flex,images,minimum'),
    'pfull':('mb',',numeric,objects,cases,flex,images,minimum,original'),
    'pcheck2':('mb',',numeric,objects,review,cases'),
    'vp':('vh71',',numeric,objects,cases'),
    'pt':('z7pt',',numeric,objects,cases'),
    'ptbase':('z7pt',',numeric,cases'),
    'mid':('z7mid',',numeric,objects,cases'),
    'midbase':('z7mid',',numeric,cases')}
def mid(g):
    if g==4:
        ready(g);check()
        if shutil.disk_usage(D).free<77*2**30:
            with (Z/'mid_deferred').open('x')as f:f.write(str(now())+' '+str(shutil.disk_usage(D).free))
            log('mid deferred');return
        assert sha(Z/'midpoint.sh')=='f34279147203f14a66d8500e38fb6e774b16381715ee49f3d158fdb313e772b1'
        with (Z/'midpoint.log').open('x')as f:
            subprocess.run(['bash','final7/midpoint.sh'],stdout=f,stderr=subprocess.STDOUT,timeout=1200,check=True)
        log('midpoint complete')
def main(g):
    assert g in (4,5)
    prepare()
    with (Z/f'combine{g}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log('waiting for early probe',g)
        while not (Z/f'early{g}.log').read_text().strip().splitlines()[-1].startswith('completed '+str(g)+' '):
            check()
            if now()>=datetime.datetime(2026,12,25,8,tzinfo=F):raise TimeoutError('early')
            time.sleep(30)
        mid(g)
        # The other four passers receive the reversed-slot validation too.
        swapkey='a' if g==5 else'b'
        for tag in ['flexproof','rcases','rlangroles','rpict']:
            rerun(g,'z7'+tag+'_'+swapkey,'z7swap'+tag+'_'+swapkey)
        first=['qcase','pcase','pcheck','proles','pzoom','pfull','pcheck2','vp','pt','ptbase','mid','midbase']
        second=['pcase','qcase','ptbase','pt','midbase','mid','pfull','pzoom','vp','pcheck2','proles','pcheck']
        for tag in (first if g==4 else second):
            if now()>=datetime.datetime(2026,12,25,10,30,tzinfo=F)or (Z/'combine.pause').exists():break
            model,addition=MODELS[tag]
            if model=='z7mid'and not(D/'z7mid/approved.json').exists():
                log('midpoint unavailable',g);continue
            trial(g,'z7c'+tag+('_a'if g==4 else'_b'),model,CORE+addition,6101 if g==4 else 6102)
        log('combined complete',g)
if __name__=='__main__':
    defaults();main(int(sys.argv[1]))
