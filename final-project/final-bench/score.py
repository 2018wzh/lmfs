import sys,asyncio,statistics,math,hashlib,collections
from types import SimpleNamespace
from cases import *
sys.path[:0]=['../final-project-arena','full/benchmark/eval16']
from lmfs_eval import grading
D=pathlib.Path
cards={t['id']:(t,SimpleNamespace(**c)) for t,c in cases()}
def read(path):
    return [json.loads(l) for l in path.read_text(encoding='utf8').splitlines() if l.strip()] if path.exists() else []
cache=D('tested.jsonl')
tested={x[0]:x[1:] for x in read(cache)}
lock=asyncio.Semaphore(3)
async def judge(r):
    t,c=cards[r['id']]
    assert t['tiles']==r['tiles'] and t['kind']==r['kind']
    ans=r['answer']
    if c.kind=='object':return ('correct' if grading.norm(ans) in grading.aliases('object',c.reference) else 'wrong'),'first_guess'
    if c.kind!='code':return grading.grade(c,ans,False)
    key=hashlib.sha256((ans+'\0'+c.reference).encode()).hexdigest()
    if key not in tested:
        async with lock:
            status,reason=await grading.code_grade(ans,c.reference,True)
            tested[key]=(status,reason)
            if not reason.startswith('docker'):
                with cache.open('a',encoding='utf8') as f: print(json.dumps([key,status,reason]),file=f)
    return tested[key]
def csvout(name,rows):
    with open(name+'.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
async def main():
    summary=[];detail=[]
    for name in ('Qwen3.5-4B-Base','gemma-3-4b-pt','ecnu-plus','ecnu-max'):
        rows=read(D(name+'.jsonl'))
        if not rows:continue
        assert len(rows)==len(set(r['id'] for r in rows))
        results=await asyncio.gather(*(judge(r) for r in rows))
        print(name,len(rows),collections.Counter(b for a,b in results if a=='review'),flush=True)
        for r,(s,why) in zip(rows,results):
            r['correct']=int(s=='correct')
            r['review']=int(s=='review')
            detail.append(dict(model=name,id=r['id'],kind=r['kind'],status=s,reason=why,tokens=r['tokens'],seconds=r['seconds'],batch=r['batch'],peak_bytes=r.get('peak',''),tiles=r['tiles'],finish=r.get('finish',''),answer="'"+r['answer']))
        for kind in ['arc','picture','poem','riddle','math','code','cast','object','ALL7','ALL8']:
            g=[r for r in rows if kind==r['kind'] or kind=='ALL8' or (kind=='ALL7' and r['kind']!='object')]
            if not g:continue
            n=len(g)
            ok=sum(r['correct'] for r in g)
            times=sorted(r['seconds'] for r in g)
            toks=sum(r['tokens'] for r in g)
            peak=max(r.get('peak',0) for r in g)
            summary.append(dict(model=name,kind=kind,n=n,correct=ok,review=sum(r['review'] for r in g),accuracy_pct=round(ok*100/n,2),p50_s=round(statistics.median(times),3),p95_s=round(times[math.ceil(n*.95)-1],3),mean_tokens=round(toks/n,2),tokens_per_request_second=round(toks/sum(times),2),batch_tps=round(toks/sum(r['seconds']/r['batch'] for r in g),2) if peak else '',peak_GiB=round(peak/2**30,3) if peak else 'NA',reserved_GiB=round(max(r['reserved'] for r in g)/2**30,3) if peak else 'NA'))
    if summary:csvout('summary',summary);csvout('details',detail)
asyncio.run(main())

