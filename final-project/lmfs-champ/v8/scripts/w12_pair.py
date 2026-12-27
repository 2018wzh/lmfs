"""Offline pk.Game replay. Run from v8 with PYTHONPATH=runtime;../../final-project-arena.
No prompts, labels or Dev-derived features are supplied to fitting code.
Object is a simulated binary oracle, not live language inference.
"""
import asyncio, base64, io, itertools, json, os, random, statistics, sys, zlib
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
from practice import pk
from harness import hybrid_decision as h
from harness.arc_calibrator import estimate
from harness.session import QuestionSession, Candidate
from harness.object_policy import ObjectPolicy, ObjectDecision

def read(tag):
    return json.loads(zlib.decompress(base64.b64decode(Path('status/w12_'+tag+'.b64').read_bytes())))

rows=read('replay')
if '--proxy' in sys.argv:
    # Sensitivity run only. An answer's presence substitutes for clearing the V7 gate.
    conf=[[.55 if r[5] else None,.55 if r[6] else None] for r in rows]
else:
    conf=read('scores')
assert len(rows)==len(conf)==448
assert sum(c[1] is not None for c in conf)>300
pool={k:[] for k in pk.PLAN}
for r,c in zip(rows,conf):
    pool[r[0]].append(r+c)
assert all(len(a)==56 for a in pool.values())
# Length not stored in the evaluation trace. Marginalize on training CPU successes only.
cpu=statistics.mean(estimate(r[2],True) for r in map(json.loads,open('status/w12_arc.jsonl')) if r[4])
im=io.BytesIO()
Image.new('RGB',(9,9)).save(im,'PNG')
img='data:image/png;base64,'+base64.b64encode(im.getvalue()).decode()
setup=pk.Setup(cards=[pk.Card(kind=k,prompt='replay',image=img,hint='hint') for k in pk.PLAN])
hybrid={'P0','NoShadow'}
original_accuracy=h.accuracy

def calibrated(s):
    if getattr(s,'cpu_arc',False):
        return cpu
    return original_accuracy(s)

class OraclePolicy(ObjectPolicy):
    async def _generate_candidates(self,*args,**kw):
        return self.names[:3]

    async def _direct_action(self,context,mode,*args,**kw):
        return ObjectDecision('answer' if mode=='guess' else 'ask',self.names[0],self.mode,0.)

async def object_round(g,arms,seed):
    # Two complementary public binary splits. All policies share the same candidate order.
    names=['item'+str(i) for i in range(64)]
    rng=random.Random(seed)
    target=rng.choice(names)
    events=[]
    while g.phase=='answer':
        t=g.active
        policy=OraclePolicy('adaptive_ef')
        policy.names=names
        os.environ['V8_OBJECT_COMP']='1' if arms[t] in hybrid else '0'
        async def score(q,tokens):
            n=len(names)
            return SimpleNamespace(probs=[1/n]*min(3,n)+[max(0,n-3)/n])
        d=await policy.decide(dict(active=t,team=t,phase='answer',prompt='object',turn=g.turn,events=events),None,score_fn=score)
        action=d.action
        if action=='ask':
            subset=names[:max(1,len(names)//2)]
            verdict='yes' if target in subset else 'no'
            names=subset if verdict=='yes' else names[len(subset):]
        else:
            verdict='correct' if d.text==target else 'wrong'
            if verdict=='wrong' and d.text in names:names.remove(d.text)
        g.play(t,action,d.text)
        g.judge(verdict)
        events.extend(g.events[-2:])

def decision(g,t,a,row,opp):
    k,fast,end,_,_,has_fast,has_end,rule,cf,ce=row
    s=QuestionSession(str(g.number),k,None,state=dict(kind=k,team=t,score=g.score,used=g.used,events=[],prompt=''))
    s.opponent=opp
    for ms in range(0,19001,200):
        s.remaining_ms=lambda:20000-ms
        done=end<=5000+ms
        s.cpu_arc=a in hybrid and done and bool(rule)
        c=ce if done else cf
        valid=bool(has_end if done else fast<=5000+ms and has_fast)
        if valid and c is not None:
            s.candidates=[Candidate('x',c,True,'replay',0)]
        if a=='Instant' or (a=='V7' and (s.should_buzz() or k=='cast' and ms>=800)) or (a in hybrid and h.buzz(s)):
            break
        if a=='V7' and k!='cast':
            ms=20000
            break
    p=h.accuracy(s)
    return ms,p,s

async def game(x,y,i):
    arms=dict(A=x,B=y)
    g=pk.Game(setup)
    g.online=dict(A=True,B=True)
    opp={t:h.Opponent() for t in arms}
    delays=[]; errors=[]; timeouts=0
    for j,k in enumerate(pk.PLAN):
        g.judge('start' if not j else 'next')
        g.phase_to('buzz',20)
        row=pool[k][i*2+j%2]
        ds={t:decision(g,t,arms[t],row,opp[t]) for t in arms}
        first=min(arms,key=lambda t:ds[t][0])
        ms=ds[first][0]
        if ms>=20000:
            g.deadline=0
            g.tick()
            continue
        delays.append(ms)
        g.play(first,'buzz')
        if k=='object':
            await object_round(g,arms,6101+i*16+j)
            continue
        elapsed=0
        while g.phase=='answer':
            t=g.active
            a=arms[t]
            s=ds[t][2]
            s.state.update(inherited=g.inherited)
            if k=='cast':
                g.play(t,'pick',next(n for n in range(1,10) if n not in g.tiles))
            limit=1000*g.phase_seconds
            s.remaining_ms=lambda:limit
            free=not s.best_candidate() and k in ('picture','cast','poem','math')
            if a in hybrid and h.help_worth(s,free):
                g.play(t,'help')
                limit+=10000
            available=5000+ms+(elapsed if a=='P0' else 0)
            _,fast,end,early,final,fok,eok,*_=row
            done=end<=available+limit-300
            ok=final if done else early
            if (done and eok) or (not done and fok and fast<=available+limit-300):
                g.play(t,'answer','A')
            else:
                g.deadline=0
                g.tick()
                timeouts+=1
                ok=0
            errors.append((ds[t][1]-ok)**2)
            elapsed+=min(limit,max(0,end-available))
            g.judge('correct' if ok else 'wrong')
            opp[pk.other(t)].results.setdefault(k,[]).append(bool(ok))
        opp[pk.other(first)].delays.append(ms/1000)
    assert len(g.events)>16
    g.judge('next')
    assert g.phase=='finished'
    return g.score['A']-g.score['B'],g.score,errors,delays,timeouts

async def main():
    h.accuracy=calibrated
    for x,y in itertools.combinations(['P0','Instant','V7','NoShadow'],2):
        margins=[]; pts=[]; err=[]; buzz=[]; to=0
        for i in range(28):
            for a,b in ((x,y),(y,x)):
                diff,s,e,d,n=await game(a,b,i)
                margins.append(diff if a==x else -diff)
                pts.append(s['A' if a==x else 'B'])
                err.extend(e);buzz.extend(d);to+=n
        print(x,y,sum(m>0 for m in margins),margins.count(0),sum(m<0 for m in margins),
              round(statistics.mean(pts),2),round(statistics.mean(margins),2),
              round(statistics.mean(err),4),sorted(buzz)[int(.95*len(buzz))],to)
if __name__=='__main__': asyncio.run(main())
