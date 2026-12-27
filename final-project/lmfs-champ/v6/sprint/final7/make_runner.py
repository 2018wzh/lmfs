"""Build one pinned harness with independently selectable budget and image policies."""
from pathlib import Path
import hashlib,json,zipfile,sys
D=Path(__file__).resolve().parent
V=D.parent/'v71'
def sha(b):return hashlib.sha256(b).hexdigest()
def source():
    path=V/'flex71.zip'
    assert sha(path.read_bytes())=='455430332e3856ec53b35ca2f78b58ff10e41c22833283dc3b967da0a3afbb03'
    with zipfile.ZipFile(path) as z:
        return {k:z.read(k) for k in z.namelist()}
def replace(files,name,old,new):
    b=files[name]
    assert b.count(old.encode())==1,(name,old,b.count(old.encode()))
    files[name]=b.replace(old.encode(),new.encode())
def instrument(f):
    p='harness/trace_log.py'
    replace(f,p,'def emit(event,**data):', '''_local_events=contextvars.ContextVar("eval_events",default=None)
def begin_local():
    # The Dev evaluator owns the list, never the solver or search procedure.
    sink={"events":[],"dropped":0,"start":time.monotonic()}
    return sink,_local_events.set(sink)
def finish_local(sink,key):
    _local_events.reset(key)
    return dict(events=list(sink["events"]),dropped=sink["dropped"])
def emit(event,**data):
    local=_local_events.get()
    if local is not None:
        if len(local["events"])>=192:local["dropped"]+=1
        else:local["events"].append(dict(event=event,ms=round(1000*(time.monotonic()-local["start"]),2),fields=data))''')
    replace(f,p,'if c is None or _log.get() is None:', 'if c is None or (_log.get() is None and _local_events.get() is None):')
    replace(f,p,'temperature=getattr(req,"temperature",None),constrained=',
            '''seed=getattr(req,"seed",None),prompt_sha=digest(prompt) if isinstance(prompt,str) else None,
             temperature=getattr(req,"temperature",None),constrained=''')
    p='sprint_eval.py'
    replace(f,p,'class Trace(impl.Trace):','from harness import trace_log as events\n\nclass Trace(impl.Trace):')
    replace(f,p,'''            return dataclasses.replace(r,seed=(SEED*4099+self.n)%2147483647)
        return r''','''            r=dataclasses.replace(r,seed=(SEED*4099+self.n)%2147483647)
        im=getattr(r,"image",None)
        data=im.encode() if isinstance(im,str) else im
        events.emit("dispatch",order=self.n,request=r.request_id,temperature=r.temperature,seed=r.seed,
                    limit=r.max_tokens,prompt_sha=events.digest(r.prompt),image_sha=hashlib.sha256(data).hexdigest() if data else None)
        return r
    def add(self,r,tag,req):
        super().add(r,tag,req)
        events.emit("response",request=req.request_id,stage=tag,status="ok" if r else "missing",
                    response_sha=events.digest(r.text) if r else None,finish=r.finish_reason if r else None,
                    tokens=len(r.token_ids) if r else None,elapsed=r.elapsed_ms if r else None)''')
    replace(f,p,'        try:\n            first=await','        sink,key=events.begin_local()\n        skip="not_requested"\n        try:\n            first=await')
    replace(f,p,'                verified=await','                skip="no_proposal"\n                verified=await')
    replace(f,p,"                    sub.diagnostics['verify']","                    skip='selected' if s.best_candidate() is verified else 'rejected'\n                    sub.diagnostics['verify']")
    replace(f,p,'        except asyncio.TimeoutError:', '''            else:skip="no_time" if s.safe_remaining_ms()<=50 else "ineligible"
        except asyncio.TimeoutError:
            skip="timeout"''')
    replace(f,p,'            sub.tag(ev.ERROR_TAGS.BACKEND_ERROR)','            skip="error"\n            sub.tag(ev.ERROR_TAGS.BACKEND_ERROR)')
    replace(f,p,'            await s.cancel_all()\n            s.purge()', '''            events.emit("final_decision",verify=skip,source=best.source if best else None,
                        remaining_ms=round(s.safe_remaining_ms(),2),submitted=bool(sub.final))
            try:
                await s.cancel_all()
                s.purge()
            finally:sub.diagnostics['z7']=events.finish_local(sink,key)''')
    p='harness/solvers.py'
    replace(f,p,'                if flexible.enabled() and code in cache:return cache[code]',
    '''                if flexible.enabled() and code in cache:
                    audit.emit("calc_sandbox",status="cached",code_hash=audit.digest(code))
                    return cache[code]''')
    replace(f,p,'''                r = await asyncio.to_thread(self.sandbox.eval_math_calc, code, timeout_s)''',
    '''                r = await asyncio.to_thread(self.sandbox.eval_math_calc, code, timeout_s)
                audit.emit("calc_sandbox",status=r.get("status"),code_hash=audit.digest(code),
                           error_type=r.get("error_type"),elapsed=r.get("elapsed_ms"))''')
    p='harness/flexible.py'
    replace(f,p,'from harness import math_guard','from harness import math_guard,trace_log')
    replace(f,p,"    out=[None]*4; used=[];used_caps=[];view=False",'''    out=[None]*4; used=[];used_caps=[];view=False
    fixed=os.getenv("V72_FIXED")=="1"
    original=os.getenv("V72_ORIGINAL")=="1"
    plan="untouched"''')
    replace(f,p,"        note(session,'flex_budget'",'''        trace_log.emit("branch_plan",fixed=fixed,original=original,view=plan,reason=reason,
                       skipped=[i for i in range(4) if i not in used])
        note(session,'flex_budget' ''')
    replace(f,p,'        results=await collect(session,[reqs[i] for i in numbers],end,detail)', '''        for i in numbers:
            req=reqs[i]
            trace_log.emit("calc_link",slot=i,request=req.request_id,view="zoom" if i==2 and view else "full",
                           limit=req.max_tokens,temperature=req.temperature,prompt_sha=trace_log.digest(req.prompt))
        results=await collect(session,[reqs[i] for i in numbers],end,detail)''')
    start=f[p].index(b'    if image and room()>=1.1:')
    end=f[p].index(b'    second=await run(chosen,deadline)',start)
    replace(f,p,f[p][start:end].decode(),'''    # Freeze the decision before any crop work. The prompt is byte-identical in both cells.
    seconds=room()
    limits=[160 if fixed else cap_for_time(seconds,rate,ceiling if i==2 else 160) for i in chosen]
    eligible=bool(image and seconds>=1.1)
    trace_log.emit("trigger",slots=chosen,limits=limits,reason=why,support=len(support),hard=hard,cut=cut,
                   available_ms=round(seconds*1000,2),rate=round(rate,3),eligible=eligible)
    plan="no_image" if not image else "short_deadline"
    if eligible:
        instruction=("Read the full image first. If there is a second panel, it is a magnified detail of the same image. "
                     "Never count it twice. Recheck the labels and use the observed quantities as Python variables. "
                     "Compute only the quantity requested.")
        reqs[2]=replace(reqs[2],prompt=pp.build_math_calc_prompt(prompt+'\\n'+instruction))
        plan="original_only"
        if not original:
            focused=await review_view(session,'math',why,deadline)
            if not current():return finish('cancelled','obsolete')
            plan="unavailable"
            if focused:
                img,_=focused
                reqs[2]=replace(reqs[2],image=img)
                view=True;plan="zoom"
    for i,cap in zip(chosen,limits):
        reqs[i]=replace(reqs[i],max_tokens=cap)
''')
    return f
def build(name,files):
    assert name.isalnum()
    for k,b in files.items():
        if k.endswith('.py'):compile(b,k,'exec')
        assert not k.startswith('/') and '..' not in k and k!='serving/launch_vllm.py'
    cfg=json.loads(files['candidate.json'])
    cfg.update(name=name,trace_schema=2,experiment_settings={'V72_FIXED':'0/1','V72_ORIGINAL':'0/1'})
    files['candidate.json']=json.dumps(cfg,indent=2).encode()
    target=D/(name+'.zip')
    with zipfile.ZipFile(target,'x')as z:
        for n,b in sorted(files.items()):
            info=zipfile.ZipInfo(n,(2026,12,25,0,0,0));info.external_attr=0o100600<<16
            z.writestr(info,b,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(target)as z:
        assert not z.testzip()
        z.extractall(D/name)
    manifest={'version':name,'zip':sha(target.read_bytes()),'files':{k:sha(v)for k,v in files.items()}}
    (D/(name+'.json')).write_text(json.dumps(manifest,indent=2,sort_keys=True))
    print(name,manifest['zip'],len(files))
if __name__=='__main__':build('matrix72',instrument(source()))
