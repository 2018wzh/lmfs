"""Matched Dev 28 harness evaluation. No hints, no cross-question state or external services."""
from pathlib import Path
import asyncio, dataclasses, hashlib, json, os, time, sys
import evaluate_v6 as impl
from contracts import prompt_protocol as pp
from harness.solvers import code_submission, build_solver_registry,create_session_for_question

ev=impl.ev
ROOT=Path(__file__).resolve().parent
assert Path(impl.__file__).resolve().parent==ROOT==ev.ROOT
assert hashlib.sha256((ROOT/'contracts/split_manifest.json').read_bytes()).hexdigest()=='166a7f93067eeb0ea26083f75edfd08020ca42cde0a1a1ed11551153ba275d2d'
assert hashlib.sha256((ROOT/'contracts/prompt_protocol.py').read_bytes()).hexdigest()=='0a804d5648cae2dc8429df2682b38631ef6207494ed1f31c8b8a2de7f2362473'
assert os.getenv('V6_VERSE_MODE') in ('title','anchor','forward')
SEED=int(os.environ['SPRINT_SEED'])

from harness import trace_log as events

class Trace(impl.Trace):
    """Pair all generation draws with the same per-question stream. No question IDs in solving decisions."""
    def __init__(self,real,sub):
        super().__init__(real,sub)
        self.n=0
        self._gate=getattr(real,'_gate',None)
        if self._gate is not None:self.request_scope=real.request_scope
    def seeded(self,r):
        self.n+=1
        if r.temperature>0 and r.seed is None:
            r=dataclasses.replace(r,seed=(SEED*4099+self.n)%2147483647)
        im=getattr(r,"image",None)
        data=im.encode() if isinstance(im,str) else im
        if isinstance(data,tuple):
            data=b"".join(hashlib.sha256(z.encode()if isinstance(z,str)else z).digest()for z in data)
        events.emit("dispatch",order=self.n,request=r.request_id,temperature=r.temperature,seed=r.seed,
                    native=bool(r.native),images=len(im)if isinstance(im,tuple)else int(bool(im)),
                    native_open=r.native and r.prompt.count('<think>')==1 and '</think>'not in r.prompt,
                    limit=r.max_tokens,prompt_sha=events.digest(r.prompt),image_sha=hashlib.sha256(data).hexdigest() if data else None)
        return r
    def add(self,r,tag,req):
        super().add(r,tag,req)
        events.emit("response",request=req.request_id,stage=tag,status="ok" if r else "missing",
                    response_sha=events.digest(r.text) if r else None,finish=r.finish_reason if r else None,
                    tokens=len(r.token_ids) if r else None,elapsed=r.elapsed_ms if r else None)
    async def generate(self,r):
        return await super().generate(self.seeded(r))
    async def generate_many(self,reqs,**kw):
        return await super().generate_many([self.seeded(x) for x in reqs],**kw)
    async def score(self,prompt,ids,image=None):
        s=await self.real.score(prompt,ids,image)
        self.sub.requests.append(dict(stage='score',elapsed_ms=s.elapsed_ms,max_tokens=1))
        return s

def grading_text(k,choice):
    if k=='code':return code_submission(choice)
    if not choice or not choice.valid:return ''
    if k=='arc':
        try:return pp.grid_to_compact(json.loads(choice.answer))
        except (KeyError,TypeError,ValueError):return ''
    return choice.answer

class Player(ev.Solver):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.variants=build_solver_registry(sandbox=self.sandbox,math_multi_calc=True,cast_ensemble=True,
            cast_temperature=2.394996992501495,code_codet=True,arc_cpu_solver=True,enable_arc_search=True,
            arc_search_budget_s=4.0,object_policy='adaptive_ef')
    async def solve(self,q):
        if q.kind=='object':return await super().solve(q)
        start=time.monotonic()
        k=q.kind
        sub=ev.Submission(q.id,k)
        image=q.image
        tiles=[]
        if k=='cast':
            image,tiles,digest=ev.cast_mask(q.id,q.image)
            sub.diagnostics.update(visible_tiles=tiles,masked_image_sha256=digest)
        state=dict(id=q.id,kind=k,remaining=30 if k=='code' else 10,prompt=q.prompt,image=image,hint='',events=[],tiles=tiles)
        s=create_session_for_question(state,Trace(self.backend,sub),sandbox=self.sandbox,solvers=self.variants)
        sink,key=events.begin_local()
        skip="not_requested"
        try:
            first=await asyncio.wait_for(s.solver.fast(s),timeout=s.safe_remaining_ms()/1000 if k in ('code','arc','math') else 6)
            s.record_candidate(first)
            sub.fast=grading_text(k,first)
            sub.fast_ms=(time.monotonic()-start)*1000
            if first:sub.diagnostics['first_source']=first.source
            if k=='code':sub.diagnostics['fast_ast_error']=first.meta.get('ast_error') if first else 'no_fast'
            if k=='cast' and first:sub.diagnostics['cast_multi']=first.meta
            if k=='poem':sub.diagnostics['missing_chars']=pp.extract_poem_skeleton(q.prompt).missing_count
            if s.safe_remaining_ms()>50 and s.solver.can_verify(s,first):
                skip="no_proposal"
                verified=await asyncio.wait_for(s.solver.verify(s),timeout=max(.01,s.safe_remaining_ms()/1000.))
                s.record_candidate(verified,protect_valid=True)
                if verified:
                    skip='selected' if s.best_candidate() is verified else 'rejected'
                    sub.diagnostics['verify']=dict(source=verified.source,meta=verified.meta,
                        changed=grading_text(k,verified)!=sub.fast,selected=s.best_candidate() is verified)
            else:skip="no_time" if s.safe_remaining_ms()<=50 else "ineligible"
        except asyncio.TimeoutError:
            skip="timeout"
            sub.tag(ev.ERROR_TAGS.TIMEOUT)
        except Exception as e:
            skip="error"
            sub.tag(ev.ERROR_TAGS.BACKEND_ERROR)
            sub.diagnostics['solver_error']=dict(type=type(e).__name__,message=str(e)[:240])
        finally:
            best=s.best_candidate()
            sub.final=grading_text(k,best)
            if hasattr(s,'v71_log'):sub.diagnostics['v71']=list(s.v71_log)
            if best:sub.diagnostics['final_source']=best.source
            events.emit("final_decision",verify=skip,source=best.source if best else None,
                        remaining_ms=round(s.safe_remaining_ms(),2),submitted=bool(sub.final))
            try:
                await s.cancel_all()
                s.purge()
            finally:sub.diagnostics['z7']=events.finish_local(sink,key)
        sub.final_ms=(time.monotonic()-start)*1000
        if not sub.fast_ms:sub.fast_ms=sub.final_ms
        primary=next((r for r in sub.requests if r.get('stage')=='fast' and 'raw_empty' in r),None)
        sub.diagnostics['output_flags']={key:primary[key] if primary else None for key in ('raw_empty','think_overflow','clean_empty')}
        sub.diagnostics['output_flags']['final_empty']=not bool(sub.final)
        if not sub.final:sub.tag(ev.ERROR_TAGS.EMPTY_OUTPUT)
        return sub

if __name__=='__main__':
    assert __debug__ and sys.argv[sys.argv.index('--split')+1]=='dev'
    if os.getenv('LMFS_SHARED')=='1':
        from serving import launch_vllm
        from serving.shared_profile import from_environment
        cmd=launch_vllm.command
        total=int(os.environ['SPRINT_DEVICE_MIB'])
        def sized(*args,**kwargs):
            argv,profile=from_environment(cmd(*args,**kwargs),total)
            i=argv.index('--limit-mm-per-prompt')+1
            assert json.loads(argv[i])==dict(image=1,video=0)
            argv[i]='{"image":2,"video":0}' 
            assert profile is not None
            with (ROOT.parent/'observed_profile.json').open('x') as fp:
                json.dump(profile,fp,indent=2)
            from serving.backend import lora_args
            return argv+lora_args()
        launch_vllm.command=sized
    ev.Solver=Player
    ev.main()
