"""V6 Dev-only integration: V5 public input contract and offline judge, opt-in V6 solvers."""
import asyncio
import os
from pathlib import Path
from dataclasses import asdict
import hashlib,json,time
from eval import eval_dev as ev
from harness.solvers import build_solver_registry,create_session_for_question
from harness.arc_v6 import solve_arc_cpu as new_arc
from contracts import prompt_protocol as pp
ROOT=Path(__file__).resolve().parent
assert Path(ev.__file__).resolve().is_relative_to(ROOT)
assert hashlib.sha256(Path(ev.__file__).read_bytes()).hexdigest()=='1ec444a3f8036b9aec66e655cb39a9c699efc7a702c52cca75f43aecc5949d3f'
assert "remote_bank_sha256" not in Path(ev.__file__).read_text().split("def read_dev(")[1].split("def public_questions")[0] or 'manifest["bank_sha256"][bank]' in Path(ev.__file__).read_text()
if os.getenv("V6_ARC_RULES")=="1":
    ev.solve_arc_cpu=lambda pairs,grid,budget_ms=50:new_arc(pairs,grid,180)
elif os.getenv("V6_ARC_RULES")=="2":
    from harness.arc_more import solve_arc_cpu as extra_arc
    ev.solve_arc_cpu=lambda pairs,grid,budget_ms=50:extra_arc(pairs,grid,180)
elif os.getenv("V6_ARC_RULES")=="3":
    from harness.arc_relations import solve_arc_cpu as relational_arc
    ev.solve_arc_cpu=lambda pairs,grid,budget_ms=50:relational_arc(pairs,grid,180)
class Trace:
    def __init__(self,real,sub):
        self.real=real
        self.tokenizer=real.tokenizer
        self.sub=sub
    def add(self,r,tag,req):
        if not r:return
        self.sub.requests.append(dict(stage=tag,**asdict(r),max_tokens=req.max_tokens,
             **ev.output_flags(r.text,ev.clean(r.text))))
    async def generate(self,req):
        result=await self.real.generate(req)
        self.add(result,'fast' if not self.sub.requests else 'repair',req)
        return result
    async def generate_many(self,reqs,**kwargs):
        outs=await self.real.generate_many(reqs,**kwargs)
        for q,r in zip(reqs,outs):self.add(r,'calc' if self.sub.kind=='math' else 'branch',q)
        return outs
    async def score(self,prompt,ids,image=None):
        x=await self.real.score(prompt,ids,image)
        self.sub.requests.append(dict(stage='two_tiles',elapsed_ms=x.elapsed_ms,max_tokens=1))
        return x
    async def score_continuation(self,*args,**kw):
        x=await self.real.score_continuation(*args,**kw)
        self.sub.requests.append(dict(stage='continuation',max_tokens=1))
        return x
    async def cancel(self,rid):
        return await self.real.cancel(rid)
class Integrated(ev.Solver):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.variants=build_solver_registry(sandbox=self.sandbox,math_multi_calc=True,cast_ensemble=True,
            cast_temperature=2.394996992501495,code_codet=os.getenv("V6_CODE_TESTS")=="1")
    async def solve(self,q):
        if q.kind not in ('poem','cast','math') and not (q.kind=='code' and os.getenv("V6_CODE_TESTS")=="1"):
            return await super().solve(q)
        start=time.monotonic()
        sub=ev.Submission(q.id,q.kind)
        image=q.image
        if q.kind=='cast':
            image,tiles,digest=ev.cast_mask(q.id,q.image)
            sub.diagnostics.update(visible_tiles=tiles,masked_image_sha256=digest)
        state=dict(id=q.id,kind=q.kind,remaining=30 if q.kind=='code' else 10,prompt=q.prompt,image=image,hint='',events=[])
        session=create_session_for_question(state,Trace(self.backend,sub),sandbox=self.sandbox,solvers=self.variants)
        solver=session.solver
        try:
            fast=await asyncio.wait_for(solver.fast(session),timeout=10 if q.kind=='code' else 6)
            session.record_candidate(fast)
            if fast and fast.valid:
                sub.fast=fast.answer
                if q.kind=='cast':sub.diagnostics['cast_multi']=fast.meta
            sub.fast_ms=(time.monotonic()-start)*1000
            if q.kind=='poem':
                sub.diagnostics['missing_chars']=pp.extract_poem_skeleton(q.prompt).missing_count
                if not sub.fast:sub.tag(ev.ERROR_TAGS.LENGTH_MISMATCH)
            if q.kind!='cast' and session.safe_remaining_ms()>30:
                extra=await asyncio.wait_for(solver.verify(session),timeout=max(.01,session.safe_remaining_ms()/1000))
                session.record_candidate(extra,protect_valid=True)
                if extra:sub.diagnostics['v6_verify']=dict(source=extra.source,meta=extra.meta)
        except asyncio.TimeoutError:sub.tag(ev.ERROR_TAGS.TIMEOUT)
        except Exception as exc:
            sub.tag(ev.ERROR_TAGS.BACKEND_ERROR)
            sub.diagnostics['solver_error']=dict(type=type(exc).__name__,message=str(exc)[:300])
        finally:
            best=session.best_candidate()
            if best and best.valid:sub.final=best.answer
            await session.cancel_all()
        sub.final_ms=(time.monotonic()-start)*1000
        if not sub.fast_ms:sub.fast_ms=sub.final_ms
        primary=next((r for r in sub.requests if r['stage']=='fast' and 'raw_empty' in r),None)
        sub.diagnostics['output_flags']={k:primary[k] if primary else None for k in ['raw_empty','think_overflow','clean_empty']}
        sub.diagnostics['output_flags']['final_empty']=not bool(sub.final)
        if not sub.final:sub.tag(ev.ERROR_TAGS.EMPTY_OUTPUT)
        return sub

if __name__=='__main__':
    assert os.environ.get('V6_VERSE_MODE') in ('forward','clauses','anchor','title')
    ev.Solver=Integrated
    ev.main()
