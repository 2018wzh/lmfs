"""Offline ability comparison, no router in submitted weights. Frozen mapping by public kind."""
from contextvars import ContextVar
from pathlib import Path
import hashlib,json,os,sys
from collections import Counter
import evaluate_v6
from serving import launch_vllm as launch
from serving.backend import VLLMBackend,GenerationRequest

ev=evaluate_v6.ev
where=Path('/sata/public/zhw/lmfs-v6/route305')
target=ContextVar('target',default=None)
mapping={'math':'reason','arc':'reason','poem':'poetry','picture':'general','code':'general','cast':'general','riddle':None,'object':'reason'}
original=launch.command
def command(port,model=launch.MODEL,max_model_len=8192):
    args=original(port,model,max_model_len)
    return args+['--enable-lora','--max-loras','3','--max-lora-rank','128','--lora-modules',
                 'poetry='+str(where/'poetry'),'general='+str(where/'general'),'reason='+str(where/'reason')]

class Routed(VLLMBackend):
    def _body(self,prompt,image,**kwargs):
        endpoint,body=super()._body(prompt,image,**kwargs)
        body['model']=target.get() or self.model
        return endpoint,body
    async def warmup(self,*args,**kwargs):
        data=await super().warmup(*args,**kwargs)
        for role in ('poetry','general','reason'):
            tok=target.set(role)
            try:
                ans=await self.generate(GenerationRequest('Two plus two is',max_tokens=6))
                if not ans.text.strip():raise RuntimeError('empty LoRA warmup')
                # Text synthetic smoke plus a constrained-choice probe on the loaded adapter.
                s=await self.score("请选择一个选项。答案：",list(range(32,41)))
                assert len(s.logprobs)==9
            finally:target.reset(tok)
        return data

class ByKind(evaluate_v6.Integrated):
    async def solve(self,q):
        role=mapping[q.kind]
        tk=target.set(role)
        try:
            sub=await super().solve(q)
            sub.diagnostics['v6_adapter']=role or 'S0'
            return sub
        finally:target.reset(tk)

if __name__=='__main__':
    assert os.environ.get('V6_VERSE_MODE')=='anchor'
    assert sys.argv[sys.argv.index('--model')+1]=='/sata/public/zhw/lmfs-v5/pilot/merged'
    manifest=json.loads((where/'manifest.json').read_text())
    for name in ('poetry','general','reason'):
        with (where/name/'adapter_model.safetensors').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==manifest[name]['export']
    out=Path(sys.argv[sys.argv.index('--out')+1])
    evidence=out.parent/'route_manifest.json'
    if evidence.exists():raise FileExistsError(evidence)
    evidence.write_text(json.dumps(dict(adapters=manifest,by_kind=mapping,config=command(0,'S0',8192)),indent=2))
    ev.Solver=ByKind
    ev.VLLMBackend=Routed
    launch.command=ev.command=command
    ev.main()
    rows=list(map(json.loads,(out/'dev_v41_details.jsonl').open()))
    assert len(rows)==448 and all(r['diagnostics']['v6_adapter']==(mapping[r['kind']] or 'S0') for r in rows)
    print('route counts',Counter(r['diagnostics']['v6_adapter'] for r in rows))
