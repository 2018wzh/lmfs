"""One-pass post-selection confirmation on pre-existing internal diagnostics. Answers stay local."""
from pathlib import Path
import asyncio,sys,json,hashlib,time,os
from serving.backend import GenerationRequest,VLLMBackend
from contracts import prompt_protocol as pp
BASE=Path('/sata/public/zhw/lmfs-v5/review7')

async def review(tag,dest):
    assert dest.parent.resolve().parent==Path('/sata/public/zhw/lmfs-v6')
    assert not dest.exists()
    f=BASE/'questions.jsonl'
    assert hashlib.sha256(f.read_bytes()).hexdigest()=='c775a3c44974903c75f47ebbba321dad51f1bc7b8cb2174796843dad94fa3aaa'
    qs=[t for t in map(json.loads,f.open()) if not (tag.startswith('p305') and t['kind']=='poem')]
    assert len(qs)==(60 if tag.startswith('p305') else 70)
    assert all(set(q)=={'id','kind','prompt','image'} for q in qs)
    sem=asyncio.Semaphore(4)
    async with VLLMBackend('team-model',18084) as client:
        async def run(q):
            async with sem:
                im=None
                if q['image']:
                    img=BASE/q['image']
                    assert img.resolve().is_relative_to(BASE.resolve())
                    im=img.read_bytes()
                k=q['kind'];p=q['prompt']
                if k=='cast':
                    ids=pp.QWEN35_TOKEN_IDS['cast']
                    s=await client.score(p,ids,im)
                    text='ABCDEFGHI'[ids.index(s.top1)]
                else:
                    cap={'math':32,'arc':384,'code':384,'picture':32,'riddle':32,'poem':256}[k]
                    text=(await client.generate(GenerationRequest(p,im,cap))).text.strip()
                return dict(id=q['id'],kind=k,text=text,model=tag)
        with dest.open('x') as out:
            for t in asyncio.as_completed([run(q) for q in qs]):
                print(json.dumps(await t,ensure_ascii=False),file=out,flush=True)
    assert len(dest.read_text().splitlines())==len(qs)
    print('internal diagnostic completed',len(qs))
if __name__=='__main__':asyncio.run(review(sys.argv[1],Path(sys.argv[2])))
