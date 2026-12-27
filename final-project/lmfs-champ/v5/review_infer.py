"""One-pass, answer-free confirmation. No official or training data directories consulted."""
import argparse,asyncio,json,hashlib,os,time
from pathlib import Path
from serving.backend import GenerationRequest,VLLMBackend
from contracts import prompt_protocol as pp

async def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--port',type=int,required=True)
    ap.add_argument('--model',required=True)
    args=ap.parse_args()
    work=Path('review7')
    q=work/'questions.jsonl'
    assert hashlib.sha256(q.read_bytes()).hexdigest()=='c775a3c44974903c75f47ebbba321dad51f1bc7b8cb2174796843dad94fa3aaa'
    tasks=[json.loads(x) for x in q.open()]
    assert len(tasks)==70 and all(set(r)=={'id','kind','prompt','image'} for r in tasks)
    ready={}
    if args.out.exists():
        ready={r['id']:r for r in map(json.loads,args.out.open())}
        assert all(r['model']==args.model for r in ready.values())
    sem=asyncio.Semaphore(4)
    async with VLLMBackend(args.model,args.port) as b:
        req=await b.client.get('/v1/models')
        assert args.model in [v['id'] for v in req.json()['data']]
        async def solve(t):
            if t['id'] in ready:return
            async with sem:
                image=(work/t['image']).read_bytes() if t['image'] else None
                k=t['kind'];x=t['prompt']
                start=time.monotonic()
                if k=='cast':
                    score=await b.score(x,pp.QWEN35_TOKEN_IDS['cast'],image)
                    text='ABCDEFGHI'[pp.QWEN35_TOKEN_IDS['cast'].index(score.top1)]
                else:
                    cap={'math':32,'arc':384,'code':384,'picture':32,'riddle':32,'poem':256}[k]
                    text=(await b.generate(GenerationRequest(x,image,cap))).text.strip()
                return dict(id=t['id'],kind=k,text=text,model=args.model,seconds=time.monotonic()-start)
        with args.out.open('a') as f:
            for fut in asyncio.as_completed([solve(t) for t in tasks]):
                row=await fut
                if row:
                    print(json.dumps(row,ensure_ascii=False),file=f,flush=True)
                    ready[row['id']]=row
    assert len(ready)==70
    print('confirmed',len(ready))
if __name__=='__main__':asyncio.run(main())
