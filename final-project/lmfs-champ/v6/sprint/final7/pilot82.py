"""End-to-end native/visual path on preselected training-side diagrams; no answer key on device."""
from pathlib import Path
from types import SimpleNamespace
import sys,asyncio,os,json,shutil,zipfile,subprocess,time,hashlib,collections
from branch_probe import D,Z,prepare,now,w,gate,sha
class Session:
    def __init__(self,eng,p,image):
        self.backend=eng;self.state={'prompt':p,'image':image};self.generation_id=1;self.aborted_request_ids=[]
        self.cancelled=[];self.opponent_active=False;self.is_purged=False
    def is_current(self,g):return g==1
    def safe_remaining_ms(self):return 20000
    async def call_generate(self,req):
        return await self.backend.generate(req)
async def main(g,tag,label,n):
    assert not w.LOCAL and g in (4,5)
    q,memo,out,model,lease,expected=prepare(g,tag,label)
    src=Z/'native82.zip'
    assert w.sha(src)=='9ce50f96a4ac8ad20242777cc7976dbcf732a54ecca92d7a45deb834a35eca7c'
    target=out/'native'
    with zipfile.ZipFile(src)as z:z.extractall(target)
    shutil.copyfile(out/'runner/serving/launch_vllm.py',target/'serving/launch_vllm.py')
    sys.path.insert(0,str(target))
    from serving import launch_vllm as vl
    from serving.shared_profile import configure
    from serving.backend import VLLMBackend,GenerationRequest
    from harness import native_turn as nt,math_guard,trace_log
    from contracts import prompt_protocol as pp
    from transformers import AutoTokenizer
    total=int(subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True))
    default=vl.command
    def sized(*args,**kw):
        args,profile=configure(default(*args,**kw),total)
        args[args.index('--limit-mm-per-prompt')+1]='{"image":2,"video":0}'
        (out/'profile.json').write_text(json.dumps(profile))
        return args
    vl.command=sized
    os.environ.update(LMFS_SHARED='1',LMFS_MAX_ACTIVE='4')
    loc=str(model/'model')
    tok=AutoTokenizer.from_pretrained(loc,local_files_only=True,trust_remote_code=False)
    assert tok.convert_tokens_to_ids('</think>')==248069 and tok.convert_tokens_to_ids('<think>')==248068
    assert sha(tok.chat_template.encode())=='a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715'
    port=18945+g
    assert w.idle(g)
    print(now(),'native loop',label,expected,flush=True)
    with zipfile.ZipFile(Z/'early.zip')as z:
        items=[(t['id'],t['prompt'],z.read(t['image']))for t in json.loads(z.read('items.json'))[:n]]
    items.extend([(t['id'],t['prompt'],memo[t['image']])for t in q[:n]])
    async with vl.Server(port,out/'loop.log',loc,8192):
        async with VLLMBackend(loc,port,tokenizer=tok)as eng:
            await eng.warmup(['[MATH]\n'+str(i)+'+3=?\n'+pp.ANSWER_TRIGGER for i in range(1,5)])
            cap=384
            async def one(idx,t):
                uid,p,img=t
                assert sha(img)[:24]==uid
                out=[]
                for view in ([False,True]if idx%2==0 else[True,False]):
                    s=Session(eng,p,img)
                    log,key=trace_log.begin_local()
                    try:
                        result=await nt.examine(s,'math',view,time.monotonic()+10,cap)
                    finally:ev=trace_log.finish_local(log,key)
                    v=math_guard.strict_numeric(result.answer or '')
                    r=dict(id=uid,view=view,answer=v,**result.measurements(),
                        first_active=any(t['event']=='native_action'and t['fields']['prefix_preserved']for t in ev['events']),
                        resumed=any(t['event']=='native_resume'and t['fields'].get('image_count')==2 and t['fields']['continued']and t['fields']['template_open']for t in ev['events']))
                    out.append(r)
                return out
            totals=collections.Counter()
            with (out/'out.jsonl').open('x')as fp:
                for i in range(0,len(items),4):
                    gate()
                    for result in await asyncio.gather(*(one(j,items[j])for j in range(i,min(i+4,len(items))))):
                        for row in result:
                            print(json.dumps(row),file=fp,flush=True)
                            totals[row['view'],row['state'],row['resumed'],row['forwarded'],bool(row['answer'])]+=1
                    print(now(),i+4,totals,flush=True)
                    if sum(v for k,v in totals.items()if k[1].startswith('error_'))>=4:raise RuntimeError('four backend errors')
    (out/'finish.json').write_text(json.dumps(dict(weight=expected,sha=w.sha(out/'out.jsonl'),n=len(items))))
    print(now(),'done',flush=True)
if __name__=='__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES=sys.argv[1],CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',TOKENIZERS_PARALLELISM='false')
    asyncio.run(main(int(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4])))
