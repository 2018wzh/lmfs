"""Student-only transfer experiment with labels absent. Forks reuse one first-round observation.
Cost and choices are measured offline. This is never a serving path or a grade on Dev."""
from pathlib import Path
import sys,os,json,time,asyncio,hashlib,tarfile,zipfile,subprocess,socket,datetime,random,shutil
Z=Path(__file__).resolve().parent
D=Z.parent
sys.path.insert(0,str(D))
import worker_fix04 as w
sha=lambda b:hashlib.sha256(b).hexdigest()
def now():return datetime.datetime.now(w.TZ)
def gate():
    assert __debug__ and now()<datetime.datetime(2026,12,25,17,30,tzinfo=w.TZ)
    assert not (D/'stop').exists() and not (Z/'stop').exists()
def prepare(g,tag,label):
    gate()
    os.umask(0o077)
    assert w.HOUSE==D and g in w.UUIDS
    base,model,_,_,lock=w.conf(g)
    if w.LOCAL:
        assert g==0 and tag=='p305t' and model.name=='candidate_v6_p305t_trace2'
        expected='5a345e74bd48757a00ee4744506b5aa747b448ab3fca1f9ff129fc0830eb1ab3'
    else:
        assert tag in ('mb','vh71','z7ce','z7lang','z7vis','z7native','z7native2','z7native3','z7native4','z7retain','z7retainlow')
        model=D/tag
        m=json.loads((model/'approved.json').read_bytes())
        assert m['argmax_rate']==1 and m['clean']
        expected=m['weight']
    assert expected==w.sha(model/'model/model.safetensors')
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(g) and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
    out=Z/w.valid_name(label);out.mkdir()
    rp=out/'runner'
    assert w.sha(Z/'matrix72.zip')=='0bf01dd0a78570773a59df411f14a970664d82eadc23d05ae051d84bf3aa510e'
    with zipfile.ZipFile(Z/'matrix72.zip')as z:z.extractall(rp)
    shutil.copyfile(base/'serving/launch_vllm.py',rp/'serving/launch_vllm.py')
    assert w.sha(rp/'contracts/prompt_protocol.py')=='0a804d5648cae2dc8429df2682b38631ef6207494ed1f31c8b8a2de7f2362473'
    sys.path.insert(0,str(rp))
    path=(Z if w.LOCAL else D)/'probe_inputs.tgz'
    assert w.sha(path)=='61cb61121c50b88a98404ba6039b23a8780e185707ea208e452981bb78e5ce6f'
    with tarfile.open(path)as t:
        memo={m.name:t.extractfile(m).read()for m in t.getmembers() if m.isfile()}
    assert len(memo)==97 and sha(memo['tasks.json'])=='7806978cc9d72c0eaa3332562bbf40921c1064ce2e2b4acb24da30a39a4a4201'
    q=json.loads(memo['tasks.json'])
    assert len(q)==len({v['id']for v in q})==96
    assert all(set(v)=={'id','image','prompt'}and sha(memo[v['image']])[:24]==v['id']for v in q)
    if w.LOCAL:
        stamp=Z/'idle.at'
        if not stamp.exists()or time.time()-int(stamp.read_bytes())>60:
            for i in range(5):
                gate()
                assert w.idle(g)
                if i!=4:time.sleep(30)
    lease=w.guard(g,lock)
    return q,memo,out,model,lease,expected

import collections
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
    src=Z/'native85.zip'
    assert w.sha(src)=='ea4b147bcb005acd2637ab45d1efe5cd3daf4abbeb38cb8c068a1ecd4f3e6b9d'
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
    assert w.sha(Z/'native_audit.zip')=='eec0d690f003d14f0b63efc26995c889e60e43de5e0a4dacad55b8498bedbede'
    with zipfile.ZipFile(Z/'native_audit.zip')as z:
        audit=[(v['id'],v['prompt'],z.read(v['image']))for v in json.loads(z.read('items.json'))]
    assert len(audit)==45
    items=audit+items
    async with vl.Server(port,out/'loop.log',loc,8192):
        async with VLLMBackend(loc,port,tokenizer=tok)as eng:
            await eng.warmup(['[MATH]\n'+str(i)+'+3=?\n'+pp.ANSWER_TRIGGER for i in range(1,5)])
            cap=192
            async def one(idx,t):
                uid,p,img=t
                assert sha(img)[:24]==uid.removeprefix('n82_')
                out=[]
                choices=['raw','chat_off','plain','free']
                if os.getenv('PICK83')=='1':choices=['pick','free']
                k=idx%len(choices)
                for mode in choices[k:]+choices[:k]:
                    s=Session(eng,p,img)
                    log,key=trace_log.begin_local()
                    try:
                        if mode in ('raw','chat_off'):
                            prompt=('[MATH]\n'+p+'\n'+pp.ANSWER_TRIGGER) if mode=='raw' else nt.native_user(tok,nt.task_prompt(p,'math',False),True,False)
                            if mode=='raw':assert prompt.splitlines()[0]=='[MATH]' and prompt.splitlines()[-1]==pp.ANSWER_TRIGGER
                            req=GenerationRequest(prompt,image=img,max_tokens=32 if mode=='raw'else cap,native=mode=='chat_off')
                            reply=await asyncio.wait_for(eng.generate(req),timeout=12)
                            result=nt.Observation('direct'if reply.finish_reason=='stop'else 'limit',answer=reply.text if reply.finish_reason=='stop'else None,
                                answer_tokens=len(reply.token_ids),milliseconds=round(reply.elapsed_ms,2),limit=req.max_tokens)
                        else:
                            result=await nt.examine(s,'math',mode!='plain',time.monotonic()+10,cap,policy=mode if mode=='pick'else'free')
                    finally:ev=trace_log.finish_local(log,key)
                    v=math_guard.strict_numeric(result.answer or '')
                    r=dict(id=uid,view=mode in ('free','pick'),method=mode,answer=v,**result.measurements(),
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
                    print(now(),min(len(items),i+4),totals,flush=True)
                    if sum(v for k,v in totals.items()if k[1].startswith('error_'))>=4:raise RuntimeError('four backend errors')
    (out/'finish.json').write_text(json.dumps(dict(weight=expected,sha=w.sha(out/'out.jsonl'),n=len(items))))
    print(now(),'done',flush=True)
if __name__=='__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES=sys.argv[1],CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',TOKENIZERS_PARALLELISM='false')
    asyncio.run(main(int(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4])))
