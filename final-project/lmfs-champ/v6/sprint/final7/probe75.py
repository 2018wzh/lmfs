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
    assert w.HOUSE==D and g in w.UUIDS and not w.LOCAL
    base,model,_,_,lock=w.conf(g)
    if w.LOCAL:
        assert g==0 and tag=='p305t' and model.name=='candidate_v6_p305t_trace2'
        expected='5a345e74bd48757a00ee4744506b5aa747b448ab3fca1f9ff129fc0830eb1ab3'
    else:
        assert tag in ('mb','vh71','z7ce','z7lang','z7vis','z7reader','z7script','z7hreader','z7hscript')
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
async def main(g,tag,label):
    q,memo,out,model,lease,expected=prepare(g,tag,label)
    from serving import launch_vllm as vl
    from serving.shared_profile import configure
    from serving.backend import GenerationRequest as Req,VLLMBackend
    from contracts import prompt_protocol as pp
    from harness import fact_calc,flexible,visual_recheck
    from transformers import AutoTokenizer
    total=int(subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True).strip())
    default=vl.command
    def sized(*args,**kw):
        cmd,profile=configure(default(*args,**kw),total)
        (out/'profile.json').write_text(json.dumps(profile))
        return cmd
    vl.command=sized
    os.environ['LMFS_SHARED']='1';os.environ['LMFS_MAX_ACTIVE']='4'
    port=18972+g;loc=str(model/'model')
    with socket.socket() as s:s.bind(('127.0.0.1',port))
    tok=AutoTokenizer.from_pretrained(loc,local_files_only=True)
    def pack(req,a):
        return dict(text=a.text,tokens=len(a.token_ids),limit=req.max_tokens,temperature=req.temperature,seed=req.seed,
                    prompt_sha=sha(req.prompt.encode()),image_sha=sha(req.image),finish=a.finish_reason,wall=round(a.elapsed_ms,3))
    gate();assert w.idle(g)
    print(now(),'preflight',tag,g,expected,flush=True)
    async with vl.Server(port,out/'service.log',loc,8192) as server:
        async with VLLMBackend(loc,port,tokenizer=tok) as eng:
            warm=await eng.warmup(['[MATH]\n'+str(x)+'+2=?\n'+pp.ANSWER_TRIGGER for x in (1,2,3,4)])
            async def call(reqs):
                ans=await eng.generate_many(reqs,max_inflight=2,deadline=time.monotonic()+16)
                assert len(reqs)==len(ans) and all(ans)
                return [pack(r,a)for r,a in zip(reqs,ans)]
            async def one(i,v):
                gate()
                prompt=v['prompt'];blob=memo[v['image']]
                c=pp.build_math_calc_prompt
                seed=lambda n:6101*4099+n
                fast=Req(f"[MATH]\n{prompt}\n{pp.ANSWER_TRIGGER}",image=blob,max_tokens=32)
                direct=(await call([fast]))[0]
                hard=flexible.complex_math(prompt)
                start=time.monotonic()
                first=await call([Req(c(prompt),image=blob,max_tokens=224 if hard else 160),
                    Req(c(prompt+"\nWrite a Python script that identifies the geometric figure, applies the correct angle or area relationship with consistent units, and outputs only the numeric result."),image=blob,max_tokens=160,temperature=.20,seed=seed(3))])
                seconds=max(0,4.-(time.monotonic()-start))
                rates=[o['tokens']*1000/o['wall'] for o in first if o['finish']!='length' and o['wall']>0 and o['tokens']>=16]
                rate=sum(rates)/len(rates) if rates else 110.
                cut=any(o['finish']=='length'for o in first)
                dynamic=[flexible.cap_for_time(seconds,rate,224 if hard or cut else 160),flexible.cap_for_time(seconds,rate,160)]
                zoom=visual_recheck.build(blob,'math')
                instruction=("Read the full image first. If there is a second panel, it is a magnified detail of the same image. "
                     "Never count it twice. Recheck the labels and use the observed quantities as Python variables. "
                     "Compute only the quantity requested.")
                p2=c(prompt+'\n'+instruction)
                p3=c(prompt+'\n先辨清题目所求数量，区分角度、长度和面积。只使用图中给出的条件，程序末行给出 result。')
                arms=[(slot,cap,view) for j,slot in enumerate((2,3)) for cap in sorted({160,dynamic[j]}) for view in (['full','zoom'] if slot==2 and zoom else ['full'])]
                random.Random(25123+i).shuffle(arms)
                requests=[Req(p2 if slot==2 else p3,image=blob if view=='full' else zoom[0],max_tokens=cap,
                              temperature=.4 if slot==2 else .6,seed=seed(2+slot)) for slot,cap,view in arms]
                task=fact_calc.classify(prompt)
                if task is None:raise ValueError('uncovered task '+str(i))
                from dataclasses import replace
                requests.extend([replace(fact_calc.request(task,blob,b),max_tokens=160)for b in (False,True)])
                # Preserve the original first two rounds. The extra audit runs afterwards.
                outputs=await call(requests)
                readers=[]
                if task.kind!='angle':
                    detail="Use 1 for blue and 0 for white." if task.kind=="percent" else "Each printed number is one cell. Ignore shading."
                    p="[CHECK]\nTranscribe the entire grid as a nested JSON array of integers, one array per row from top to bottom, cells left to right. "+detail+" Output only the array."
                    readers=await call([Req(p,image=blob,max_tokens=160),Req(p.removeprefix("[CHECK]\n"),image=blob,max_tokens=160)])
                branches={f'{slot}_{cap}_{view}':r for (slot,cap,view),r in zip(arms,outputs)}
                return dict(id=v['id'],readers=readers,direct=direct,early=first,facts=outputs[-2:],branches=branches,
                            task=task.kind,seconds=seconds,rate=rate,dynamic=dynamic,zoom=zoom[1] if zoom else None)
            with (out/'branches.jsonl').open('x') as f:
                for i in range(0,len(q),2):
                    rows=await asyncio.gather(*(one(j,q[j])for j in [i,i+1]))
                    for row in rows:print(json.dumps(row,ensure_ascii=False),file=f,flush=True)
                    if i%8==6:print(now(),'done',i+2,flush=True)
    (out/'finish.json').write_text(json.dumps(dict(weight=expected,rows=len(q),sha=w.sha(out/'branches.jsonl'),time=now().isoformat())))
    print(now(),'done',tag,flush=True)
if __name__=='__main__':asyncio.run(main(int(sys.argv[1]),*sys.argv[2:]))
