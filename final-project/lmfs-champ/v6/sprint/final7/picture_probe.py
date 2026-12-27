"""One student, one vocabulary and a common set of admitted picture prompts. No targets present."""
from branch_probe import w,Z,D,sha,gate,now
import asyncio,subprocess,zipfile,json,os,sys,socket,shutil,time
SIG='ece56d0f731e098f5f0ad6935ff44fa07317896cf349db6969fbe94b725f52e1'
async def main(g,tag,label):
    gate();os.umask(0o077)
    assert g in w.UUIDS and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID' and os.environ['CUDA_VISIBLE_DEVICES']==str(g)
    assert w.sha(Z/'picture_train.zip')==SIG
    z=zipfile.ZipFile(Z/'picture_train.zip')
    items=json.loads(z.read('inputs.json'))
    assert len(items)==len({v['id']for v in items})==284 and len(z.namelist())==285
    assert all(set(v)=={'prompt','image','id'}and sha(z.read(v['image']))[:24]==v['id'] for v in items)
    base,m,_,_,lock=w.conf(g)
    if w.LOCAL:
        assert g==0 and tag=='p305t'
        expected='5a345e74bd48757a00ee4744506b5aa747b448ab3fca1f9ff129fc0830eb1ab3'
    else:
        assert tag in ('mb','vh71','z7ce','z7lang','z7vis')
        m=D/tag
        a=json.loads((m/'approved.json').read_bytes())
        assert a['clean'] and a['argmax_rate']==1
        expected=a['weight']
    assert w.sha(m/'model/model.safetensors')==expected
    out=Z/w.valid_name(label);out.mkdir()
    rp=out/'runner'
    assert w.sha(Z/'matrix72.zip')=='0bf01dd0a78570773a59df411f14a970664d82eadc23d05ae051d84bf3aa510e'
    with zipfile.ZipFile(Z/'matrix72.zip')as code:code.extractall(rp)
    shutil.copyfile(base/'serving/launch_vllm.py',rp/'serving/launch_vllm.py')
    sys.path.insert(0,str(rp))
    if w.LOCAL:
        for i in range(5):
            gate();assert w.idle(g)
            print(now(),'idle',i+1,flush=True)
            if i!=4:time.sleep(30)
    lease=w.guard(g,lock)
    from serving import launch_vllm as vl
    from serving.shared_profile import configure
    from serving.backend import GenerationRequest as Req,VLLMBackend
    from contracts import prompt_protocol as pp
    from harness.visual_recheck import build
    from transformers import AutoTokenizer
    mib=int(subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True))
    orig=vl.command
    def sized(*a,**kw):
        cmd,profile=configure(orig(*a,**kw),mib)
        (out/'profile.json').write_text(json.dumps(profile))
        return cmd
    vl.command=sized
    os.environ.update(LMFS_SHARED='1',LMFS_MAX_ACTIVE='4')
    port=18972+g;loc=str(m/'model')
    tok=AutoTokenizer.from_pretrained(loc,local_files_only=True)
    with socket.socket()as s:s.bind(('127.0.0.1',port))
    gate();assert w.idle(g)
    print(now(),'begin',expected,flush=True)
    async with vl.Server(port,out/'server.log',loc,8192):
        async with VLLMBackend(loc,port,tokenizer=tok) as e:
            await e.warmup(['[MATH]\n'+str(x)+'+2=?\n'+pp.ANSWER_TRIGGER for x in (1,2,3,4)])
            async def one(v):
                gate()
                im=z.read(v['image'])
                p=pp.build_picture_prompt(v['prompt'])
                other='按图中可见字形、数量、位置和谐音重新解题，只写一个最符合题意的答案。'
                zoom=build(im,'picture')
                matched='如有放大细节，勿重复计数。'+other
                reqs={'fast':Req(p+'\n只输出最简答案。',im,32),
                      'alternate':Req(p+'\n'+other,im,32),
                      'full':Req(p+'\n'+matched,im,32)}
                if zoom:reqs['zoom']=Req(p+'\n'+matched,zoom[0],32)
                ans=await e.generate_many(list(reqs.values()),max_inflight=2,deadline=time.monotonic()+10)
                assert len(ans)==len(reqs)and all(ans)
                return dict(id=v['id'],sha=sha(im),views={k:dict(answer=r.text,finish=r.finish_reason,tokens=len(r.token_ids),ms=round(r.elapsed_ms,1)) for k,r in zip(reqs,ans)})
            with (out/'outputs.jsonl').open('x')as f:
                for j in range(0,len(items),2):
                    ys=await asyncio.gather(*(one(t)for t in items[j:j+2]))
                    for y in ys:print(json.dumps(y,ensure_ascii=False),file=f,flush=True)
                    if j%32==30:print(now(),'done',j+2,flush=True)
    (out/'finish.json').write_text(json.dumps(dict(weight=expected,rows=len(items),sha=w.sha(out/'outputs.jsonl'),time=now().isoformat())))
    print(now(),'complete',tag,flush=True)
if __name__=='__main__':asyncio.run(main(int(sys.argv[1]),*sys.argv[2:]))
