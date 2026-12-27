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
from PIL import Image,ImageDraw
import numpy as np,io
def preview(public):
    im=Image.open(io.BytesIO(public)).convert('RGB')
    a=np.asarray(im)
    yy,xx=np.where(a[:,:,0]<100)
    y,x=(int(yy.min())+int(yy.max()))//2,(int(xx.min())+int(xx.max()))//2
    assert int(yy.max()-yy.min())==130 and int(xx.max()-xx.min())==340
    # Delete every digit on the synthetic card, leaving its outline and location unchanged.
    ImageDraw.Draw(im).rectangle((x-156,y-45,x+156,y+45),fill='white')
    buf=io.BytesIO();im.save(buf,format='PNG')
    return buf.getvalue()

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
    src=Z/'active83.zip'
    assert w.sha(src)=='fe99ed57af89df318c8d4f480d58ed526751a93f975b69af744bbd26c92510a6'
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
    assert w.sha(Z/'fine.zip')=='a3ededae5c3f9acae8cef4428597b53f33d202729790a609d4f9aed2e9abf49b'
    with zipfile.ZipFile(Z/'fine.zip')as z:
        items=[(t['id'],t['prompt'],z.read(t['image']))for t in json.loads(z.read('items.json'))]
    assert len(items)==108
    import io,re,dataclasses
    from PIL import Image
    def summary(msg,resp):
        value,state,steps,answer=nt.parse(tok,resp)
        return dict(status=state,value=math_guard.strict_numeric(value or ''),thinking=steps,answer_tokens=answer,
           query=nt.digest(msg.prompt),detail=nt.digest(msg.image[1]),finish=resp.finish_reason)
    async with vl.Server(port,out/'loop.log',loc,8192):
        async with VLLMBackend(loc,port,tokenizer=tok)as eng:
            await eng.warmup(['[MATH]\n'+str(i)+'+3=?\n'+pp.ANSWER_TRIGGER for i in range(1,5)])
            cap=192
            async def one(idx,t):
                uid,p,public=t
                assert sha(public)[:24]==uid
                masked=preview(public)
                im=Image.open(io.BytesIO(masked)).convert('RGB')
                small=im.resize((336,252),Image.Resampling.LANCZOS)
                buf=io.BytesIO();small.save(buf,format='PNG')
                overview=buf.getvalue()
                pref=nt.native_user(tok,nt.task_prompt(p,'math',True),True)
                first=GenerationRequest(pref,image=overview,max_tokens=cap,stop=('</zoom>',),native=True)
                answer=await asyncio.wait_for(eng.generate(first),12)
                match=re.fullmatch(r'([^<>]{0,200})<zoom>([A-IX])</zoom>\s*',answer.text)
                record=dict(id=uid,action=None,viewed=False,first_cost=len(answer.token_ids),overview_sha=sha(overview))
                if not match or answer.finish_reason!='stop' or nt.CLOSE in answer.token_ids:return record
                action=match[2];record['action']=action
                if action=='X' or len(answer.token_ids)+8>=cap:return record
                assert answer.text.rstrip() in tok.decode(answer.token_ids,skip_special_tokens=False)
                prompt=pref+answer.text+'\n'+nt.VISION+'\n'
                assert prompt.count('<think>')==1 and '</think>'not in prompt and prompt.count(nt.VISION)==2
                high,rect=nt.zoom(public,action)
                low,test_box=nt.zoom(masked,action)
                assert test_box==rect
                data=[('low',low),('high',high)]
                if idx%2:data.reverse()
                for method,raw in data:
                    req=GenerationRequest(prompt,image=(overview,raw),max_tokens=cap-len(answer.token_ids),native=True)
                    reply=await asyncio.wait_for(eng.generate(req),12)
                    record[method]=summary(req,reply)
                assert record['low']['query']==record['high']['query']
                record.update(viewed=True,box=rect,distinct=record['low']['detail']!=record['high']['detail'])
                return record
            with (out/'fine.jsonl').open('x')as f:
                for i in range(0,len(items),4):
                    gate()
                    for r in await asyncio.gather(*(one(j,items[j])for j in range(i,i+4))):print(json.dumps(r),file=f,flush=True)
                    if i%12==8:print(now(),'done',i+4,flush=True)
    (out/'finish.json').write_text(json.dumps(dict(weight=expected,sha=w.sha(out/'fine.jsonl'),n=len(items))))
    print(now(),'done',flush=True)
if __name__=='__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES=sys.argv[1],CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',TOKENIZERS_PARALLELISM='false')
    asyncio.run(main(int(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4])))
