"""V8 P0. Run from the V8 root with one CUDA-visible device per process."""
import os, sys, time, json, itertools, random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
BASE=os.getenv("PARENT",str(Path("../lmfs-v6/candidate_v6_p305t_trace2/model").resolve()))
ROOT=Path("runs")/os.getenv("TRIAL","p0")
ROOT.mkdir(exist_ok=True)
def publish(path,data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data))
    temp.replace(path)

def serve():
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm=LLM(model=BASE,enable_lora=True,max_lora_rank=32,max_model_len=8192,
            max_num_seqs=16,limit_mm_per_prompt={'image':0,'video':0},gpu_memory_utilization=.65,enforce_eager=True,seed=42)
    for i in itertools.count():
        req=ROOT/f"req{i}"
        while not req.exists(): time.sleep(.02)
        prompts=json.loads(req.read_text())
        adapter=LoRARequest(str(i),i,str((ROOT/"sync").resolve())) if i else None
        out=llm.generate([dict(prompt_token_ids=p) for p in prompts],
            SamplingParams(temperature=1,top_p=1,top_k=-1,max_tokens=64,logprobs=0),
            lora_request=adapter,use_tqdm=False)
        results=[]
        for item,p in zip(out,prompts,strict=True):
            assert item.prompt_token_ids==p
            a=item.outputs[0]
            results.append([list(a.token_ids),[d[t].logprob for d,t in zip(a.logprobs,a.token_ids,strict=True)]])
        publish(ROOT/f"ans{i}",results)
        while not (ROOT/f"saved{i}").exists():time.sleep(.02)
        update=LoRARequest(str(i+1),i+1,str((ROOT/"sync").resolve()))
        llm.llm_engine.add_lora(update)
        assert i+1 in llm.llm_engine.list_loras()
        publish(ROOT/f"ready{i}",i+1)

def objective(curr,old,teacher):
    with torch.no_grad():
        weight=(teacher-old).clamp(-2,2)*(curr-old).exp().clamp_max(2)
    return -(weight*curr).mean()

def batches(tok,mode,rank):
    pool=[]
    for name in ['data_prep/object_lora','teammate_admitted/arc','teammate_admitted/code','teammate_admitted/riddle']:
        for line in open(name+'.jsonl'):
            r=json.loads(line)
            if r.get('image') or r.get('bank52_leakage_hits'):continue
            ids=tok.encode(r['prompt'],add_special_tokens=False)
            if 0<len(ids)<=8128:pool.append(ids)
    rng=random.Random(42)
    bins={k:[] for k in (256,512,1024,2048,4096,8192)}
    for p in pool:bins[next(k for k in bins if len(p)+64<=k)].append(p)
    groups=[]
    for rows in bins.values():
        rng.shuffle(rows)
        groups.extend(rows[i:i+16] for i in range(0,len(rows)-15,16))
    rng.shuffle(groups)
    for j,g in enumerate(groups):
        width=4 if mode=='A' or j==0 else 8 if j==1 else 16
        for k in range(0,16,width):
            if mode=='B' or k//4%2==rank:yield g[k:k+width]

def train(mode,rank):
    from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration,GenerationConfig
    from peft import LoraConfig,get_peft_model,PeftModel
    torch.manual_seed(42)
    tok=AutoTokenizer.from_pretrained(BASE)
    base=Qwen3_5ForConditionalGeneration.from_pretrained(BASE,dtype=torch.bfloat16).cuda()
    targets=json.load(open('base_mb_adapter/adapter_config.json'))['target_modules']
    model=get_peft_model(base,LoraConfig(r=32,lora_alpha=64,target_modules=targets))
    assert sum(hasattr(x,'lora_A') for x in model.modules())==200
    if os.getenv('TEACHER'):model.load_adapter(os.environ['TEACHER'],'expert',is_trainable=False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.eval()
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=5e-6,weight_decay=0)
    pad=tok.pad_token_id
    def tensor(x):return torch.tensor(x,device='cuda')
    def generate(ps):
        length=max(map(len,ps))
        x=tensor([[pad]*(length-len(p))+p for p in ps])
        mask=tensor([[0]*(length-len(p))+[1]*len(p) for p in ps])
        scores=[]
        class Record:
            def __call__(self,input_ids,scores_in):
                scores.append(scores_in.clone())
                return scores_in
        cfg=GenerationConfig(max_new_tokens=64,do_sample=True,temperature=1.,top_k=0,top_p=1.,
                             pad_token_id=pad,eos_token_id=tok.eos_token_id)
        y=model.generate(input_ids=x,attention_mask=mask,generation_config=cfg,logits_processor=[Record()])
        assert torch.equal(y[:,:length],x)
        a=y[:,length:]
        lp=torch.stack([s.float().gather(1,t[:,None]).flatten()-s.float().logsumexp(-1)
                        for s,t in zip(scores,a.T,strict=True)],1).tolist()
        result=[]
        for row,values in zip(a.tolist(),lp):
            n=row.index(tok.eos_token_id)+1 if tok.eos_token_id in row else len(row)
            result.append((row[:n],values[:n]))
        return result
    def score(ps,acts,serial=False):
        model.train(torch.is_grad_enabled())
        m=max(len(x)+len(y) for x,y in zip(ps,acts))
        ids=tensor([x+y+[pad]*(m-len(x)-len(y)) for x,y in zip(ps,acts)])
        pos=torch.arange(m,device='cuda')[None,:]
        start=tensor(list(map(len,ps)))[:,None]
        end=start+tensor(list(map(len,acts)))[:,None]
        b,t=((pos>=start)&(pos<end)).nonzero(as_tuple=True)
        assert torch.equal(ids[b,t],tensor(sum(acts,[])))
        keep=torch.unique(t-1)
        z=model(input_ids=ids,attention_mask=(pos<end).long(),use_cache=False,logits_to_keep=keep).logits
        logits=z[b,torch.searchsorted(keep,t-1)].float()
        if serial:return logits.log_softmax(-1).gather(1,ids[b,t,None]).flatten()
        return logits.gather(1,ids[b,t,None]).flatten()-logits.logsumexp(-1)
    it=itertools.islice(batches(tok,mode,rank),int(os.getenv('SKIP','0')),None)
    pool=ThreadPoolExecutor(1)
    future=pool.submit(next,it,None)
    total=0
    for i in itertools.count():
        ps=future.result()
        if not ps:break
        model.eval()
        future=pool.submit(next,it,None)
        if mode=='B':
            publish(ROOT/f'req{i}',ps)
            ans=ROOT/f'ans{i}'
            while not ans.exists():time.sleep(.02)
            data=json.loads(ans.read_text())
        else:data=generate(ps)
        print("ROLLOUT",i,len(ps),sum(len(a) for a,_ in data),time.time())
        for k in range(0,len(ps),4):
            prompts=ps[k:k+4]
            acts,probs=zip(*data[k:k+4])
            old=tensor(sum(probs,[]))
            with torch.no_grad():
                if os.getenv('TEACHER'):
                    model.set_adapter('expert')
                    teacher=score(prompts,acts)
                    model.set_adapter('default')
                else:
                    with model.disable_adapter():teacher=score(prompts,acts)
            opt.zero_grad(set_to_none=True)
            curr=score(prompts,acts)
            loss=objective(curr,old,teacher)
            loss.backward()
            if i==k==0:
                ref=[p.grad.clone() for p in params]
                opt.zero_grad(set_to_none=True)
                serial=torch.cat([score([p],[a],True) for p,a in zip(prompts,acts)])
                sl=objective(serial,old,teacher)
                sl.backward()
                print('PARITY',dict(boundary_mask=True,logp=(curr-serial).abs().max().item(),
                    rollout=(old-serial).abs().max().item(),loss=abs((sl-loss).item()),
                    grad=torch.stack([(p.grad-g).abs().max() for p,g in zip(params,ref)]).max().item()))
                for p,g in zip(params,ref):p.grad=g
                del ref,serial,sl
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            total+=old.numel()
        if mode=='B':
            model.save_pretrained(ROOT/'sync')
            publish(ROOT/f'saved{i}',i+1)
            while not (ROOT/f'ready{i}').exists():time.sleep(.02)
        torch.cuda.synchronize()
        print('STEP',i,len(ps),total,time.time(),loss.item(),torch.cuda.max_memory_allocated())
if __name__=='__main__':
    import torch
    if sys.argv[1]=='serve':serve()
    else:train(sys.argv[1],int(sys.argv[2]))
