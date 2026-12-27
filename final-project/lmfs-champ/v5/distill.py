"""On-policy pilot consolidation. Run only on a free L40, in a unique output directory."""
import os,sys,time,random,json,math,statistics,hashlib
from collections import defaultdict
from pathlib import Path
import torch
from transformers import AutoProcessor
from train import train_lora as tr
from online import prepare_prompt, forward, generate, rows
from contracts import prompt_protocol as pp
from harness.sandbox import SandboxPool
from mopd import loss

root=Path('pilot')
def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)

def activate(model,name):
    if model.active_adapter!=name:model.set_adapter(name)
    model.eval()

def numeric(code,sandbox):
    res=sandbox.eval_math_calc(pp.strip_markdown_fences(code),2)
    try:
        value=float(res['result'])
        if math.isfinite(value):return value
    except (KeyError,TypeError,ValueError):pass
    return None

@torch.no_grad()
def check(model,proc,dev,sandbox,name,types):
    activate(model,name)
    model.eval()
    results=defaultdict(dict)
    for r in dev:
        pref=r['prefix']
        if pref not in types:continue
        x=prepare_prompt(proc,r)
        answer=generate(model,x,proc.tokenizer,160 if pref=='[CALC]' else 180,False)
        if pref=='[CALC]':
            a,b=numeric(answer,sandbox),numeric(r['target'],sandbox)
            if b is None:continue
            ok=a is not None and math.isclose(a,b,abs_tol=1e-6,rel_tol=1e-6)
        else:
            try:ok=pp.compact_to_grid(answer)==pp.compact_to_grid(r['target'])
            except ValueError:ok=False
        results[pref][r['id']]=int(ok)
    print(name, {k:[sum(v.values()),len(v)] for k,v in results.items()},flush=True)
    return results

def distill(model,proc,train,teachers,dest,amount):
    assert teachers and amount%4==0
    random.seed(2163)
    activate(model,'default')
    params=[p for n,p in model.named_parameters() if p.requires_grad and '.default.' in n]
    assert len(params)==400
    opt=torch.optim.AdamW(params,lr=5e-6,weight_decay=0.0)
    decks={k:[r for r in train if r['prefix']==k] for k in teachers}
    assert all(decks.values())
    for d in decks.values():random.shuffle(d)
    counts=defaultdict(int)
    gap=[];actions=0
    start=time.monotonic()
    with (dest/'trace.jsonl').open('x') as log:
        for step in range(amount//4):
            opt.zero_grad(set_to_none=True)
            pref=list(teachers)[step%len(teachers)]
            deck=decks[pref]
            batch=[]
            for _ in range(4):
                if counts[pref]%len(deck)==0:random.shuffle(deck)
                r=deck[counts[pref]%len(deck)]
                counts[pref]+=1
                x=prepare_prompt(proc,r)
                y,old=generate(model,x,proc.tokenizer,48,True)
                assert len(y)==len(old)>0
                batch.append((r['id'],x,y,old))
            activate(model,teachers[pref])
            with torch.no_grad():expert=[forward(model,x,y).detach() for _,x,y,_ in batch]
            activate(model,'default')
            losses=[]
            for (rid,x,y,old),ref in zip(batch,expert):
                now=forward(model,x,y)
                assert now.shape==ref.shape==old.shape
                diff=(now.detach()-old).abs().mean().item()
                gap.append(diff)
                if statistics.mean(gap)>.15 and len(gap)>=8:raise RuntimeError('policy scoring drift')
                objective=loss(now,old,ref)
                assert torch.isfinite(objective)
                (objective/4).backward()
                losses.append(objective.item())
                actions+=len(y)
                print(json.dumps(dict(step=step,id=rid,teacher=teachers[pref],tokens=y.tolist(),
                         rollout=old.tolist(),expert=ref.tolist(),score_mae=diff)),file=log)
            assert all(p.grad is None for n,p in model.named_parameters() if '.default.' not in n)
            norm=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
            opt.step()
            log.flush()
            print(step+1,dict(counts),actions,round(float(norm),5),statistics.mean(losses),round(time.monotonic()-start,1),flush=True)
    model.save_pretrained(dest/'adapter',selected_adapters=['default'])
    return dict(trajectories=dict(counts),actions=actions,mae=statistics.mean(gap),seconds=time.monotonic()-start)

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1') and 'L40' in torch.cuda.get_device_name(0)
    assert json.loads((root/'alignment.json').read_text())['ok']
    assert hashlib.sha256(Path('data/train.jsonl').read_bytes()).hexdigest()=='d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301'
    assert hashlib.sha256(Path('data/dev.jsonl').read_bytes()).hexdigest()=='fcf75e9782077486a84d4c59594e68bb082078e2e46299dc38f3a6c27eaecf49'
    torch.manual_seed(2163)
    dest=root/sys.argv[1]
    dest.mkdir()
    proc=AutoProcessor.from_pretrained(root/'merged',local_files_only=True)
    base=tr.load_base(root/'merged','cuda')
    tr.spec.LANGUAGE_LORA_R=64
    tr.spec.LANGUAGE_LORA_ALPHA=128
    model,_,_=tr.inject(base,'v1',5e-6)
    for k in ('arc','math','control'):model.load_adapter(root/k/'checkpoint-epoch-000001',adapter_name=k)
    activate(model,'default')
    dev=rows('dev.jsonl')
    with SandboxPool(1) as sb:
        report={}
        prev=list(map(json.loads,(root/'paired_answers.jsonl').open()))
        report['shared']={'[GRID]':{r['id']:int(r['correct']) for r in prev if r['kind']=='arc' and r['arm']=='shared'}}
        report['arc']={'[GRID]':{r['id']:int(r['correct']) for r in prev if r['kind']=='arc' and r['arm']=='arc'}}
        report['shared'].update(check(model,proc,dev,sb,'default',['[CALC]']))
        report['math']=check(model,proc,dev,sb,'math',['[CALC]'])
        enabled={}
        for pref,k in (('[GRID]','arc'),('[CALC]','math')):
            s=report['shared'][pref];e=report[k][pref]
            assert s.keys()==e.keys() and len(s)>=24
            if sum(e.values())>sum(s.values()):enabled[pref]=k
        report['enabled']=enabled
        write(dest/'diagnostic.json',report)
        print('active teachers',enabled,flush=True)
        if not enabled:return
        report['control']=check(model,proc,dev,sb,'control',list(enabled))
        write(dest/'diagnostic.json',report)
        report['pilot128']=distill(model,proc,rows('train.jsonl'),enabled,dest,128)
        write(dest/'diagnostic.json',report)
        report['student128']=check(model,proc,dev,sb,'default',list(enabled))
        write(dest/'diagnostic.json',report)
        for pref in enabled:
            print(pref,{k:sum(report[k][pref].values()) for k in ['shared',enabled[pref],'control','student128']})
if __name__=='__main__':main()
