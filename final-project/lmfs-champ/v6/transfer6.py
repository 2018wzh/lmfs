"""Training-only on-policy transfer from same-tokenizer experts; matched ordinary SFT arm."""
from pathlib import Path
import json,os,random,hashlib,statistics,time,math,sys
from collections import Counter,defaultdict
import torch
from peft import PeftModel,get_peft_model_state_dict,set_peft_model_state_dict
from transformers import AutoProcessor
from online import prepare_prompt,generate,forward
from train import train_lora as tr
from mopd import loss as onpolicy
from contracts import prompt_protocol as pp
from harness.sandbox import SandboxPool

W=Path('/sata/public/zhw/lmfs-v6')
V=W.parent/'lmfs-v5'
BASE=V/'pilot/merged'
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def examples(tag,prefix,sha):
    src=W/'pools'/tag/'train.jsonl'
    assert digest(src)==sha
    items=[]
    for r in map(json.loads,src.open()):
        assert r['meta']['split']=='train'
        if r['prefix']!=prefix or len(r['target'])>142:continue
        if r.get('image'):
            image=src.parent/r['image']
            assert image.resolve().is_relative_to((src.parent/'images').resolve())
            assert digest(image)==r['meta']['image_sha256']
            r['image']=str(image.resolve())
        items.append(r)
    return items

def active(model,adapter):
    model.set_adapter(adapter)
    model.eval()
    for n,p in model.named_parameters():
        wanted=adapter=='default' and '.default.' in n and 'lora_' in n
        if p.requires_grad!=wanted:p.requires_grad_(wanted)
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ['0','1'] and torch.cuda.device_count()==1 and 'L40' in torch.cuda.get_device_name(0)
    dest=Path(sys.argv[1]).resolve()
    assert dest.parent==W and dest.is_dir() and not (dest/'trace.jsonl').exists()
    n=int(sys.argv[2])
    assert n in (128,256)
    paths={'default':(V/'b4_run/checkpoint-epoch-000002','7b0415d6dcfe504bcfa900b12abb0b5fcfbd42d6dfc47292ac16a01b9770433d'),
           'precursor':(W/'p0/model_run/checkpoint-epoch-000001','6a0700b680e2bb6d7978eff0c30fe471e141df3cad4076c41890db230d262dd1'),
           'calc':(V/'arc_only/checkpoint-epoch-000001','8514fea3ab7f21f9c124f0486bed7f03780572c152e74f4a4b9d3b8b17629650')}
    for p,sha in paths.values():
        assert digest(p/'adapter_model.safetensors')==sha
        conf=json.loads((p/'adapter_config.json').read_text())
        assert Path(conf['base_model_name_or_path'])==BASE and conf['r']==128
    assert digest(BASE/'model.safetensors')=='023ccf4119f459dd2a2bf0f5736832cf0ef9c0819d82a8112c4133d153af6086'
    poetry=examples('p0','[POEM]','f9374ae9b20fe7fba821c0d6ad30adeabd014c210a6b3203044f108af98dd70b')
    poetry=[r for r in poetry if r['meta'].get('mode')=='context' and pp.extract_poem_skeleton(r['prompt']).has_prefix_blanks]
    calc=examples('m1','[CALC]','dcf1425dc65462777565f6d95643b2ec46581ebe2aacf12271f354fb11b47a12')
    rng=random.Random(622641)
    for x in [poetry,calc]:rng.shuffle(x)
    # Group locks separate a transfer check from the optimization minibatches.
    def take(examples,field):
        held=[];train=[];seen=set()
        for r in examples:
            key=r['meta'][field]
            if len(seen)<16 and key not in seen:
                held.append(r);seen.add(key)
            elif key not in seen:train.append(r)
        assert len(train)>=n//2 and len(held)==16
        return train,held
    train_p,held_p=take(poetry,'group_id')
    train_m,held_m=take(calc,'image_sha256')
    teachers={'precursor':train_p,'calc':train_m}
    checkset={'precursor':held_p,'calc':held_m}
    processor=AutoProcessor.from_pretrained(BASE,local_files_only=True)
    torch.manual_seed(6122403)
    student=PeftModel.from_pretrained(tr.load_base(str(BASE),'cuda'),paths['default'][0],is_trainable=True)
    for tag in teachers:
        student.load_adapter(paths[tag][0],adapter_name=tag,is_trainable=False)
    scales=Counter()
    for mod in student.modules():
        if not isinstance(getattr(mod,'scaling',None),dict):continue
        for key in paths:
            if key in mod.scaling:
                mod.scaling[key]*=.8;scales[key]+=1
    assert set(scales)==set(paths) and all(v==200 for v in scales.values()),scales
    active(student,'default')
    params=[p for p in student.parameters() if p.requires_grad]
    assert len(params)==400
    initial={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(student).items()}
    started=time.monotonic()
    board=defaultdict(dict)
    @torch.no_grad()
    def check(adapter,label,types):
        active(student,adapter)
        for k in types:
            ok=0
            for r in checkset[k]:
                x=prepare_prompt(processor,r)
                answer=generate(student,x,processor.tokenizer,120 if k=='precursor' else 160,False)
                if k=='precursor':passed=pp.strip_non_cjk(answer)==r['target']
                else:
                    v=sb.eval_math_calc(pp.strip_markdown_fences(answer),1.5)
                    g=sb.eval_math_calc(r['target'],1.5)
                    try:passed=g['status']==v['status']=='done' and math.isclose(float(g['result']),float(v['result']),abs_tol=1e-6)
                    except (KeyError,TypeError,ValueError):passed=False
                ok+=int(passed)
            board[label][k]=ok
            print('transfer-check',label,k,ok,len(checkset[k]),flush=True)
    def dump(state,**kw):
        d={'phase':state,'training_side_only':True,'check':board,'n_each':16,'sources':{k:v[1] for k,v in paths.items()},'elapsed':time.monotonic()-started,**kw}
        f=dest/'report.tmp';f.write_text(json.dumps(d,indent=2));f.replace(dest/'report.json')
    with SandboxPool(1) as sb:
        check('default','before',teachers)
        for t in teachers:check(t,'specialist',[t])
        eligible=[t for t in teachers if board['specialist'][t]>board['before'][t]]
        if len(eligible)<2:
            dump('stop_insufficient_experts',eligible=eligible)
            print('insufficient experts, no update',eligible,flush=True)
            return
        def optimizer():return torch.optim.AdamW(params,lr=5e-6,weight_decay=0.)
        active(student,'default');opt=optimizer()
        order=[];errors=[];sampled=0
        with (dest/'trace.jsonl').open('x') as trace:
            for step in range(n//4):
                t=eligible[step%2];batch=[]
                for i in range(4):
                    r=teachers[t][4*(step//2)+i];order.append(r)
                    x=prepare_prompt(processor,r)
                    y,old=generate(student,x,processor.tokenizer,64,True)
                    assert y.numel()==old.numel()>0
                    batch.append((r['id'],x,y,old))
                active(student,t)
                with torch.no_grad():targets=[forward(student,x,y).detach() for _,x,y,_ in batch]
                active(student,'default')
                opt.zero_grad(set_to_none=True)
                for (rid,x,y,old),ref in zip(batch,targets):
                    now=forward(student,x,y)
                    assert now.shape==ref.shape==old.shape
                    errors.append(float((now.detach()-old).abs().mean()))
                    if len(errors)>=8 and statistics.mean(errors)>.15:raise RuntimeError('prefix alignment drift')
                    loss=onpolicy(now,old,ref)
                    assert torch.isfinite(loss)
                    (loss/4).backward()
                    sampled+=y.numel()
                    print(json.dumps(dict(step=step,teacher=t,id=rid,tokens=y.tolist(),student=old.tolist(),expert=ref.tolist(),alignment=errors[-1])),file=trace,flush=True)
                torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
                opt.step();print('online',step+1,n//4,sampled,flush=True)
        student.save_pretrained(dest/'distilled',selected_adapters=['default'])
        check('default','after_opd',teachers)
        dump('teacher_complete',sampled=sampled,mae=statistics.mean(errors))
        del opt
        active(student,'default')
        set_peft_model_state_dict(student,initial,adapter_name='default')
        assert all(torch.equal(v.detach().cpu(),initial[k]) for k,v in get_peft_model_state_dict(student).items())
        opt=optimizer();opt.zero_grad(set_to_none=True);tokens=0
        for i,r in enumerate(order,1):
            x=prepare_prompt(processor,r)
            seq=(processor.tokenizer.encode(r['target'],add_special_tokens=False)+[processor.tokenizer.eos_token_id])[:64]
            y=torch.tensor(seq,device='cuda')
            objective=-forward(student,x,y).mean()
            assert torch.isfinite(objective)
            (objective/4).backward()
            tokens+=len(seq)
            if i%4==0:
                torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
                opt.step();opt.zero_grad(set_to_none=True)
                print('control',i//4,n//4,tokens,flush=True)
        student.save_pretrained(dest/'control',selected_adapters=['default'])
        check('default','after_sft',teachers)
        dump('done',sampled=sampled,supervised=tokens,mae=statistics.mean(errors),items=len(order))
if __name__=='__main__':main()
