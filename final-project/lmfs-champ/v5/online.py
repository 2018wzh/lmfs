"""S0 on-policy feasibility and task-matched specialist generation checks."""
import json,os,random,time,sys,contextlib
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoProcessor,GenerationConfig
from peft import PeftModel
from PIL import Image
from train.train_lora import load_base
from contracts import prompt_protocol as pp
from mopd import loss
def rows(f):
    return [json.loads(r) for r in (Path('data')/f).read_text().splitlines()]
def prepare_prompt(proc,r):
    prompt=r['prompt']
    kwargs={}
    if r.get('image'):
        with Image.open(Path('data')/r['image']) as im:kwargs['images']=[im.convert('RGB')]
        prompt='<|vision_start|><|image_pad|><|vision_end|>\n'+prompt
    return proc(text=[prompt],add_special_tokens=False,return_tensors='pt',**kwargs).to('cuda')
@torch.no_grad()
def generate(m,x,tok,n,sample):
    cfg=GenerationConfig(do_sample=sample,temperature=1.,top_p=1.,top_k=0 if sample else 50,max_new_tokens=n,
        eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,use_cache=True,return_dict_in_generate=True,output_scores=sample)
    out=m.generate(**x,generation_config=cfg)
    ys=out.sequences[0,x['input_ids'].size(1):]
    if not sample:return tok.decode(ys,skip_special_tokens=True).strip()
    logp=torch.stack([a[0].float().log_softmax(-1)[b] for a,b in zip(out.scores,ys)])
    return ys,logp
def forward(m,x,y):
    seq=dict(x)
    start=x['input_ids'].size(1)-1
    seq['input_ids']=torch.cat((seq['input_ids'],y[None]),dim=1)
    for k in ('attention_mask','mm_token_type_ids','token_type_ids'):
        if k in seq:seq[k]=F.pad(seq[k],(0,len(y)),value=int(k=='attention_mask'))
    pos=torch.arange(start,start+len(y),device=y.device)
    logits=m(**seq,use_cache=False,logits_to_keep=pos).logits[0].float()
    return logits.gather(1,y[:,None]).flatten()-logits.logsumexp(-1)
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and 'L40' in torch.cuda.get_device_name(0)
    torch.manual_seed(1223)
    p=Path('pilot')
    model=PeftModel.from_pretrained(load_base(p/'merged','cuda'),p/'math/checkpoint-epoch-000001',adapter_name='math')
    model.load_adapter(p/'arc/checkpoint-epoch-000001',adapter_name='arc')
    proc=AutoProcessor.from_pretrained(p/'merged',local_files_only=True)
    tok=proc.tokenizer
    train=rows('train.jsonl')
    gap=[]
    with model.disable_adapter(),torch.no_grad():
        model.eval()
        for pref in ['[MATH]','[GRID]']:
            for r in [x for x in train if x['prefix']==pref][:16]:
                x=prepare_prompt(proc,r)
                y,lp=generate(model,x,tok,16,True)
                score=forward(model,x,y)
                assert torch.isfinite(score).all()
                delta=(lp-score).abs()
                gap.extend(delta.tolist())
                print('on_policy',r['id'],len(y),delta.mean().item(),flush=True)
    t=torch.tensor(gap)
    a={'examples':32,'actions':len(gap),'mae':t.mean().item(),'p95':t.quantile(.95).item(),'max':max(gap)}
    a['ok']=a['mae']<.1 and a['p95']<.35
    print('alignment',a,flush=True)
    (p/'alignment.json').write_text(json.dumps(a))
    dev=rows('dev.jsonl')
    with (p/'paired_answers.jsonl').open('w') as f:
        for k in ('shared','math','arc'):
            if k!='shared':model.set_adapter(k)
            with model.disable_adapter() if k=='shared' else contextlib.nullcontext():
                model.eval()
                for r in dev:
                    if r['prefix'] not in ('[MATH]','[GRID]') or k not in ('shared',r['kind']):continue
                    x=prepare_prompt(proc,r)
                    ans=generate(model,x,tok,24 if r['kind']=='math' else 180,False)
                    try:
                        if r['kind']=='math':ok=pp.normalize_numeric_answer(ans)==pp.normalize_numeric_answer(r['target'])
                        else:ok=pp.compact_to_grid(ans)==pp.compact_to_grid(r['target'])
                    except (TypeError,ValueError):ok=False
                    print(json.dumps(dict(id=r['id'],kind=r['kind'],arm=k,correct=ok,pred=ans)),file=f,flush=True)
            print('generated',k,flush=True)
    records=[json.loads(r) for r in (p/'paired_answers.jsonl').read_text().splitlines()]
    report={}
    for k in ('math','arc'):
        s={r['id']:r['correct'] for r in records if r['kind']==k and r['arm']=='shared'}
        e={r['id']:r['correct'] for r in records if r['arm']==k}
        assert e.keys()==s.keys() and len(e)==29
        report[k]=dict(n=len(e),shared=sum(s.values()),expert=sum(e.values()),rescued=sum(e[i] and not s[i] for i in s),regressed=sum(s[i] and not e[i] for i in s))
    print(report)
    (p/'paired.json').write_text(json.dumps(report))
if __name__=='__main__':main()
