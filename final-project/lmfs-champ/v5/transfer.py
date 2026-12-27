"""Matched multi-teacher experiment. No Dev answers used during generation or fitting."""
import os,torch,copy,json,hashlib,random,sys
from pathlib import Path
from collections import Counter,defaultdict
from peft import get_peft_model_state_dict,set_peft_model_state_dict
from distill import activate,write,distill,prepare_prompt,generate,tr,pp,AutoProcessor,rows,root
from online import forward
from contextlib import contextmanager
import online
assert os.environ['CUDA_VISIBLE_DEVICES']=='1' and 'L40' in torch.cuda.get_device_name(0)
assert json.load(open(root/'alignment.json'))['ok']
torch.manual_seed(20261224)
dest=Path('transfer01')
dest.mkdir()
for file,digest in [('data/transferdev.jsonl','b035c2877bf298ad4473009c8aa9f8a02350ed83dd5044cb573cd55137bc38d4'),('s2/train.jsonl','95549fd9549351e1bd328f0e3cf03ad09436469c21ecef19162b4d6c3bde9d08'),('data/train.jsonl','d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301')]:
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest
dev=rows('transferdev.jsonl')+[r for r in rows('dev.jsonl') if r['prefix']=='[GRID]']
train=[r for r in rows('train.jsonl') if r['prefix']=='[GRID]']
for r in map(json.loads,open('s2/train.jsonl')):
    if r['prefix'] not in ('[POEM]','[PICTURE]'):continue
    if r['image']:
        # Load from the preflighted training directory, never from the dev image tree.
        path=Path('s2')/r['image']
        assert path.resolve().is_relative_to(Path('s2/images').resolve())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['meta']['image_sha256']
        r['image']=str(path.resolve())
    train.append(r)
assert {r['id'] for r in dev}.isdisjoint(r['id'] for r in train)
assert {r['meta']['group_id'] for r in dev if r['kind']!='arc'}.isdisjoint(r['meta']['group_id'] for r in train if r['kind']!='arc')
assert {r['target'] for r in dev if r['kind']=='picture'}.isdisjoint(r['target'] for r in train if r['kind']=='picture')
assert len(dev)==78
proc=AutoProcessor.from_pretrained(root/'merged',local_files_only=True)
base=tr.load_base(root/'merged','cuda')
tr.spec.LANGUAGE_LORA_R=64
tr.spec.LANGUAGE_LORA_ALPHA=128
model,_,_=tr.inject(base,'v1',5e-6)
initial={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}
model.load_adapter(root/'arc/checkpoint-epoch-000001',adapter_name='arc')
model.load_adapter('full2/checkpoint-epoch-000001',adapter_name='revision')
scaled=0
for mod in model.modules():
    if 'revision' in getattr(mod,'scaling',{}) if isinstance(getattr(mod,'scaling',None),dict) else False:
        mod.scaling['revision']*=.8
        scaled+=1
assert scaled==200,scaled
report={}
@torch.no_grad()
def eval_set(adapter,which):
    activate(model,adapter)
    out=defaultdict(dict)
    for r in dev:
        k=r['prefix']
        if k not in which:continue
        x=prepare_prompt(proc,r)
        text=generate(model,x,proc.tokenizer,{'[GRID]':180,'[POEM]':168,'[PICTURE]':32}[k],False)
        if k=='[GRID]':
            try:ok=pp.compact_to_grid(text)==pp.compact_to_grid(r['target'])
            except ValueError:ok=False
        elif k=='[POEM]':ok=pp.strip_non_cjk(text)==r['target']
        else:ok=text.strip('。 ，.\\n')==r['target']
        out[k][r['id']]=int(ok)
    return dict(out)
def save(k,values):
    report[k]=values
    print(k,{a:(sum(b.values()),len(b)) for a,b in values.items()},flush=True)
    write(dest/'results.json',report)
pilot=json.load(open('pilot/d0/diagnostic.json'))
shared=eval_set('default',['[POEM]','[PICTURE]'])
shared['[GRID]']=pilot['shared']['[GRID]']
save('original',shared)
experts=eval_set('revision',['[POEM]','[PICTURE]'])
experts['[GRID]']=pilot['arc']['[GRID]']
save('route',experts)
enabled={}
for k,x in shared.items():
    y=experts[k]
    assert x.keys()==y.keys()
    if sum(y.values())>sum(x.values()):enabled[k]='arc' if k=='[GRID]' else 'revision'
report['eligible']=enabled
write(dest/'results.json',report)
print('eligible',enabled,flush=True)
if len(set(enabled.values()))<2:raise SystemExit('need two independently useful teachers')
report['fit']=distill(model,proc,train,enabled,dest,128)
save('student',eval_set('default',enabled))
# Ordinary SFT on the same 128 training inputs, same start/learning rate/steps.
activate(model,'default')
set_peft_model_state_dict(model,initial,adapter_name='default')
assert all(torch.equal(t.detach().cpu(),initial[k]) for k,t in get_peft_model_state_dict(model).items())
params=[p for n,p in model.named_parameters() if '.default.' in n and p.requires_grad]
assert len(params)==400
opt=torch.optim.AdamW(params,lr=5e-6,weight_decay=0.)
lookup={r['id']:r for r in train}
order=[lookup[r['id']] for r in map(json.loads,open(dest/'trace.jsonl'))]
assert len(order)==128
count=0
for i,r in enumerate(order):
    x=prepare_prompt(proc,r)
    y=torch.tensor((proc.tokenizer.encode(r['target'],add_special_tokens=False)+[proc.tokenizer.eos_token_id])[:48],device='cuda')
    count+=len(y)
    (-forward(model,x,y).mean()/4).backward()
    if (i+1)%4==0:
        torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
report['control_tokens']=count
model.save_pretrained(dest/'baseline',selected_adapters=['default'])
save('supervised',eval_set('default',enabled))
print('done',flush=True)
