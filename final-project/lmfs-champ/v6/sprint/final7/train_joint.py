"""Single-sample BF16 DDP LoRA training with completion-only supervision."""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
import math
import os
import random
import re
import sys
import time
import shutil
import tempfile
from contextlib import nullcontext
from torch.utils.data.distributed import DistributedSampler
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from joint_loss import Joint, PIN, MIX
ROOT=Path(__file__).resolve().parents[1]/'train4'
sys.path.insert(0,str(ROOT))
from contracts import lora_spec as spec, prompt_protocol as pp

MODEL='/data/lmfs2026/base-models/Qwen3.5-4B-Base'
SEED=20261221


def target_groups(model, mode, lr=1e-4):
    patterns=[(spec.LANGUAGE_LORA_PATTERN,spec.EXPECTED_LANGUAGE_LORA_MODULES,spec.LANGUAGE_LORA_R,spec.LANGUAGE_LORA_ALPHA,float(lr))]
    if mode=='exp_b':patterns += [(spec.VIT_LORA_PATTERN,16,spec.VIT_LORA_R,spec.VIT_LORA_ALPHA,2e-5),(spec.PROJECTOR_LORA_PATTERN,2,spec.PROJECTOR_LORA_R,spec.PROJECTOR_LORA_ALPHA,5e-5)]
    groups={}
    for pattern,count,r,alpha,group_lr in patterns:
        found=[name for name,module in model.named_modules() if re.fullmatch(pattern,name) and isinstance(module,nn.Linear)]
        if len(found)!=count:raise ValueError(f'Expected {count} Linear modules, got {len(found)}: {pattern}')
        groups.update({name:(r,alpha,group_lr) for name in found})
    return groups


def inject(model, mode, lr=1e-4):
    from peft import LoraConfig,get_peft_model
    groups=target_groups(model,mode,lr=lr)
    config=LoraConfig(r=spec.LANGUAGE_LORA_R,lora_alpha=spec.LANGUAGE_LORA_ALPHA,lora_dropout=spec.LANGUAGE_LORA_DROPOUT,target_modules=list(groups),
        rank_pattern={name:values[0] for name,values in groups.items()},
        alpha_pattern={name:values[1] for name,values in groups.items()},bias='none')
    model=get_peft_model(model,config)
    actual={};opt={}
    for name,module in model.named_modules():
        if hasattr(module,'lora_A') and 'default' in module.lora_A:
            key=name.removeprefix('base_model.model.')
            r,alpha,lr=groups[key]
            assert module.r['default']==r and module.lora_alpha['default']==alpha
            actual[key]=(r,alpha,lr)
            opt.setdefault(lr,[]).extend([module.lora_A['default'].weight,module.lora_B['default'].weight])
    assert actual==groups
    trainable={id(p) for p in model.parameters() if p.requires_grad}
    assert trainable=={id(p) for ps in opt.values() for p in ps}
    stats={'groups':{str(lr):{'modules':sum(g[2]==lr for g in groups.values()),'parameters':sum(p.numel() for p in ps)} for lr,ps in opt.items()},
           'trainable':sum(p.numel() for p in model.parameters() if p.requires_grad),'total':sum(p.numel() for p in model.parameters()),'module_count':len(actual),'module_specs':{name:{'r':r,'alpha':alpha,'lr':lr} for name,(r,alpha,lr) in actual.items()}}
    stats['trainable_fraction']=stats['trainable']/stats['total']
    return model,[{'params':ps,'lr':lr} for lr,ps in opt.items()],stats


def supervision(prompt_ids, target_ids, eos_id, max_length, choice=False):
    if not target_ids:raise ValueError('Empty target')
    target=list(target_ids)+([] if choice else [eos_id])
    ids=list(prompt_ids)+target
    if len(ids)>max_length:raise ValueError(f'Sample too long: {len(ids)} > {max_length}; target preserved')
    return ids,[-100]*len(prompt_ids)+target


def selected_ce(logits, labels, positions, candidates=None):
    """Positions are causal prediction indices, with logits already sliced by model."""
    targets=labels[:,positions+1]
    loss=[]
    for i in range(labels.shape[0]):
        valid=targets[i]!=-100
        assert valid.any()
        scores=logits[i,valid].float(); gold=targets[i,valid]
        if candidates is not None:
            choices=torch.as_tensor(candidates,device=gold.device)
            hits=gold[:,None]==choices[None,:]
            assert hits.sum(1).eq(1).all()
            scores=scores.index_select(-1,choices);gold=hits.long().argmax(-1)
        loss.append(F.cross_entropy(scores,gold))
    return torch.stack(loss)


def choice_ids(row):
    prefix=row['prefix']
    if prefix not in pp.DISCRIMINATIVE_LABELS:return None
    ids=pp.QWEN35_TOKEN_IDS[{'[CAST]':'cast','[CHOICE]':'math_choice','[PICK]':'pick'}[prefix]]
    if prefix=='[PICK]':
        available=row.get('meta',{}).get('available_tiles')
        if available is None:
            m=re.search(r'可选格：([1-9、]+)',row['prompt'])
            available=[int(x) for x in m.group(1).split('、')] if m else list(range(1,10))
        assert available and len(set(available))==len(available) and all(1<=i<=9 for i in available)
        ids=tuple(ids[i-1] for i in available)
    return ids


def prepare(row,processor,device,max_length,use_choice=False,root=Path('.')):
    from PIL import Image
    tok=processor.tokenizer;prompt=row['prompt'];image=row.get('image');kwargs={}
    if image:
        with Image.open(root/image) as im:picture=im.convert('RGB')
        prompt='<|vision_start|><|image_pad|><|vision_end|>\n'+prompt
        kwargs['images']=[picture]
    inputs=processor(text=[prompt],add_special_tokens=False,return_tensors='pt',**kwargs)
    prefix=inputs.pop('input_ids')[0].tolist();inputs.pop('attention_mask',None)
    candidate=choice_ids(row)
    target=tok.encode(row['target'],add_special_tokens=False)
    forbidden={tok.pad_token_id,tok.convert_tokens_to_ids('<|image_pad|>')}
    if any(t in forbidden for t in target):raise ValueError('Target contains padding or image placeholder')
    if candidate is not None:
        pp.assert_label_boundary(tok,prompt,pp.DISCRIMINATIVE_LABELS[row['prefix']],pp.QWEN35_TOKEN_IDS[{'[CAST]':'cast','[CHOICE]':'math_choice','[PICK]':'pick'}[row['prefix']]])
        assert len(target)==1 and target[0] in candidate
    active=candidate if use_choice else None
    ids,labels=supervision(prefix,target,tok.eos_token_id,max_length,choice=active is not None)
    for key,value in list(inputs.items()):
        if key in ('token_type_ids','mm_token_type_ids'):
            inputs[key]=F.pad(value,(0,len(ids)-len(prefix)))
    inputs['input_ids']=torch.tensor([ids]);inputs['attention_mask']=torch.ones((1,len(ids)),dtype=torch.long)
    labels=torch.tensor([labels],device=device)
    assert (labels!=-100).sum()>0
    return {k:v.to(device) for k,v in inputs.items()},labels,active


def fixtures(root):
    from PIL import Image,ImageDraw
    root.mkdir(parents=True,exist_ok=True)
    im=Image.new('RGB',(112,112),'#142236');ImageDraw.Draw(im).rectangle((12,12,50,50),fill='red');im.save(root/'toy.png')
    def r(kind,prefix,prompt,target,image=''):
        return dict(kind=kind,prefix=prefix,prompt=prefix+'\n'+prompt,target=target,image=image)
    text=[r('code','[CODE]','合成玩具函数，返回常量 17。\n答案：','def toy():\n    return 17'),r('arc','[GRID]','合成网格：11 变为 22。\n答案：','22'),r('poem','[POEM]','虚构句：青云＿＿。\n答案：','小舟'),r('riddle','[RIDDLE]','玩具问题：1+1？\n答案：','二'),r('object','[GUESS]','玩具目标为蓝色积木。\n答案：','积木')]
    images=[r('picture','[PICTURE]','方块是什么颜色？\n答案：','红色','toy.png'),r('cast','[CAST]','红方块对应 A，其他选项 B-I。\n答案：','A','toy.png'),r('math','[CHOICE]','玩具选择：A=1 B=2 C=3 D=4。\n答案：','B','toy.png'),r('cast','[PICK]','可选格：2、5、9\n答案：','5','toy.png')]
    rows=text+images
    (root/'toy.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf8')
    return rows


def batch_row(rows,step,rank,world,mode,overfit=False):
    if overfit:return rows[0]
    if mode=='exp_b':
        texts=[r for r in rows if not r.get('image')];images=[r for r in rows if r.get('image')]
        combo=step%3
        pool=images if combo==1 or (combo==2 and rank==1) else texts
        return pool[(step+rank)%len(pool)]
    return rows[(step*world+rank)%len(rows)]


def load_base(model,device):
    from transformers import AutoModelForImageTextToText
    return AutoModelForImageTextToText.from_pretrained(model,torch_dtype=torch.bfloat16,local_files_only=True).to(device)


def fingerprint(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if p.requires_grad:h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def data_files(source):
    files = sorted(source.glob('*.jsonl')) if source.is_dir() else [source]
    if not files:
        raise ValueError(f'No JSONL files in {source}')
    return files


def load_rows(source):
    rows = []
    digest = hashlib.sha256()
    root = source if source.is_dir() else source.parent
    images = set()
    for path in data_files(source):
        raw = path.read_bytes()
        digest.update(path.name.encode() + b'\0' + hashlib.sha256(raw).digest())
        for line in raw.decode('utf8').splitlines():
            if line.strip():
                row = json.loads(line)
                rows.append(row)
                if row.get('image'):
                    images.add(row['image'])
    for image in sorted(images):
        with (root / image).open('rb') as stream:
            digest.update(image.encode() + b'\0' + hashlib.file_digest(stream, 'sha256').digest())
    if not rows:
        raise ValueError('Empty dataset')
    return rows, root, digest.hexdigest()


def epoch_indices(sampler, epoch, offset):
    sampler.set_epoch(epoch)
    indices = list(sampler)
    if not 0 <= offset <= len(indices):
        raise ValueError('Invalid sampler_offset')
    return indices[offset:]


def atomic_checkpoint(path, writer):
    temp = Path(tempfile.mkdtemp(prefix='.checkpoint-', dir=path.parent))
    try:
        writer(temp)
        os.replace(temp, path)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def rotate_checkpoints(root, limit):
    checkpoints = sorted(root.glob('checkpoint-step-*'))
    for path in checkpoints[:-limit]:
        shutil.rmtree(path)


def rng_state():
    return {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(), 'python': random.getstate(), 'numpy': np.random.get_state()}


def validate_adapter_init_args(resume_from, init_adapter_from):
    if resume_from and init_adapter_from:
        raise ValueError('--resume-from and --init-adapter-from are mutually exclusive')


def load_adapter_weights_only(model, adapter_dir: Path) -> int:
    """Load ONLY LoRA adapter weights from adapter_dir (never optimizer/scheduler/step state)."""
    adapter_dir = Path(adapter_dir)
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f'Adapter directory not found: {adapter_dir}')
    safetensors_path = adapter_dir / 'adapter_model.safetensors'
    bin_path = adapter_dir / 'adapter_model.bin'
    if safetensors_path.is_file():
        from safetensors.torch import load_file
        adapter_sd = load_file(str(safetensors_path))
    elif bin_path.is_file():
        adapter_sd = torch.load(str(bin_path), map_location='cpu', weights_only=True)
    else:
        raise FileNotFoundError(f'No adapter_model.safetensors or adapter_model.bin found in {adapter_dir}')
    if not isinstance(adapter_sd, dict) or not adapter_sd:
        raise ValueError(f'Adapter state dict is empty or invalid in {adapter_dir}')
    lora_keys = [k for k in adapter_sd if 'lora_A' in k or 'lora_B' in k]
    if not lora_keys:
        raise ValueError(f'No LoRA keys (lora_A/lora_B) found in {adapter_dir}')
    from peft import set_peft_model_state_dict
    set_peft_model_state_dict(model, adapter_sd)
    return len(adapter_sd)


def training_config_hash(args, world, schedule_steps):
    config={key:getattr(args,key) for key in ('model','mode','grad_accum','max_length','task_weights','choice_loss','overfit','smoke','lr')}
    config.update(world=world,seed=SEED,schedule_steps=schedule_steps)
    config.update(hidden_artifact=PIN,loss_weights=MIX)
    init_adapter=getattr(args,'init_adapter_from',None)
    if init_adapter is not None:
        config['init_adapter_from']=str(init_adapter)
    return hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default=MODEL);p.add_argument('--data',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=['v1','exp_b'],default='v1');p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--steps',type=int);p.add_argument('--max-steps',type=int);p.add_argument('--epochs',type=int);p.add_argument('--grad-accum',type=int,default=1);p.add_argument('--max-length',type=int,default=8192);p.add_argument('--task-weights',type=json.loads,default={});p.add_argument('--choice-loss',action='store_true');p.add_argument('--resume-from',type=Path);p.add_argument('--init-adapter-from',type=Path);p.add_argument('--overfit',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--schedule-steps',type=int)
    p.add_argument('--save-steps',type=int,default=100)
    p.add_argument('--save-total-limit',type=int,default=3)
    p.add_argument('--preflight-only',action='store_true')
    args=p.parse_args()
    try:
        validate_adapter_init_args(args.resume_from, args.init_adapter_from)
    except ValueError as exc:
        p.error(str(exc))
    if args.preflight_only:
        from preflight_v1 import run
        raise SystemExit(run(args.data,args.model,args.out,args.max_length))
    if not math.isfinite(args.lr) or args.lr <= 0:
        p.error('--lr must be positive and finite')
    if min(args.grad_accum,args.save_steps,args.save_total_limit) < 1 or any(v is not None and v<1 for v in (args.steps,args.max_steps,args.epochs,args.schedule_steps)):
        p.error('Training counts must be positive')
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')=='4' and world==1 and local==0
    assert args.mode=='v1' and not args.smoke and not args.resume_from and not args.choice_loss
    assert args.init_adapter_from and args.epochs==1 and not args.steps and not args.max_steps
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    if world>1:dist.init_process_group('nccl')
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    args.out.mkdir(parents=True,exist_ok=True)
    if rank==0 and args.smoke:fixtures(args.out/'fixtures')
    if world>1:dist.barrier()
    source=args.out/'fixtures/toy.jsonl' if args.smoke else args.data
    if source is None:raise ValueError('--data required')
    rows,root,dataset_hash=load_rows(source)
    sampler=DistributedSampler(rows,num_replicas=world,rank=rank,shuffle=True,seed=SEED)
    steps_per_epoch=math.ceil(len(sampler)/args.grad_accum)
    epochs=args.epochs or (1 if not args.smoke and args.max_steps is None and args.steps is None else None)
    limit=args.max_steps or args.steps or (20 if args.smoke else None)
    if epochs is not None:
        limit=min(limit,epochs*steps_per_epoch) if limit else epochs*steps_per_epoch
    total=args.schedule_steps or limit
    config_hash=training_config_hash(args,world,total)
    from transformers import AutoProcessor,get_cosine_schedule_with_warmup
    processor=AutoProcessor.from_pretrained(args.model,local_files_only=True)
    base=load_base(args.model,device);base.config.use_cache=False;base.config.text_config.use_cache=False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    modeling=importlib.import_module(type(base).__module__)
    fast_path=bool(getattr(modeling,'is_fast_path_available',False))
    fast_modules=[m for m in base.modules() if hasattr(m,'chunk_gated_delta_rule')]
    fast_path_info={'is_fast_path_available':fast_path,'delta_modules':len(fast_modules),
                    'fla_modules':sum(getattr(m.chunk_gated_delta_rule,'__module__','').startswith('fla.') for m in fast_modules),
                    'causal_conv_modules':sum(getattr(m,'causal_conv1d_fn',None) is not None for m in fast_modules)}
    model,groups,stats=inject(base,args.mode,lr=args.lr)
    loaded_lora_tensors=0
    if args.init_adapter_from:
        loaded_lora_tensors=load_adapter_weights_only(model,args.init_adapter_from)
        if rank==0:
            print(json.dumps({'init_adapter_from':str(args.init_adapter_from),'loaded_lora_tensors':loaded_lora_tensors}),flush=True)
    optimizer=torch.optim.AdamW(groups,weight_decay=.01)
    scheduler=get_cosine_schedule_with_warmup(optimizer,num_warmup_steps=math.ceil(total*.03),num_training_steps=total)
    start=epoch=offset=0
    state=None
    if args.resume_from:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        state=torch.load(args.resume_from/'training_state.pt',map_location='cpu',weights_only=False)
        if state['dataset_hash']!=dataset_hash or state['training_config_hash']!=config_hash:
            raise ValueError('Checkpoint dataset or training config hash mismatch')
        set_peft_model_state_dict(model,load_file(str(args.resume_from/'adapter_model.safetensors')))
        optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        start=state['global_step'];epoch=state['epoch'];offset=state['sampler_offset']
        if args.steps is not None and args.max_steps is None:
            limit=start+args.steps
            if epochs is not None:limit=min(limit,epochs*steps_per_epoch)
    ddp=nn.parallel.DistributedDataParallel(model,device_ids=[local],find_unused_parameters=args.mode=='exp_b') if world>1 else model
    if state:
        rng=state['rng'][rank]
        torch.set_rng_state(rng['cpu']);torch.cuda.set_rng_state(rng['cuda']);random.setstate(rng['python']);np.random.set_state(rng['numpy'])
    model.train();before=fingerprint(model);logs=[];vision=set();torch.cuda.reset_peak_memory_stats(device)
    preparation_rng=rng_state()
    kd=Joint(base,rows,dataset_hash,device)
    def prep(r):return prepare(r,processor,device,args.max_length,False,root)
    print('building train-only reference bank',flush=True)
    kd.anchor(model,prep)
    kd.probe(model,prep,'before')
    kd.gradient_test(model,prep)
    torch.set_rng_state(preparation_rng['cpu']);torch.cuda.set_rng_state(preparation_rng['cuda'])
    random.setstate(preparation_rng['python']);np.random.set_state(preparation_rng['numpy'])
    assert loaded_lora_tensors==400
    (args.out/'preflight.json').write_text(json.dumps(kd.report,indent=2))
    loss_history=[]
    step=start
    def save(path):
        all_rng=[None]*world
        if world>1:dist.all_gather_object(all_rng,rng_state())
        else:all_rng=[rng_state()]
        if rank==0:
            def writer(temp):
                model.save_pretrained(temp);processor.save_pretrained(temp)
                torch.save({'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                    'global_step':step,'step':step,'epoch':epoch,'sampler_offset':offset,
                    'rng':all_rng,'dataset_hash':dataset_hash,'training_config_hash':config_hash},temp/'training_state.pt')
            atomic_checkpoint(path,writer)
            rotate_checkpoints(args.out,args.save_total_limit)
        if world>1:dist.barrier()
    while step<limit:
        indices=epoch_indices(sampler,epoch,offset) if not args.smoke else None
        count=args.grad_accum if args.smoke else min(args.grad_accum,len(indices))
        if count==0:raise ValueError('Invalid empty epoch remainder')
        optimizer.zero_grad(set_to_none=True);t=time.perf_counter();loss_sum=0;tokens=0;supervised=0;batch_types=[];sample_ids=[];sample_token_counts=[];no_sync_count=0
        aux_sums=dict(language=0.,visual=0.,ce=0.)
        for micro in range(count):
            row=batch_row(rows,step*args.grad_accum+micro,rank,world,args.mode,args.overfit) if args.smoke else rows[indices[micro]]
            inputs,labels,candidate=prepare(row,processor,device,args.max_length,args.choice_loss,root)
            positions=(labels[:,1:]!=-100).any(0).nonzero().flatten()
            use_no_sync=world>1 and args.mode=='v1' and micro<count-1
            no_sync_count+=int(use_no_sync)
            sync=ddp.no_sync() if use_no_sync else nullcontext()
            sample_ids.append(row.get('id'));sample_token_counts.append(labels.numel())
            with sync:
                output,features=kd.forward(ddp,inputs,labels,positions,row)
                ce=selected_ce(output.logits,labels,positions,candidate).mean()*float(args.task_weights.get(row['kind'],1.0))
                terms=kd.losses(row,features)
                loss=ce
                for domain,extra in terms.items():
                    loss=loss+MIX[domain]*extra
                    aux_sums[domain]+=extra.detach().item()
                aux_sums['ce']+=ce.detach().item()
                assert torch.isfinite(loss);(loss/count).backward()
            loss_sum+=loss.item();tokens+=labels.numel();supervised+=int((labels!=-100).sum());batch_types.append(bool(row.get('image')))
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        for name,module in model.named_modules():
            if '.visual.' in name and hasattr(module,'lora_B'):
                g=module.lora_B['default'].weight.grad
                if g is not None and torch.count_nonzero(g):vision.add(name)
        optimizer.step();scheduler.step();torch.cuda.synchronize();elapsed=time.perf_counter()-t
        assert abs(aux_sums['ce']+sum(MIX[k]*aux_sums[k] for k in MIX)-loss_sum)<1e-4
        loss_history.append(aux_sums)
        step+=1;offset+=count
        epoch_end=not args.smoke and offset==len(sampler)
        if epoch_end:epoch+=1;offset=0
        logs.append(dict(step=step,loss=loss_sum/count,grad_norm=float(norm),seconds=elapsed,tokens=tokens,supervised_tokens=supervised,samples=count,image_batch=batch_types,sample_ids=sample_ids,sample_token_counts=sample_token_counts,no_sync_microsteps=no_sync_count,epoch=epoch,sampler_offset=offset))
        if rank==0:print(json.dumps(logs[-1]),flush=True)
        if epoch_end:save(args.out/f'checkpoint-epoch-{epoch:06d}')
        elif step%args.save_steps==0:save(args.out/f'checkpoint-step-{step:09d}')
    assert step==64 and dict(kd.count)==dict(joint=250,replay_ce=262)
    assert all(sum(x[k] for x in loss_history)>0 for k in MIX)
    kd.probe(model,prep,'after')
    kd.report.update(rows=dict(kd.count),steps=step,per_step=loss_history,sums={k:sum(x[k] for x in loss_history) for k in ('ce','language','visual')})
    (args.out/'hidden_metrics.json').write_text(json.dumps(kd.report,indent=2))
    after=fingerprint(model)
    if logs:assert after!=before
    record={'rank':rank,'physical_gpu':int(os.environ['CUDA_VISIBLE_DEVICES'].split(',')[local]),'gpu_name':torch.cuda.get_device_name(local),'before':before,'after':after,'steps':logs,'peak_allocated':torch.cuda.max_memory_allocated(device),'peak_reserved':torch.cuda.max_memory_reserved(device),'vision_grad_modules':sorted(vision),'fast_path':fast_path_info}
    all_records=[None]*world
    if world>1:dist.all_gather_object(all_records,record)
    else:all_records=[record]
    assert len({rec['after'] for rec in all_records})==1
    if args.smoke and args.mode=='exp_b' and not args.resume_from:
        assert len(set().union(*(set(rec['vision_grad_modules']) for rec in all_records)))==18
    final=args.out/'checkpoint'
    if final.exists():final=args.out/f'checkpoint-final-{step:09d}'
    if logs:save(final)
    if rank==0:
        (args.out/'report.json').write_text(json.dumps({'mode':args.mode,'injection':stats,'records':all_records,'step':step,'choice_loss':args.choice_loss,'checkpoint':str(final),'dataset_hash':dataset_hash,'training_config_hash':config_hash,'epoch':epoch,'sampler_offset':offset,'init_adapter_from':str(args.init_adapter_from) if args.init_adapter_from else None,'loaded_lora_tensors':loaded_lora_tensors},indent=2))
    if world>1:dist.barrier();dist.destroy_process_group()


if __name__=='__main__':main()
