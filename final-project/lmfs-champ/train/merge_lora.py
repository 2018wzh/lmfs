"""Deterministic BF16 merge with checkpoint and fixture equivalence evidence."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import struct
from pathlib import Path

import torch
if __package__:
    from .train_lora import MODEL,fixtures,prepare,load_base
else:
    from train_lora import MODEL,fixtures,prepare,load_base


def hash_tree(path):
    files={}
    for p in sorted(Path(path).rglob('*')):
        if p.is_file() and not any(part.startswith('.') for part in p.relative_to(path).parts) and p.name!='training_state.pt':
            with p.open('rb') as f:files[str(p.relative_to(path))]=hashlib.file_digest(f,'sha256').hexdigest()
    return {'files':files,'sha256':hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()}


def canonicalize_export(path,base,*,read_only=False):
    """Restore original Qwen VL tensor namespace; preserve every tensor byte."""
    prefix='model.language_model.visual.'; canonical='model.visual.'
    base_keys=set(json.loads((Path(base)/'model.safetensors.index.json').read_text())['weight_map'])
    actual=set();renamed=0
    for shard in sorted(path.glob('*.safetensors')):
        tmp=None
        with shard.open('rb') as src:
            size=struct.unpack('<Q',src.read(8))[0];header=json.loads(src.read(size))
            mapped={}
            for name,value in header.items():
                key=canonical+name[len(prefix):] if name.startswith(prefix) else name
                assert key not in mapped
                mapped[key]=value
                if key!=name:renamed+=1
                if key!='__metadata__':actual.add(key)
            if mapped.keys()!=header.keys():
                if read_only:raise ValueError(f"Noncanonical visual keys in {shard}")
                data=json.dumps(mapped,separators=(',',':')).encode();data+=b' '*(-len(data)%8)
                tmp=shard.with_suffix('.canonical.tmp')
                with tmp.open('wb') as dst:
                    dst.write(struct.pack('<Q',len(data)));dst.write(data);shutil.copyfileobj(src,dst,16<<20)
        if tmp is not None:os.replace(tmp,shard)
    index=path/'model.safetensors.index.json'
    if index.exists():
        payload=json.loads(index.read_text())
        mapped={canonical+k[len(prefix):] if k.startswith(prefix) else k:v for k,v in payload['weight_map'].items()}
        if mapped!=payload['weight_map']:
            if read_only:raise ValueError('Noncanonical index')
            payload['weight_map']=mapped;index.write_text(json.dumps(payload,indent=2))
    missing=sorted(base_keys-actual);extra=sorted(actual-base_keys)
    assert all(k.startswith('mtp.') or k.endswith('lm_head.weight') for k in missing+extra),(missing,extra)
    return {'renamed_visual_keys':renamed,'missing':missing,'extra':extra}


@torch.inference_mode()
def collect(model,processor,rows,root,device):
    model.eval();results=[]
    for row in rows:
        inputs,labels,candidate=prepare(row,processor,device,8192,True,root)
        positions=(labels[:,1:]!=-100).any(0).nonzero().flatten()
        logits=model(**inputs,logits_to_keep=positions,use_cache=False).logits.float().cpu()
        results.append((row['kind'],logits,positions.cpu(),labels[:,positions+1].cpu()))
    return results


def compare(ref,got):
    results=[]
    for (kind,a,positions,targets),(other,b,other_positions,other_targets) in zip(ref,got,strict=True):
        assert kind==other and a.shape==b.shape
        assert torch.equal(positions,other_positions) and torch.equal(targets,other_targets)
        probs_a=a.softmax(-1);probs_b=b.softmax(-1)
        diff=(a-b).abs()
        flat=int(diff.argmax())
        batch,position,token=torch.unravel_index(torch.tensor(flat),diff.shape)
        prob_diff=(probs_a-probs_b).abs()
        _,prob_position,prob_token=torch.unravel_index(prob_diff.argmax(),prob_diff.shape)
        pa=probs_a[batch,position];pb=probs_b[batch,position]
        top=pa.topk(2);gold=int(targets[batch,position])
        results.append({'kind':kind,'max_difference_token':int(token),'causal_position':int(positions[position]),
            'max_probability_difference_token':int(prob_token),'max_probability_difference_position':int(positions[prob_position]),
            'original_top_ids':top.indices.tolist(),'original_top_probs':top.values.tolist(),
            'original_margin':float(top.values[0]-top.values[1]),
            'target_token':gold,'target_probability_before':float(pa[gold]),'target_probability_after':float(pb[gold]),
            'target_probability_delta':float(pb[gold]-pa[gold]),'max_abs_logit_diff':float((a-b).abs().max()),'max_abs_prob_diff':float((probs_a-probs_b).abs().max()),'argmax_matches':int((a.argmax(-1)==b.argmax(-1)).sum()),'positions':a.shape[1]})
    return {'fixtures':results,'max_abs_logit_diff':max(x['max_abs_logit_diff'] for x in results),'max_abs_prob_diff':max(x['max_abs_prob_diff'] for x in results),'argmax_rate':sum(x['argmax_matches'] for x in results)/sum(x['positions'] for x in results)}


def apply_adapter_scale(model, scale: float) -> int:
    """Scale effective LoRA delta once (W_base + scale * dW) via module.scaling.

    Never scales both lora_A and lora_B (which would apply scale**2).
    Returns the number of adapter scaling entries updated (0 when scale == 1.0).
    """
    if not math.isfinite(scale):
        raise ValueError(f"Adapter scale must be finite, got {scale!r}")
    if scale == 1.0:
        return 0
    count = 0
    for module in model.modules():
        scaling = getattr(module, "scaling", None)
        if isinstance(scaling, dict) and hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            for adapter_name in list(scaling.keys()):
                scaling[adapter_name] = scaling[adapter_name] * scale
                count += 1
    if count == 0:
        raise ValueError("No LoRA scaling entries found to scale")
    return count


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',default=MODEL);p.add_argument('--adapter',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--scale',type=float,default=1.0);p.add_argument('--verify-existing',action='store_true');args=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='4'
    if not math.isfinite(args.scale):raise ValueError(f'Adapter scale must be finite, got {args.scale!r}')
    if args.out.exists()!=args.verify_existing:raise ValueError('Use --verify-existing only for an existing merged output')
    if args.verify_existing and args.report.resolve().is_relative_to(args.out.resolve()):
        raise ValueError('Verification report must be outside merged output')
    from peft import PeftModel
    from transformers import AutoProcessor,AutoModelForImageTextToText
    device=torch.device('cuda:0');torch.manual_seed(20261221)
    processor=AutoProcessor.from_pretrained(args.base,local_files_only=True)
    root=args.report.parent/(args.report.stem+'_fixtures');rows=fixtures(root)
    base=load_base(args.base,device);model=PeftModel.from_pretrained(base,args.adapter,is_trainable=False)
    scaled_modules=apply_adapter_scale(model,args.scale)
    refs=collect(model,processor,rows,root,device)
    merged=model.merge_and_unload(safe_merge=True);assert not any('lora_' in n for n,_ in merged.named_parameters());assert not any(hasattr(m,'lora_A') for m in merged.modules())
    in_memory=collect(merged,processor,rows,root,device)
    if not args.verify_existing:
        merged.save_pretrained(args.out,safe_serialization=True);processor.save_pretrained(args.out);processor.tokenizer.save_pretrained(args.out)
    del merged
    del model,base;gc.collect();torch.cuda.empty_cache()
    key_audit=canonicalize_export(args.out,args.base,read_only=args.verify_existing)
    reloaded,info=AutoModelForImageTextToText.from_pretrained(args.out,torch_dtype=torch.bfloat16,local_files_only=True,output_loading_info=True);reloaded=reloaded.to(device)
    residual=[n for n,_ in reloaded.named_parameters() if 'lora_' in n];assert not residual
    for key in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
        bad=[x for x in info.get(key,[]) if not (isinstance(x,str) and ('mtp.' in x or x.endswith('lm_head.weight')))]
        assert not bad,(key,bad)
    actual=collect(reloaded,AutoProcessor.from_pretrained(args.out,local_files_only=True),rows,root,device)
    results={'adapter_scale':args.scale,'scaled_modules':scaled_modules,'base':hash_tree(Path(args.base)),'adapter':hash_tree(args.adapter),'merged':hash_tree(args.out),'loading_info':info,'canonical_keys':key_audit,'residual_lora':residual,'comparison':compare(refs,actual),'stages':{'A_B':compare(refs,in_memory),'B_C':compare(in_memory,actual),'A_C':compare(refs,actual)}}
    args.report.write_text(json.dumps(results,indent=2,default=lambda obj:sorted(obj) if isinstance(obj,set) else str(obj)));print(json.dumps(results['comparison']),flush=True)


if __name__=='__main__':main()
