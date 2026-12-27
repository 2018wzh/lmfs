"""Offline ablation only. Use three frozen language adapters with one shared S0."""
import json,hashlib
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
W=Path('/sata/public/zhw/lmfs-v6')
V=Path('/sata/public/zhw/lmfs-v5')
jobs={
  'poetry':(W/'p305/model_run/checkpoint-epoch-000001','7c4973000cd80dc5fe55e5a1fb40da4f31e62a5a3f9ae5ae935d95f210111309'),
  'general':(V/'b4_run/checkpoint-epoch-000002','7b0415d6dcfe504bcfa900b12abb0b5fcfbd42d6dfc47292ac16a01b9770433d'),
  'reason':(V/'arc_only/checkpoint-epoch-000001','8514fea3ab7f21f9c124f0486bed7f03780572c152e74f4a4b9d3b8b17629650')}
from combine import digest
torch.set_num_threads(2)
root=W/'route305'
root.mkdir()
meta={}
for tag,(parent,expected) in jobs.items():
    d=root/tag
    cfg=json.loads((parent/'adapter_config.json').read_text())
    assert cfg['base_model_name_or_path']==str(V/'pilot/merged')
    assert cfg['r']==128 and cfg['lora_alpha']==256 and not cfg['use_rslora']
    assert set(cfg['rank_pattern'].values())=={128} and set(cfg['alpha_pattern'].values())=={256}
    # vLLM accepts a uniform rank, but not per-module overrides. Collapse only after checking every value.
    cfg['rank_pattern']={};cfg['alpha_pattern']={}
    cfg['base_model_name_or_path']=str(V/'pilot/merged')
    src=parent/'adapter_model.safetensors'
    assert digest(src)==expected
    obj=load_file(src,device='cpu')
    assert len(obj)==400 and all('.lora_A.' in k or '.lora_B.' in k for k in obj)
    assert sum('.lora_B.' in k for k in obj)==200
    d.mkdir()
    for k,t in obj.items():
        if '.lora_B.' in k:obj[k]=t*.8
    save_file(obj,d/'adapter_model.safetensors',metadata={'format':'pt'})
    (d/'adapter_config.json').write_text(json.dumps(cfg,indent=2))
    meta[tag]={'source':expected,'export':digest(d/'adapter_model.safetensors'),'scale':.8,'rank':128,'targets':sorted(cfg['target_modules'])}
    del obj
    print(tag,meta[tag],flush=True)
assert meta['poetry']['targets']==meta['reason']['targets']==meta['general']['targets']
(root/'manifest.json').write_text(json.dumps(meta,indent=2))
