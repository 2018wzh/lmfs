"""Build pinned V8 schedules or run the frozen trainer with V8 input handling."""
import sys,json,hashlib,os
from pathlib import Path
enc=Path('data_prep/encoded/v8ready')
release=Path('data_prep/releases/v8ready')
evidence=release/'evidence'
legacy=Path('../lmfs-v6/pools/p305t')
dest=Path('runs/w6data')
def rows(path):
    with path.open() as f:
        for line in f:yield json.loads(line)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def build():
    dest.mkdir(exist_ok=True)
    meta=json.loads((enc/'encoding.json').read_text())
    assert sha(enc/'ids.u32le')==meta['ids_sha']
    assert sha(enc/'index.jsonl')==meta['index_sha']
    assert sha(legacy/'train.jsonl')=='03310bb235ea2aa6e980e983b78d2aba95de5ba93bb6c2394f11afdcf7c08af8'
    denied=set()
    for file in ['diagnostic_keys','recheck_keys']:
        for r in rows(evidence/(file+'.jsonl')):
            denied.update([r['case_id'],r['key'],r['group_id']])
    schedule=list(rows(evidence/'main_schedule.jsonl'))
    index={(r['id'],r['track']):r for r in rows(enc/'index.jsonl') if r['track'] in ('worked','fast')}
    for kind,n,extra in [('arc',2400,426),('picture',1300,96),('riddle',800,100),('object',0,2807)]:
        out=[]
        for s in schedule:
            if s['kind']!=kind:continue
            assert not denied.intersection((s['key'],s['id'],s['group_id'])),s
            for track in (['worked','fast'] if s['fast'] else ['worked']):
                r=index[s['id'],track].copy()
                assert r['kind']==kind and r['group_id']==s['group_id'] and len(r['images'])<=1
                if r['images']:
                    p=release/'train'/r['images'][0]
                    assert sha(p)==p.stem
                    r['image']=str(p.resolve())
                r['ids_sha']=meta['ids_sha']
                out.append(r)
        assert len(out)==n+n//4,(kind,len(out))
        source={'picture':legacy/'train.jsonl','object':Path('data_prep/object_lora.jsonl')}.get(kind,Path('teammate_admitted')/(kind+'.jsonl'))
        for r in rows(source):
            if r['kind']!=kind:continue
            assert not denied.intersection([r['id'],r.get('group_id'),r['meta'].get('group_id')])
            if kind=='picture':
                assert r['meta']['split']=='train'
                p=legacy/r['image']
                assert sha(p)==r['meta']['image_sha256']
                r['image']=str(p.resolve())
            else:assert r['bank52_leakage_hits']==0 and not r['image']
            out.append(r)
        assert len(out)==n+n//4+extra,(kind,len(out))
        assert len({(r['id'],r.get('track')) for r in out})==len(out)
        p=dest/(kind+'.jsonl')
        p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
        print(kind,len(out),sha(p))
if __name__=='__main__' and sys.argv[1]=='build':
    build()
    sys.exit()
import torch,numpy as np
from PIL import Image
sys.path.insert(0,str(Path('../lmfs-v5/train').resolve()))
import train_lora as trainer
direct=trainer.prepare
tokens=np.memmap(enc/'ids.u32le',dtype='<u4',mode='r')
def prepare(row,processor,device,max_length,use_choice=False,root=Path('.')):
    if 'loss_spans' not in row:return direct(row,processor,device,max_length,use_choice,root)
    start=row['offset']
    x=torch.tensor(tokens[start:start+row['length']].astype('int64'))[None,:]
    assert x.numel()==row['length']<=max_length
    labels=torch.full_like(x,-100)
    for a,b in row['loss_spans']:
        assert 0<a<b<=x.numel()
        labels[:,a:b]=x[:,a:b]
    args=dict(input_ids=x,attention_mask=torch.ones_like(x))
    if row.get('image'):
        with Image.open(row['image']) as im:
            args.update(processor.image_processor(images=[im.convert('RGB')],return_tensors='pt'))
        assert args['image_grid_thw'].tolist()==row['image_grid_thw']
        args['mm_token_type_ids']=(x==processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')).long()
        assert args['mm_token_type_ids'].sum()==args['image_grid_thw'].prod()//4
    return {k:v.to(device) for k,v in args.items()},labels.to(device),None
trainer.prepare=prepare
kind=sys.argv.pop(1)
rank=64 if kind in ('arc','picture') else 32
trainer.spec.LANGUAGE_LORA_R=rank
trainer.spec.LANGUAGE_LORA_ALPHA=rank*2
if kind=='test':
    from transformers import AutoProcessor
    proc=AutoProcessor.from_pretrained('../lmfs-v6/candidate_v6_p305t_trace2/model')
    for p in dest.glob('*.jsonl'):
        seen=set()
        for r in rows(p):
            if r.get('track') in seen:continue
            args,y,_=prepare(r,proc,'cpu',8192)
            seen.add(r.get('track'))
            print(p.stem,r.get('track'),y.shape,(y!=-100).sum().item())
else:
    assert json.loads(Path('status/merge.json').read_text())['residual']==0
    sys.argv.extend(['--model',str(Path('base_mb').resolve()),'--data',str(dest/(kind+'.jsonl')),
        '--out','loras/'+kind,'--epochs','1','--grad-accum','8','--lr','2e-5',
        '--save-steps','100','--save-total-limit','1'])
    trainer.main()
