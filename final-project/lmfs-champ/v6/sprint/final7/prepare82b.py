"""Prepare the original chat template and two-image action/continuation objective.
Image tokens and user prefix are never targets. Retain the verified numeric/short answer and turn ending.
"""
from pathlib import Path
import os,io,json,hashlib,zipfile,sys
Z=Path(__file__).resolve().parent; D=Z.parent
h=lambda b:hashlib.sha256(b).hexdigest()
def check_and_stage():
    assert __debug__
    src=Z/'native_data.zip'
    assert h(src.read_bytes())=='d3c9c5de39b178497ecc5b6b3b6d195101b5764fb23026b1a08f018010d7d7a6'
    audit=Z/'native_audit.zip'
    assert h(audit.read_bytes())=='eec0d690f003d14f0b63efc26995c889e60e43de5e0a4dacad55b8498bedbede'
    root=Z/'native/fit'
    with zipfile.ZipFile(audit)as z:held={t['id']for t in json.loads(z.read('items.json'))}
    assert len(held)==45
    with zipfile.ZipFile(src)as z:
        assert not z.testzip()
        rows=list(map(json.loads,z.read('train.jsonl').splitlines()))
        assert len({r['id']for r in rows})==len(rows)==768 and held.isdisjoint(r['id'] for r in rows)
        for r in rows:
            assert r['meta']['split']=='train'and not r['meta'].get('diagnostic_only') and r['meta'].get('eligible_for_training',True)
            if r.get('image'):assert h(z.read(r['image']))==r['meta']['image_sha256']
        for name in z.namelist():
            p=root/name
            assert p.resolve().is_relative_to(root.resolve())and not p.is_symlink()and(name=='train.jsonl'or name.endswith(('.png','.jpg','.webp')))
            p.parent.mkdir(parents=True,exist_ok=True)
            if not p.exists():
                with p.open('xb')as out:out.write(z.read(name))
            assert p.read_bytes()==z.read(name)
    zpath=Z/'native82.zip'
    assert h(zpath.read_bytes())=='9ce50f96a4ac8ad20242777cc7976dbcf732a54ecca92d7a45deb834a35eca7c'
    with zipfile.ZipFile(zpath)as z:
        rt=Z/'native/runtime'
        if not rt.exists():z.extractall(rt)
        for k in z.namelist():assert (rt/k).read_bytes()==z.read(k)
    return root

def trainer():
    path=D/'train4/train/train_lora.py'
    if not path.exists():path=Z/'train4_origin.py'
    assert h(path.read_bytes())=='87cf105a1c876b35da6f9e4f63c6606fa5a1f7d5aa847fdf071f3723b704414e'
    s=path.read_text()
    patches=[
      ('ROOT=Path(__file__).resolve().parents[1]',"""ROOT=Path(__file__).resolve().parents[1]/'train4'"""),
      ("    tok=processor.tokenizer;prompt=row['prompt'];image=row.get('image');kwargs={}", """    if row['meta'].get('native'):
        from prepare82b import prepare_native
        return prepare_native(row,processor,device,max_length,root)
    tok=processor.tokenizer;prompt=row['prompt'];image=row.get('image');kwargs={}"""),
      ('    rows,root,dataset_hash=load_rows(source)',"""    rows,root,dataset_hash=load_rows(source)
    assert dataset_hash=='e8b065cbc07de7267bea2551434042accb642548a331a425e9e498218c378a8c'
    assert len(rows)==768 and args.epochs==1 and args.grad_accum==8 and not args.resume_from
    assert args.mode=='v1' and world==1 and not args.choice_loss
    from prepare82b import control,configure
    configure()"""),
      ('    processor=AutoProcessor.from_pretrained(args.model,local_files_only=True)',"""    processor=AutoProcessor.from_pretrained(args.model,local_files_only=True)
    from prepare82b import configure_processor
    configure_processor(processor)"""),
      ("    config.update(world=world,seed=SEED,schedule_steps=schedule_steps)","    config.update(world=world,seed=SEED,schedule_steps=schedule_steps,native_format='qwen82',view='3x3_student_one_hop')"),
      ("        if epoch_end:save(args.out/f'checkpoint-epoch-{epoch:06d}')","        if epoch_end:assert step==96"),
      ("    if logs:save(final)", """    if logs:
        assert step==96 and loaded_lora_tensors==400 and sum(control.values())==512
        assert dict(control)==dict(plain=193,skip=50,dual=269)
        final.mkdir()
        model.save_pretrained(final)
        (args.out/'native.json').write_text(json.dumps(dict(objects=dict(control),steps=step,verified_action_prefix=True,image_labels_masked=True),indent=2))""")]
    for a,b in patches:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    compile(s,'train82b.py','exec')
    dest=Z/'train82b.py'
    if not dest.exists():dest.write_bytes(s.encode())
    assert dest.read_bytes()==s.encode()
    print('training source',h(dest.read_bytes()))
import collections
control=collections.Counter()
def configure():
    rt=Z/'native/runtime'
    sys.path.insert(0,str(rt))
    from harness.native_turn import zoom,native_user
    assert h((rt/'harness/native_turn.py').read_bytes())==h(zipfile.ZipFile(Z/'native82.zip').read('harness/native_turn.py'))
def configure_processor(proc):
    path=D/'mb/model/chat_template.jinja'
    if not path.exists():path=Z.parents[2]/'v5/evidence/candidate_v5_B4E2/model/chat_template.jinja'
    raw=path.read_bytes()
    assert h(raw)=='a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715'
    t=proc.tokenizer;t.chat_template=raw.decode()
    for k,i in [('<think>',248068),('</think>',248069),('<|im_end|>',248046),('<|image_pad|>',248056)]:
        assert t.convert_tokens_to_ids(k)==i
def prepare_native(r,processor,device,max_length,root):
    import torch
    from PIL import Image
    from harness.native_turn import VISION,zoom,native_user
    if not r['meta']['native']or r['prefix']!='[CHECK]'or not r['prompt'].startswith('[CHECK]\n'):raise ValueError('invalid native record')
    raw=(root/r['image']).read_bytes();assert h(raw)==r['meta']['image_sha256']
    imgs=[Image.open(io.BytesIO(raw)).convert('RGB')]
    tok=processor.tokenizer
    full=native_user(tok,r['prompt'][8:],True)+r['target']
    a=r['meta']['action']
    if a:
        trigger='<zoom>'+a+'</zoom>\n'
        assert full.count(trigger)==1
        if a!='X':
            cropped,_=zoom(raw,a);imgs.append(Image.open(io.BytesIO(cropped)).convert('RGB'))
            full=full.replace(trigger,trigger+VISION+'\n')
    full+='<|im_end|>'
    data=processor(text=[full],images=imgs,return_tensors='pt',add_special_tokens=False)
    ids=data['input_ids'][0].tolist();assert 0<len(ids)<=max_length
    assert ids.count(248068)==ids.count(248069)==ids.count(248046)-1==1
    assert len(data['image_grid_thw'])==len(imgs)==ids.count(248053)==ids.count(248054)
    assert ids.index(248068)<ids.index(248069)<len(ids)-2 and ids[-1]==248046
    i=ids.index(248068)+1
    assert ids[i]==198
    i+=1
    labels=[-100]*i+ids[i:]
    if a:
        check=tok.encode('<zoom>'+a+'</zoom>',add_special_tokens=False)
        # The action itself must be teacher-forced, including the letter.
        assert tok.decode(ids[i:i+len(check)+2],skip_special_tokens=False).startswith('<zoom>'+a+'</zoom>')
    if len(imgs)==2:
        lo=ids.index(248053,i);hi=ids.index(248054,lo)+1
        assert lo>i+1 and hi<ids.index(248069)
        labels[lo:hi]=[-100]*(hi-lo)
    assert labels[ids.index(248069)]==248069 and not any(x in labels for x in [248053,248054,248056])
    control['dual' if len(imgs)==2 else 'skip'if a else 'plain']+=1
    return {k:v.to(device)for k,v in data.items()},torch.tensor([labels],device=device),None
def test():
    import torch
    from transformers import AutoProcessor
    configure()
    root=Z/'native/fit'
    loc='/data/lmfs2026/base-models/Qwen3.5-4B-Base' if (D/'mb/model').exists() else str(Z.parents[2]/'v5/evidence/candidate_v5_B4E2/model')
    proc=AutoProcessor.from_pretrained(loc,local_files_only=True,trust_remote_code=False)
    configure_processor(proc)
    n=0;mx=0;targets=0
    for row in map(json.loads,(root/'train.jsonl').read_bytes().splitlines()):
        if not row['meta'].get('native'):continue
        x,y,_=prepare_native(row,proc,torch.device('cpu'),8192,root)
        n+=1;mx=max(mx,y.numel());targets+=int((y!=-100).sum())
    assert n==512 and dict(control)==dict(plain=193,skip=50,dual=269)
    print('processor verified',n,mx,targets,control)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='stage':check_and_stage();trainer()
    else:test()
