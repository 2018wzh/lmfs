"""Keep the adapted native dialogue protocol while measuring drift from the shared MB parent."""
from pathlib import Path
import hashlib,json,os,sys,shutil,subprocess,fcntl,datetime,time
Z=Path(__file__).resolve().parent
D=Z.parent
def sha(f):
    with f.open('rb')as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def parents():
    a=D/'mb/checkpoints/checkpoint-epoch-000001'
    b=D/'z7native/checkpoints/checkpoint'
    for root,h,c in [(a,'900fa3e4fbf3a621d760259768f0561c1c02b19fa7e92fea29b8efd80dd31ffe','1adae0d866e43af160e726a5bc555c31ed3c29ccb1ee54e624bf6c4681967d17'),
                     (b,'074390dba26c35c55a83a67cfe82bbbe5b2212107e072b97ffc92380fa376ef8','6b8d98d24e3daf0f3bbfd333e24999fe3f854a994347e9897bf745f698f011a4')]:
        assert sha(root/'adapter_model.safetensors')==h and sha(root/'adapter_config.json')==c
    configs=[json.load(open(t/'adapter_config.json')) for t in [a,b]]
    for cfg in configs:cfg['target_modules']=sorted(cfg['target_modules'])
    assert configs[0]==configs[1]and configs[0]['r']==128
    report=json.load(open(b.parent/'report.json'))
    assert Path(report['init_adapter_from']).resolve()==a.resolve()
    assert report['dataset_hash']=='e8b065cbc07de7267bea2551434042accb642548a331a425e9e498218c378a8c'
    assert report['step']==96
    return a,b
def mix(tag):
    from safetensors.torch import load_file,save_file
    import torch
    src,dst=parents()
    alpha={'z7native2':.5,'z7native3':.25,'z7native4':.75}[tag]
    a,b=[load_file(str(t/'adapter_model.safetensors'),device='cpu')for t in [src,dst]]
    assert len(a)==len(b)==400 and a.keys()==b.keys()
    target=D/tag/'adapter'
    target.mkdir()
    tensors={};delta=total=0
    for k,v in a.items():
        assert v.shape==b[k].shape and v.dtype==b[k].dtype==torch.float32 and v.isfinite().all()and b[k].isfinite().all()
        assert '.lora_A.'in k or '.lora_B.'in k
        delta+=float((v-b[k]).square().sum());total+=float(v.square().sum())
        tensors[k]=torch.lerp(v,b[k],alpha)
    assert 0<delta/total<.05
    out=target/'adapter_model.safetensors'
    save_file(tensors,str(out),metadata={'format':'pt'})
    shutil.copyfile(src/'adapter_config.json',target/'adapter_config.json')
    again=load_file(str(out),device='cpu')
    assert all(torch.equal(again[k],t)for k,t in tensors.items())
    meta=dict(alpha=alpha,space='rank-128 LoRA coordinates, matching init and modules',norm_ratio=(delta/total)**.5,
              parents=['mb','z7native'],adapter=sha(out))
    (D/tag/'blend.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)
def launch(name):
    import worker_fix04 as w
    from paired import check,ready,now,F
    assert name in ('z7native2','z7native3','z7native4') and Path.cwd()==D and not w.LOCAL
    ready(4);check()
    assert now()<datetime.datetime(2026,12,25,12,tzinfo=F) and not (Z/'native/stop').exists()
    assert sha(D/'train4/train/merge_lora.py')=='023de4e28e51ce21be6fa30ad3350f1e2e2b41533698a4c2c52898e2fd30e16d'
    assert shutil.disk_usage(D).free>=60*2**30
    root=D/name;root.mkdir()
    with (D.parent/'slot-4.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert w.idle(4);time.sleep(3);assert w.idle(4)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='4',CUDA_DEVICE_ORDER='PCI_BUS_ID',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
            OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONPATH=str(D/'train4'),PYTHONDONTWRITEBYTECODE='1')
        py=str(D.parents[1]/'.venv-train-fla/bin/python')
        print(now(),'blend',name,flush=True)
        try:
            subprocess.run([py,'-B',str(Z/'native_blend.py'),'mix',name],env=env,check=True,timeout=200)
            with (root/'merge.log').open('x')as stream:
                subprocess.run([py,'-B','-u','train4/train/merge_lora.py','--base','/data/lmfs2026/base-models/Qwen3.5-4B-Base',
                        '--adapter',str(root/'adapter'),'--out',str(root/'model'),'--scale','.8','--report',str(root/'merge.json')],
                        env=env,check=True,stdout=stream,stderr=subprocess.STDOUT,timeout=700)
            m=json.load(open(root/'merge.json'))
            assert m['base']['files']==json.load(open(D/'mb/merge.json'))['base']['files']
            assert not m['residual_lora']and m['comparison']['argmax_rate']==1 and m['adapter_scale']==.8
            hit=m['merged']['files']['model.safetensors']
            assert hit==sha(root/'model/model.safetensors')
            assert hit not in [json.load(open(D/v/'approved.json'))['weight'] for v in ['mb','z7native']]
            (root/'approved.json').write_text(json.dumps(dict(weight=hit,clean=True,argmax_rate=1.)))
            (root/'exit').write_text('done 0 '+now().isoformat())
            print(now(),'passed',name,hit,flush=True)
        except Exception as e:
            (root/'exit').write_text('failed '+type(e).__name__+' '+now().isoformat())
            raise
if __name__=='__main__':
    os.umask(0o077)
    assert __debug__ and D==Path('/data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7')
    if sys.argv[1]=='mix':mix(sys.argv[2])
    elif sys.argv[1]=='check':parents();print('parents checked')
    else:
        sys.path.insert(0,str(D))
        for name in sys.argv[1:]:launch(name)
