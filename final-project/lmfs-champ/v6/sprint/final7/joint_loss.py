"""Additional offline transfer on exactly the 250 newly verified diagrams.
The language path aligns target spans, not the student's visual tokens, with a
text-only teacher conditioned on verified grid data. Spatial targets come from
the actual image encoder. There is no teacher, bank or hook at inference.
"""
import sys,json,hashlib,zipfile
from pathlib import Path
from collections import Counter
import torch
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'v71'))
from hidden_loss import unit,centered,language_targets,divergence,spatial_relation
MIX={'visual':.15,'language':.12}
SPATIAL=(8,16)
TEXT=(16,29)
PIN=json.loads((D/'h75/features.json').read_bytes())['npz_sha256']
def sha(blob):return hashlib.sha256(blob).hexdigest()
class Joint:
    def __init__(self,base,rows,dataset_hash,device):
        assert len(rows)==512 and all(r['meta']['split']=='train' and not r['meta'].get('diagnostic_only') for r in rows)
        assert base.config.image_token_id==248056 and len(base.model.language_model.layers)==32
        self.img=base.config.image_token_id
        self.layers=base.model.language_model.layers
        self.rows=[r for r in rows if r['meta']['source']=='v7_generated']
        self.idx={r['id']:i for i,r in enumerate(self.rows)}
        assert len(self.idx)==len(self.rows)==250
        path=D/'lessons.zip'
        assert sha(path.read_bytes())=='cf39c37be498146400217fdb659ed5015b891e6648ca745181b3b0156a9376f7'
        with zipfile.ZipFile(path)as archive:
            inputs=json.loads(archive.read('pool.json'))
            arms={k:[t for t in map(json.loads,archive.read(k+'.jsonl').splitlines()) if t['meta']['source']=='v7_generated']for k in ('reader','script')}
        [arm]=[k for k in arms if inputs['arms'][k]['dataset']==dataset_hash]
        assert self.rows==arms[arm]
        payload=[]
        for a,b in zip(arms['reader'],arms['script']):
            assert a['id']==b['id']and a['meta']==b['meta']and a['meta']['teacher_checked']
            payload.append(dict(key=sha(a['id'].encode()),image=a['meta']['image_sha256'],reader=[a['prompt'],a['target']],script=[b['prompt'],b['target']]))
        key=sha(json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode())
        meta=json.loads((D/'h75/features.json').read_bytes())
        assert key==meta['inputs']=='ec508de0584e968144d5f8fc508cfb81967ea182eabe15304bbfbf37a2fab8ac'
        assert meta['source']=='f40122aefafd9d63fddcfd782217dcbf3df83a5716b4f52e6fec23ae5d984076'
        assert meta['language']['blocks']==[20,36] and meta['visual']['blocks']==[13,27]
        assert meta['language']['arms']==['reader','script'] and meta['visual']['unchanged_forward']
        pool=D/'h75/features.npz'
        assert sha(pool.read_bytes())==PIN
        with np.load(pool,allow_pickle=False)as f:
            self.gt_image=torch.tensor(f['visual'],device=device,dtype=torch.float32)
            y=torch.tensor(f['language'][meta['language']['arms'].index(arm)],device=device,dtype=torch.float32)
        self.gt_text=language_targets(y,n=250)
        assert self.gt_image.shape==(250,2,120) and self.gt_text.shape==(2,250,250)
        assert all(torch.isfinite(t).all() and not t.requires_grad and t.std()>.001 for t in [self.gt_image,self.gt_text])
        self.count=Counter()
        self.report=dict(arm=arm,mix=MIX,identity=key,dataset=dataset_hash,source=meta['source'],pin=PIN,teacher=meta['teacher'],
            teacher_language=[20,36],teacher_visual=[13,27],student_language=TEXT,student_visual=SPATIAL,
            language_context='verified training grid and text prompt',vision_context='training image only',overlap_rows=250,probe_gradient={})
    def forward(self,model,inputs,labels,positions,row):
        if row['id']not in self.idx:
            return model(**inputs,logits_to_keep=positions,use_cache=False),None
        im=(inputs['input_ids'][0]==self.img).nonzero().flatten()
        target=(labels[0]!=-100).nonzero().flatten()[:-1]
        assert len(im)>0 and len(target)>0 and im[-1]<target[0]
        cache={}
        def hook(n):
            def snap(_,args,res):cache[n]=res[0]if isinstance(res,tuple)else res
            return snap
        handles=[self.layers[n-1].register_forward_hook(hook(n))for n in sorted(set(SPATIAL+TEXT))]
        try:out=model(**inputs,logits_to_keep=positions,use_cache=False)
        finally:
            for handle in handles:handle.remove()
        t,h,w=map(int,inputs['image_grid_thw'][0].tolist())
        assert t==1 and h%2==w%2==0
        v=spatial_relation(torch.stack([cache[n][0].index_select(0,im).float()for n in SPATIAL]),h//2,w//2)
        x=torch.stack([cache[n][0].index_select(0,target).float().mean(0)for n in TEXT])
        return out,(v,x)
    def losses(self,r,fx,record=True):
        if fx is None:
            assert r['id']not in self.idx
            if record:self.count['replay_ce']+=1
            return {}
        v,x=fx;i=self.idx[r['id']]
        p=torch.einsum('ld,lnd->ln',unit(x-self.center),self.bank)
        exclude=p.new_ones(p.shape[-1]);exclude[i]=0.
        terms=dict(visual=divergence(v,self.gt_image[i]),language=divergence(p*exclude,self.gt_text[:,i]))
        if record:
            assert all(z.requires_grad and torch.isfinite(z) for z in terms.values())
            self.count['joint']+=1
        return terms
    def features(self,model,prep,r):
        x,y,_=prep(r)
        return self.forward(model,x,y,torch.tensor([0],device=y.device),r)[1]
    @torch.no_grad()
    def anchor(self,model,prep):
        model.eval()
        bank=torch.stack([self.features(model,prep,r)[1]for r in self.rows],dim=1)
        self.center=bank.mean(1);self.bank=centered(bank).detach()
        assert self.bank.shape==(2,250,2560)and torch.isfinite(self.bank).all()
        model.train()
    @torch.no_grad()
    def probe(self,model,prep,tag):
        model.eval()
        records=[]
        for i in np.linspace(0,len(self.rows)-1,32,dtype=int):
            r=self.rows[i]
            obj=self.losses(r,self.features(model,prep,r),record=False)
            records.append(dict(index=int(i),kind=r['meta']['family'],**{k:v.item()for k,v in obj.items()}))
        self.report[tag]=records
        print('joint probes',tag,{k:np.mean([t[k]for t in records])for k in MIX},flush=True)
        model.train()
    def gradient_test(self,model,prep):
        model.train()
        ps=[p for n,p in model.named_parameters() if '.language_model.layers.0.' in n and 'lora_B' in n and p.requires_grad]
        assert ps
        for name in MIX:
            r=self.rows[0]
            z=self.losses(r,self.features(model,prep,r),record=False)[name]*MIX[name]
            g=torch.autograd.grad(z,ps,allow_unused=False)
            norm=torch.stack([x.float().square().sum()for x in g]).sum().sqrt()
            assert torch.isfinite(norm)and norm.item()>1.e-12
            self.report['probe_gradient'][name]=norm.item()
        assert all(p.grad is None for p in ps)
        print('weighted gradient probe',self.report['probe_gradient'],flush=True)
