"""Training-only, cross-width hidden-state relational distillation for one pinned MB dataset."""
from pathlib import Path
from collections import Counter
import json,hashlib,torch,numpy as np
import torch.nn.functional as F
PIN='40352ac81feab64551ec744cde636294a56c87a125ee807ea02eb04d3b7e30dd'
DATASET='44a64110a2f0d0ba280ad623780f8b800eaf42a95ca429aff7d1fd7ae6e121a4'
TEXT=(16,29)
VISUAL=(8,16)
MIX={'visual':0.15,'language':0.12}

def unit(x):
    return F.normalize(x.float(),dim=-1,eps=1.e-7)

def centered(x):
    x=x.float()
    return unit(x-x.mean(dim=-2,keepdim=True))

def spatial_relation(z,h,w):
    """[2,H*W,C] -> [2,120] centered cosine similarities over a 4 by 4 grid."""
    n,seq,c=z.shape
    if n!=2 or seq!=h*w or min(h,w)<4:raise ValueError('Bad visual token grid')
    pooled=F.adaptive_avg_pool2d(z.float().transpose(1,2).reshape(n,c,h,w),(4,4))
    a=centered(pooled.flatten(2).transpose(1,2))
    i,j=torch.triu_indices(16,16,1,device=z.device)
    return (a@a.transpose(-1,-2))[:,i,j]

def language_targets(flat,n=421):
    i,j=torch.triu_indices(n,n,1,device=flat.device)
    if flat.shape!=(2,len(i)):raise ValueError('Bad upper triangle')
    gram=flat.new_zeros((2,n,n))
    gram[:,i,j]=flat
    return gram+gram.transpose(-1,-2)

def divergence(predicted,teacher):
    if predicted.shape!=teacher.shape or teacher.requires_grad:raise ValueError('Invalid target')
    return (1.-(unit(predicted)*unit(teacher)).sum(-1).clamp(-1,1)).mean()

class Transfer:
    def __init__(self,base,rows,pool,dataset_hash,device):
        assert __debug__ and dataset_hash==DATASET and len(rows)==768
        assert base.config.image_token_id==248056 and len(base.model.language_model.layers)==32
        assert all(r['meta']['split']=='train' for r in rows)
        self.vision=[r for r in rows if r.get('image')]
        self.text=[r for r in rows if not r.get('image')]
        self.index={r['id']:(m,i) for m,arr in [('visual',self.vision),('language',self.text)]for i,r in enumerate(arr)}
        assert len(self.vision)==347 and len(self.text)==421 and len(self.index)==768
        # The original row order and image identities are part of the teacher/student contract.
        manifest=[]
        for r in rows:
            item={'key':hashlib.sha256(r['id'].encode()).hexdigest(),'kind':r['kind']}
            if r.get('image'):item.update(image=r['meta']['image_sha256'])
            else:item.update(prompt=r['prompt'],target=r['target'])
            manifest.append(item)
        order=hashlib.sha256(json.dumps(manifest,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
        assert order=='fd332b0cec1914ceb16a5455556f59a724a5f1bb5ee2825d75c70c3ca117d668'
        self.directory=Path(pool)
        meta=json.loads((self.directory/'features.json').read_bytes())
        assert meta['inputs']==order and meta['npz_sha256']==PIN
        assert meta['language']['blocks']==[20,36] and meta['visual']['blocks']==[13,27]
        f=self.directory/'features.npz'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==PIN
        with np.load(f,allow_pickle=False)as a:
            self.gt_img=torch.tensor(a['visual'],dtype=torch.float32,device=device)
            self.gt_txt=language_targets(torch.tensor(a['language'],dtype=torch.float32,device=device))
        assert self.gt_img.shape==(347,2,120)
        for x in (self.gt_img,self.gt_txt):
            assert x.isfinite().all() and x.abs().max()<=1.001 and x.std()>.001 and not x.requires_grad
        self.image_id=base.config.image_token_id
        self.count=Counter()
        self.layers=base.model.language_model.layers
        self.bank=None
        self.report=dict(teacher=meta['teacher'],feature_hash=PIN,student_vision=VISUAL,student_text=TEXT,
                         teacher_text=meta['language']['blocks'],teacher_vision=meta['visual']['blocks'],mix=MIX,
                         target_identity=order,teacher_grad=False,probe_gradient={},objective='centered relation cosine')
    def forward(self,model,inputs,labels,positions,r):
        visual=bool(r.get('image'));numbers=VISUAL if visual else TEXT
        keep=(inputs['input_ids'][0]==self.image_id) if visual else (labels[0]!=-100)
        if not visual:
            keep=keep.clone();keep[-1]=False # Match the same training continuation, excluding EOS.
        mask=keep.nonzero().flatten()
        assert mask.numel()>0
        states={}
        def hook(n):
            def get(_,args,out):
                h=out[0] if isinstance(out,tuple)else out
                assert h.ndim==3 and h.shape[0]==1
                # Do not add autograd operations inside a checkpointed block.
                # Register a reference only. Indexing is done after the module has returned.
                states[n]=h
            return get
        # Only capture the original forward. No persistent hooks during recomputation or serving.
        hooks=[self.layers[n-1].register_forward_hook(hook(n)) for n in numbers]
        try:output=model(**inputs,logits_to_keep=positions,use_cache=False)
        finally:
            for h in hooks:h.remove()
        z=torch.stack([states[j][0].index_select(0,mask).float() for j in numbers])
        if visual:
            t,h,w=map(int,inputs['image_grid_thw'][0].tolist())
            assert t==1 and h%2==w%2==0
            feat=spatial_relation(z,h//2,w//2)
        else:feat=z.mean(1)
        return output,feat
    def loss(self,row,feat,record=True):
        k,i=self.index[row['id']]
        if k=='visual':
            pred=feat
            teacher=self.gt_img[i]
        else:
            u=unit(feat-self.center)
            pred=torch.einsum('ld,lnd->ln',u,self.bank)
            # Self-similarity contributes no information.
            off=pred.new_ones(pred.shape[-1]);off[i]=0
            pred=pred*off
            teacher=self.gt_txt[:,i]
        kd=divergence(pred,teacher)
        if record:
            assert kd.requires_grad and kd.isfinite()
            self.count[k]+=1
        return kd,MIX[k],k
    @torch.no_grad()
    def anchor(self,model,prepare):
        """Fixed student reference bank. Used during training only, all 421 are already train split."""
        model.eval()
        features=[]
        for r in self.text:
            x,y,_=prepare(r)
            _,feat=self.forward(model,x,y,torch.tensor([0],device=y.device),r)
            features.append(feat)
        table=torch.stack(features,dim=1)
        self.center=table.mean(dim=1)
        self.bank=centered(table).detach()
        assert self.bank.isfinite().all() and self.bank.shape==(2,len(self.text),2560)
        self.report['anchors']=len(features)
        model.train()
    @torch.no_grad()
    def probe(self,model,prepare,label):
        model.eval()
        metrics={'visual':[],'language':[]}
        for arr in [self.text,self.vision]:
            for i in np.linspace(0,len(arr)-1,24,dtype=int):
                r=arr[i]
                x,y,_=prepare(r)
                _,feat=self.forward(model,x,y,torch.tensor([0],device=y.device),r)
                l,_,k=self.loss(r,feat,record=False)
                assert l.isfinite()
                metrics[k].append(l.item())
        self.report[label]={k:dict(n=len(v),mean=float(np.mean(v)))for k,v in metrics.items()}
        print('hidden training probe',label,self.report[label],flush=True)
        model.train()
    def gradient_test(self,model,prepare):
        # Check the auxiliary loss alone actually reaches an early trainable adapter.
        model.train()
        weights=[p for n,p in model.named_parameters() if '.language_model.layers.0.' in n and 'lora_B' in n and p.requires_grad]
        assert weights
        for r in [self.text[0],self.vision[0]]:
            x,y,_=prepare(r)
            _,feat=self.forward(model,x,y,torch.tensor([0],device=y.device),r)
            kd,_,k=self.loss(r,feat,record=False)
            gradients=torch.autograd.grad(kd,weights,allow_unused=False)
            length=torch.stack([g.float().square().sum() for g in gradients]).sum().sqrt()
            assert torch.isfinite(length) and length.item()>1.e-12
            self.report['probe_gradient'][k]=length.item()
        assert all(p.grad is None for p in weights)
        print('hidden only gradient norms',self.report['probe_gradient'],flush=True)
