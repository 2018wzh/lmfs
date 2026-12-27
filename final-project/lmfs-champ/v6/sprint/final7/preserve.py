"""Guard the old raw protocol with a teacher frozen at the MB starting point.
Probability mass outside the 32 retained symbols is one explicit residual category.
"""
import hashlib,json
from collections import Counter
from pathlib import Path
import torch
import torch.nn.functional as F
WIDTH=32
TEMP=1.4
def compact(logits,ids=None):
    z=logits[0].float()/TEMP
    if ids is None:ids=z.topk(WIDTH,dim=-1).indices
    selected=z.gather(-1,ids)-z.logsumexp(dim=-1,keepdim=True)
    rest=(1.-selected.exp().sum(-1,keepdim=True)).clamp_min(1.e-7)
    pseudo=torch.cat([selected,rest.log()],-1)
    return F.log_softmax(pseudo,dim=-1),ids
class Retain:
    def __init__(self,rows):
        self.ids={r['id'] for r in rows if not r['meta'].get('native')}
        assert len(self.ids)==256
        self.cache={};self.seen=set();self.stats=Counter();self.details=[]
    @torch.no_grad()
    def snapshot(self,model,rows,prep):
        model.eval();stamp=hashlib.sha256()
        for row in rows:
            if row['id']not in self.ids:continue
            inputs,labels,_=prep(row)
            pos=(labels[:,1:]!=-100).any(0).nonzero().flatten()
            out=model(**inputs,logits_to_keep=pos,use_cache=False)
            q,indices=compact(out.logits)
            assert torch.isfinite(q).all() and not q.requires_grad
            assert torch.allclose(q.exp().sum(-1),torch.ones(q.size(0),device=q.device),atol=2e-6)
            self.cache[row['id']]=(q.detach(),indices.detach(),labels[0,pos+1].clone())
            stamp.update(q.cpu().numpy().tobytes());stamp.update(indices.cpu().numpy().tobytes())
            self.stats['teacher_tokens']+=q.size(0)
            del out
        assert self.ids==self.cache.keys()
        self.sha=stamp.hexdigest();model.train();torch.cuda.empty_cache()
        print('MB reference ready',len(self.cache),self.stats['teacher_tokens'],self.sha,flush=True)
    def loss(self,row,ce,logits,labels,pos):
        if row['id']not in self.cache:
            assert row['meta']['native']
            self.stats['new_rows']+=1
            return ce
        uid=row['id'];assert uid not in self.seen;self.seen.add(uid)
        q,index,target=self.cache[uid]
        assert torch.equal(target,labels[0,pos+1])
        p,_=compact(logits,index)
        kl=F.kl_div(p,q,log_target=True,reduction='batchmean')*TEMP**2
        assert kl.requires_grad and kl.isfinite()and kl.item()>-1e-5
        self.stats['retention_rows']+=1
        self.stats['retention_tokens']+=q.size(0)
        self.stats['total_kl']+=kl.detach().item()
        self.stats['total_replay_ce']+=ce.detach().item()
        self.details.append((row['kind'],float(kl.detach()),q.size(0)))
        return .25*ce+2.0*kl
    def save(self,path):
        assert self.seen==self.ids
        assert self.stats['retention_tokens']==self.stats['teacher_tokens'] and self.stats['new_rows']==512 and self.stats['total_kl']>0.
        out=dict(teacher='frozen initial MB adapter in training graph',pool='admitted training replay only',sha=self.sha,
            temperature=TEMP,topk=WIDTH,residual_bucket=True,replay_ce=.25,kl_weight=2.,summary=self.stats,per_step=self.details)
        (path/'preserve.json').write_text(json.dumps(out,indent=2))
        print('retention checked',self.stats,flush=True)
