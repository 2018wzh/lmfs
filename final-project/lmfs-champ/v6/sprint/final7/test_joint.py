"""CPU regression tests against the newly exported teacher matrices."""
import sys,unittest,zipfile,json,copy
from types import SimpleNamespace as NS
from pathlib import Path
import torch
from torch.utils.checkpoint import checkpoint
import joint_loss as jl
class TestJoint(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)
        self.layer=torch.nn.ModuleList([torch.nn.Linear(16,16)for _ in range(32)])
        self.m=NS(config=NS(image_token_id=248056),model=NS(language_model=NS(layers=self.layer)))
        self.l=zipfile.ZipFile(jl.D/'lessons.zip')
        self.addCleanup(self.l.close)
    def data(self,arm):
        inp=json.loads(self.l.read('pool.json'))
        return list(map(json.loads,self.l.read(arm+'.jsonl').splitlines())),inp['arms'][arm]['dataset']
    def joint(self,arm):
        rows,pin=self.data(arm)
        return jl.Joint(self.m,rows,pin,'cpu')
    def test_different_language_targets(self):
        a=self.joint('reader');b=self.joint('script')
        self.assertTrue(torch.equal(a.gt_image,b.gt_image))
        self.assertFalse(torch.allclose(a.gt_text,b.gt_text))
        self.assertTrue(torch.equal(a.gt_text.transpose(1,2),a.gt_text))
        self.assertFalse(torch.allclose(a.gt_image[:,0,:],a.gt_image[:,1,:]))
        self.assertEqual(torch.diagonal(a.gt_text,dim1=1,dim2=2).count_nonzero(),0)
    def test_wrong_target_and_order(self):
        rows,pin=self.data('reader')
        i,j=[i for i,r in enumerate(rows) if r['meta'].get('teacher_checked')][:2]
        rows[i],rows[j]=rows[j],rows[i]
        with self.assertRaises(AssertionError):jl.Joint(self.m,rows,pin,'cpu')
        rows[i],rows[j]=rows[j],rows[i]
        rows[i]['target']+='0'
        with self.assertRaises(AssertionError):jl.Joint(self.m,rows,pin,'cpu')
    def test_hook_checkpoint(self):
        t=self.joint('script');t.bank=jl.unit(torch.randn(2,250,16));t.center=torch.zeros(2,16)
        def fake(**kw):
            y=torch.randn(1,23,16)
            for k,layer in enumerate(self.layer):
                y=checkpoint(layer,y,use_reentrant=False)+y
            return y
        inp=dict(input_ids=torch.tensor([[248056]*16+[12]*7]),image_grid_thw=torch.tensor([[1,8,8]]))
        labels=torch.tensor([[-100]*19+[2,3,4,5]])
        y,f=t.forward(fake,inp,labels,None,t.rows[0])
        loss=t.losses(t.rows[0],f)
        self.assertEqual(set(loss),{'visual','language'})
        g=[torch.autograd.grad(loss[k],self.layer[0].weight,retain_graph=True)[0].norm().item()for k in loss]
        self.assertGreater(min(g),0)
        (y.square().mean()+sum(jl.MIX[k]*z for k,z in loss.items())).backward()
        self.assertTrue(self.layer[0].weight.grad.isfinite().all())
        self.assertTrue(all(not b._forward_hooks for b in self.layer))
        self.assertEqual(t.losses({'id':'independent_replay'},None),{})
        self.assertEqual(t.count,dict(joint=1,replay_ce=1))
if __name__=='__main__':unittest.main()
