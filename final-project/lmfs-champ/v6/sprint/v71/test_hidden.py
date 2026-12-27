from pathlib import Path
import json,unittest,torch,hashlib
from types import SimpleNamespace as NS
import hidden_loss as kd

class TestKD(unittest.TestCase):
    def setUp(self):torch.manual_seed(338)
    def test_function(self):
        x=torch.randn(2,4*4,6,requires_grad=True)
        s=kd.spatial_relation(x,4,4)
        self.assertEqual(tuple(s.shape),(2,120))
        y=x.detach().clone()[:,:,torch.arange(5,-1,-1)]*2
        self.assertLess(float(kd.divergence(s.detach(),kd.spatial_relation(y,4,4))),1e-5)
        l=kd.divergence(s,kd.spatial_relation(y.flip(1),4,4))
        l.backward()
        self.assertGreater(x.grad.norm().item(),0)
    def test_linked(self):
        t=torch.tensor([[1.,2,3],[4.,5,6]])
        z=kd.language_targets(t,3)
        torch.testing.assert_close(z,z.transpose(1,2))
        self.assertEqual(z[1,2,1].item(),6)
        self.assertFalse(z.diagonal(dim1=1,dim2=2).any())
        with self.assertRaises(ValueError):kd.language_targets(t,4)
        with self.assertRaises(ValueError):kd.divergence(t,t.clone().requires_grad_())
    def test_nonreentrant_checkpoint_has_no_saved_tensor_mismatch(self):
        import torch.utils.checkpoint as checkpoint
        blocks=torch.nn.ModuleList([torch.nn.Linear(6,6)for _ in range(32)])
        teacher=kd.Transfer.__new__(kd.Transfer)
        teacher.layers=blocks;teacher.image_id=10
        batch=torch.arange(19)[None,:]
        labels=batch.clone()
        class Fake:
            def __call__(self,**inputs):
                y=torch.randn(1,19,6)
                for layer in blocks:
                    y=checkpoint.checkpoint(layer,y,use_reentrant=False)
                return y
        out,f=teacher.forward(Fake(),dict(input_ids=batch),labels,None,{})
        (out.sum()+f.square().sum()).backward()
        self.assertGreater(blocks[0].weight.grad.norm(),0)
        self.assertTrue(all(not m._forward_hooks for m in blocks))
    def test_real_cache(self):
        root=Path(__file__).resolve().parent
        rows=list(map(json.loads,(root.parent/'teaching_pair/qwen4/train.jsonl').read_bytes().splitlines()))
        m=NS(config=NS(image_token_id=248056),model=NS(language_model=NS(layers=[None]*32)))
        t=kd.Transfer(m,rows,root,kd.DATASET,'cpu')
        self.assertEqual(len(t.index),768)
        self.assertEqual(len(t.text),421)
        t.center=torch.zeros(2,6);t.bank=kd.unit(torch.randn(2,421,6))
        for r,x in [(t.text[1],torch.randn(2,6)),(t.vision[1],torch.randn(2,120))]:
            x.requires_grad_();l,w,k=t.loss(r,x)
            (l*w).backward()
            self.assertGreater(float(x.grad.norm()),0)
        rows[1],rows[2]=rows[2],rows[1]
        with self.assertRaises(AssertionError):kd.Transfer(m,rows,root,kd.DATASET,'cpu')
if __name__=='__main__':unittest.main()
