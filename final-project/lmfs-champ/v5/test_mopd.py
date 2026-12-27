import torch
import pytest
from mopd import action_logps, loss, classification_loss


def test_causal_alignment():
    x=torch.randn(2,5,13,requires_grad=True)
    ids=torch.randint(13,(2,5))
    mask=torch.tensor([[0,1,0,1,0],[0,0,0,0,1]],dtype=torch.bool)
    actual=action_logps(x,ids,mask)
    expected=torch.stack([x[b,t-1].log_softmax(-1)[ids[b,t]] for b,t in mask.nonzero()])
    torch.testing.assert_close(actual,expected)
    actual.sum().backward()
    assert torch.equal(x.grad.abs().sum(-1)>0,mask.roll(-1,1))
    with pytest.raises(ValueError):
        action_logps(x,ids,~mask)


def test_clipping_and_gradient():
    live=torch.tensor([-1.,-6.,-1.],requires_grad=True)
    old=torch.tensor([-5.,-6.,-1.],requires_grad=True)
    teacher=torch.tensor([-.2,-10.,-1.],requires_grad=True)
    loss(live,old,teacher).backward()
    torch.testing.assert_close(live.grad,torch.tensor([-4/3,2/3,0.]))
    assert old.grad is None and teacher.grad is None
    assert loss(old,old,old)==0
    with pytest.raises(ValueError):
        loss(live,old,teacher*float('nan'))


@pytest.mark.parametrize('n',[4,9])
def test_labels(n):
    x=torch.randn(3,n,requires_grad=True)
    t=x.detach().clone().requires_grad_()
    y=torch.tensor([0,1,2])
    v=classification_loss(x,t,y,1)
    assert v.abs()<1e-6
    v.backward()
    assert t.grad is None
    with pytest.raises(ValueError):
        classification_loss(x,t[:,:-1],y)
