"""Common-support equivalence, masked Huber oracle, autograd and precision rescue."""
import math

import pytest
import torch

from pa_msid.solver import decompose


def example(channels,patches,width,common):
    rng = torch.Generator().manual_seed(37)
    def random(*shape):
        return torch.randn(shape,dtype=torch.float64,generator=rng)
    z = random(channels,patches,2,width)
    gate = random(channels,patches).sigmoid()
    mask = torch.ones(channels,patches,dtype=torch.bool)
    mask[:,4] = False  # nonzero donor features but *no* valid target in this row
    if not common:
        mask[-1] = False
        mask[0,3::3] = False
        mask[1,5::2] = False
    z[~mask] = float("nan")
    gate[~mask] = float("nan")
    params = [z,gate,random(2).exp(),.25+random(2).exp(),.2+random(2).sigmoid()]
    return [v.requires_grad_() for v in params],mask


def run(params,mask,kind,k=5,need=True,**kw):
    z,g,ga,al,be = params
    return decompose(z,g,mask,ga,al,be,steps=k,need_coefficients=need,solver_kind=kind,**kw)


def objective(out):
    loss = out.innovation.square().sum()
    return loss if out.coefficients is None else loss + out.coefficients.square().sum()


@pytest.mark.parametrize("dims",[(3,13,3),(7,7,2)])
@pytest.mark.parametrize("k",[1,2,5])
def test_common_rows_match_finite_original_values_and_gradients(dims,k):
    data,mask = example(*dims,common=True)
    a = run(data,mask,"original",k,fragmented=False)
    stats = {}
    b = run(data,mask,"shared_huber",k,diagnostics=stats)
    assert stats == {"factorizations":2,"fp64_refactors":0}
    for x,y in zip(a,b):
        torch.testing.assert_close(x,y,atol=2e-10,rtol=2e-9)
    for x,y in zip(torch.autograd.grad(objective(a),data),torch.autograd.grad(objective(b),data)):
        torch.testing.assert_close(x,y,atol=5e-9,rtol=1e-8)


def oracle(z,gate,mask,gamma,alpha,beta,k):
    # Literal preconditioned coefficient gradient update, without primal/dual tricks.
    n,p,e=z.shape
    z = torch.where(mask[:,:,None],z,0.)
    gate = torch.where(mask,gate,0.)
    lag=3
    rows=[t for t in range(lag,p) if mask[:,t].any() and mask[:,t-lag:t].any()]
    m=len(rows)*e
    x=torch.stack([z[:,t-lag:t].flip([1]).reshape(n*lag,e).T for t in rows])
    phi=x.reshape(m,n*lag)
    prior, lambdas = [], []
    y=z[:,rows].permute(1,2,0)
    observed=mask[:,rows].T
    for i in range(n):
        weights=torch.stack([gate[:,t-lag:t].flip([1]).reshape(-1)*gate[i,t] for t in rows])
        wi=weights[:,None,:]
        raw=(wi*x*y[:,:,i,None]).sum((0,1))/((wi*x.square()).sum((0,1))+gamma)
        tgate=gate[i,rows].repeat_interleave(e)
        pred=(phi@raw)*tgate
        prior.append(raw * ((pred*tgate*y[:,:,i].reshape(-1)).sum()/(pred.square().sum()+1e-5)))
        xi=x[observed[:,i]].reshape(-1,n*lag)
        lambdas.append(alpha*xi.square().sum()/max(1,xi.shape[0])+1e-5)
    a=torch.stack(prior,-1)
    ridge=torch.stack(lambdas)
    b=y.reshape(m,n)-phi@a
    keep=observed.repeat_interleave(e,dim=0)
    gram=phi.T@phi+ridge.max()*torch.eye(phi.shape[1],dtype=z.dtype)
    w=previous=torch.linalg.solve(gram,phi.T@(b*keep))
    t=1.
    for _ in range(k):
        r=((b-phi@w)*keep).reshape(len(rows),e,n)
        norm=r.norm(dim=1,keepdim=True)
        d=r*torch.where(norm>beta,beta/norm.clamp_min(1e-12),1.)
        u=r-d
        grad=w*ridge-phi.T@d.reshape(m,n)
        next_c=w-torch.linalg.solve(gram,grad)
        tt=(1+math.sqrt(1+4*t*t))/2
        w=next_c+(t-1)/tt*(next_c-previous)
        previous,t=next_c,tt
    full=torch.zeros_like(z)
    full[:,rows]=u.permute(2,0,1)
    return full,(a+next_c).reshape(n,lag,n)


@pytest.mark.parametrize("dims",[(3,13,3),(7,7,2)])
def test_ragged_huber_both_linear_systems_against_literal_gradient_oracle(dims):
    data,mask=example(*dims,common=False)
    z,gate,ga,al,be=data
    got=run(data,mask,"shared_huber",checkpoint_min_elements=0,head_batch_size=1)
    u,a=zip(*(oracle(z[:,:,h],gate,mask,ga[h],al[h],be[h],5) for h in range(2)))
    u,a=torch.stack(u,2),torch.stack(a,0)
    torch.testing.assert_close(got.innovation,u)
    torch.testing.assert_close(got.coefficients,a)
    for x,y in zip(torch.autograd.grad(u.square().sum()+a.square().sum(),data),
                   torch.autograd.grad(objective(got),data)):
        torch.testing.assert_close(x,y,atol=2e-9,rtol=1e-8)
    alone=run(data,mask,"shared_huber",need=False)
    assert alone.coefficients is None
    torch.testing.assert_close(alone.innovation,got.innovation)
    assert not got.innovation[-1].any() and not got.coefficients[:,:,:,-1].any()
    order=torch.arange(mask.shape[0]-1,-1,-1)
    perm=run([z[order],gate[order],ga,al,be],mask[order],"shared_huber")
    torch.testing.assert_close(perm.innovation,got.innovation[order])
    torch.testing.assert_close(perm.coefficients,got.coefficients[:,order][:,:,:,order])


@torch.no_grad()
def test_ragged_finite_steps_differ_but_converge_to_same_joint_solution():
    data,mask = example(4,13,3,common=False)
    early = run(data,mask,"shared_huber",5)
    old_early = run(data,mask,"original",5)
    assert (early.innovation-old_early.innovation).abs().max() > 1e-4
    old_limit = run(data,mask,"original",200)
    new_limit = run(data,mask,"shared_huber",200)
    torch.testing.assert_close(new_limit.innovation,old_limit.innovation,rtol=1e-8,atol=1e-10)
    torch.testing.assert_close(new_limit.coefficients,old_limit.coefficients,rtol=1e-8,atol=1e-10)


def test_empty_and_fp64_retry():
    rng=torch.Generator().manual_seed(998)
    z=torch.randn(2,8,1,2,generator=rng)*1e20
    data=[z,torch.full((2,8),.5),*(torch.ones(1) for _ in range(3))]
    mask=torch.zeros(2,8,dtype=torch.bool)
    stats={}
    empty=run(data,mask,"shared_huber",diagnostics=stats)
    assert not stats and not empty.innovation.any() and not empty.coefficients.any()
    mask[:]=True
    got=run(data,mask,"shared_huber",diagnostics=stats)
    assert stats=={"factorizations":1,"fp64_refactors":1}
    ref=run([v.double() for v in data],mask,"shared_huber")
    torch.testing.assert_close(got.innovation,ref.innovation.float())
    torch.testing.assert_close(got.coefficients,ref.coefficients.float())
