"""Independent scalar-column reference and numerical contract for PA-MSID."""
import math

import pytest
import torch

from pa_msid.solver import decompose, prepare_layout


def direct_reference(z, gate, valid, gamma, alpha, beta, steps=5):
    """Unbatched target/head equations; materialize tiny residual operators."""
    c,p,h,e = z.shape
    lag = min(3,p-1)
    u = torch.zeros_like(z)
    a = z.new_zeros(h,c,lag,c)
    support = valid.new_zeros(c,lag,c)
    equations = valid.new_zeros(c,p)
    for i in range(c):
        rows = [r for r in range(lag,p) if valid[i,r] and valid[:,r-lag:r].any()]
        if not rows:
            continue
        equations[i,rows] = True
        for k in range(h):
            x,y = [],z[i,rows,k].reshape(-1,1)
            araw = []
            for j in range(c):
                for l in range(1,lag+1):
                    donor = torch.stack([z[j,r-l,k] if valid[j,r-l] else z.new_zeros(e)
                                         for r in rows])
                    m = torch.stack([gate[i,r]*gate[j,r-l] if valid[j,r-l] else z.new_zeros(())
                                     for r in rows])
                    support[j,l-1,i] = any(valid[j,r-l] for r in rows)
                    x.append(donor.flatten())
                    araw.append((m[:,None]*donor*y.reshape(-1,e)).sum()/
                                ((m[:,None]*donor.square()).sum()+gamma[k]))
            x = torch.stack(x, dim=-1)
            raw = torch.stack(araw).reshape(-1,1)
            weight = gate[i,rows].repeat_interleave(e).reshape(-1,1)
            v = weight*(x@raw)
            anchor = raw*((v*weight*y).sum()/(v.square().sum()+1e-5))
            ridge = alpha[k]*x.square().sum()/len(y)+1e-5
            gram = x.T@x + ridge*torch.eye(c*lag, dtype=x.dtype)
            qmat = torch.eye(y.numel(), dtype=x.dtype)-x@torch.linalg.solve(gram,x.T)
            b = y-x@anchor
            uk = y*0
            extrap = uk
            t = 1.
            for _ in range(steps):
                v = (extrap + qmat@(b-extrap)).reshape(-1,e)
                n = v.norm(dim=1,keepdim=True)
                prox = (v*(1-beta[k]/n.clamp_min(1e-30)).clamp_min(0)).reshape(-1,1)
                tt=(1+math.sqrt(1+4*t*t))/2
                extrap=prox+(t-1)/tt*(prox-uk)
                t,uk=tt,prox
            u[i,rows,k] = uk.reshape(-1,e)
            a[k,:,:,i] = (anchor+torch.linalg.solve(gram,x.T@(b-uk))).reshape(c,lag)
    return u,a,support,equations


@pytest.mark.parametrize("shape",[(1,10,2,3),(5,6,2,2),(6,11,3,2)])
def test_batched_primal_dual_against_dense(shape):
    c,p,h,e=shape
    gen=torch.Generator().manual_seed(6030)
    z=torch.randn(shape,dtype=torch.float64,generator=gen)
    gate=torch.rand(c,p,dtype=z.dtype,generator=gen)
    valid=torch.rand(c,p,generator=gen)>.23
    valid[0]=True
    if c>1:valid[1]=valid[0]
    g=torch.rand(h,dtype=z.dtype,generator=gen)+.1
    al=g+.25
    be=g*.7
    layout=prepare_layout(valid)
    args=(z,gate,valid,g,al,be)
    want=direct_reference(*args)
    got=decompose(*args, layout=layout)
    chunked=decompose(*args, group_batch_size=1)
    for a,b,d in zip(got,want,chunked):
        torch.testing.assert_close(a,b,atol=1e-9,rtol=1e-9)
        torch.testing.assert_close(a,d,atol=1e-9,rtol=1e-9)
    z[~valid]=float("nan")
    gate[~valid]=float("nan")
    got=decompose(*args, need_coefficients=False)
    assert got.coefficients is None
    torch.testing.assert_close(got.innovation,want[0],atol=1e-9,rtol=1e-9)


def test_permutation_and_gradient():
    gen=torch.Generator().manual_seed(362)
    def r(*shape):
        return torch.randn(shape,dtype=torch.float64,generator=gen)
    params=[r(3,7,2,2), r(3,7).sigmoid(),r(2).exp(),r(2).exp()+.25,r(2).exp()*.2]
    valid=r(3,7)>-.8
    for x in params:x.requires_grad_()
    def outputs(xs,order):
        z,g,gamma,alpha,beta=xs
        return decompose(z[order],g[order],valid[order],gamma,alpha,beta)
    order=torch.tensor([2,0,1])
    out=outputs(params,torch.arange(3))
    perm=outputs(params,order)
    torch.testing.assert_close(out.innovation[order],perm.innovation)
    torch.testing.assert_close(out.coefficients[:,order][:,:,:,order],perm.coefficients)
    def read(out):
        return out.innovation.square().sum()+out.coefficients.square().sum()
    grad=torch.autograd.grad(read(out),params)
    ds=[r(*t.shape) for t in params]
    ad=sum((v*g).sum() for v,g in zip(ds,grad))
    def f(sign):
        return read(outputs([t+sign*1e-6*v for t,v in zip(params,ds)],torch.arange(3)))
    torch.testing.assert_close((f(1)-f(-1))/2e-6,ad,rtol=1e-6,atol=3e-7)


@pytest.mark.parametrize("p",[0,1,7])
def test_no_equations_connected_and_zero(p):
    z=torch.full((2,p,2,2),float("nan"),requires_grad=True)
    valid=torch.zeros(2,p,dtype=torch.bool)
    gate=torch.ones_like(valid,dtype=torch.float32,requires_grad=True)
    params=[torch.ones(2,requires_grad=True) for _ in range(3)]
    out=decompose(z,gate,valid,*params)
    assert not out.equation_mask.any() and not out.support.any()
    assert out.innovation.abs().sum()==0 and out.coefficients.abs().sum()==0
    grads=torch.autograd.grad(out.innovation.sum()+out.coefficients.sum(),[z,gate,*params])
    assert all(t.abs().sum()==0 for t in grads)


def test_fp64_retry_same_objective():
    # Finite FP32 features overflow their FP32 Gram, while the reference remains finite.
    gen=torch.Generator().manual_seed(602)
    z=torch.randn(2,8,1,2,generator=gen)*1e20
    valid=torch.ones(2,8,dtype=torch.bool)
    gate=torch.full((2,8),.5)
    scalar=torch.tensor([1.])
    diagnostics={}
    out=decompose(z,gate,valid,scalar,scalar,scalar,diagnostics=diagnostics)
    assert diagnostics["fp64_refactors"]==1
    want=decompose(z.double(),gate.double(),valid,scalar.double(),scalar.double(),scalar.double())
    torch.testing.assert_close(out.innovation,want.innovation.float())
    torch.testing.assert_close(out.coefficients,want.coefficients.float())


def test_weak_injection_can_be_zero_even_with_dof_bound():
    z=torch.zeros(1,7,1,32,dtype=torch.float64)
    z[...,0]=1
    z[0,-1,0,1]=.4
    valid=torch.ones(1,7,dtype=torch.bool)
    gate=torch.full((1,7),.5,dtype=z.dtype)
    one=z.new_ones(1)
    out=decompose(z,gate,valid,one,one,.5*one)
    assert out.equation_mask.sum()==4 and not out.innovation.any()


@pytest.mark.parametrize("need_a",[True,False])
def test_head_and_nested_group_checkpoint_preserve_gradients(need_a):
    from torch.utils.checkpoint import checkpoint

    gen=torch.Generator().manual_seed(327)
    def random(*shape):
        return torch.randn(shape,dtype=torch.float64,generator=gen)
    z=random(5,8,3,2).requires_grad_()
    gate=random(5,8).sigmoid().requires_grad_()
    gamma,alpha,beta=[random(3).exp().requires_grad_() for _ in range(3)]
    valid=random(5,8)>-.5
    layout=prepare_layout(valid)
    params=(z,gate,gamma,alpha,beta)
    def obj(z,g,gm,al,be,chunk):
        dec=decompose(z,g,valid,gm,al,be,need_coefficients=need_a,layout=layout,
                      checkpoint_groups=chunk,checkpoint_min_elements=0,
                      head_batch_size=1 if chunk else None)
        val=dec.innovation.square().sum()
        return val+dec.coefficients.square().sum() if need_a else val
    want=obj(*params,False)
    got=checkpoint(obj,*params,True,use_reentrant=False)
    torch.testing.assert_close(got,want)
    for a,b in zip(torch.autograd.grad(got,params),torch.autograd.grad(want,params)):
        torch.testing.assert_close(a,b,atol=1e-9,rtol=1e-9)
