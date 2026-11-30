"""The shared-patch-Gram primal kernel must preserve the original trained operator."""
import pytest
import torch
from torch.utils.checkpoint import checkpoint

from pa_msid.fragmented import use_fragmented
from pa_msid.solver import decompose, prepare_layout


@pytest.mark.parametrize("source_patches,expected",[(1023,True),(1024,True),(1025,False)])
def test_automatic_single_head_patch_gram_memory_guard(source_patches,expected):
    # q=128*2=256, so 1024 source patches consume exactly 256 MiB per FP32 head.
    # Only mask metadata is built. No patch Gram matrix is allocated by this test.
    lag,channels=2,128
    valid=torch.ones(channels,source_patches+lag,dtype=torch.bool)
    valid[torch.arange(9),lag+torch.arange(9)]=False
    layout=prepare_layout(valid,max_lag=lag)
    assert use_fragmented(layout,channels*lag,e=32) is expected
    assert use_fragmented(layout,channels*lag,e=32,requested=True)


def case(dtype, wide=False):
    n,p,h,e = (18,24,2,4) if wide else (6,13,2,4)
    rng = torch.Generator().manual_seed(1174)
    z = torch.randn(n,p,h,e,generator=rng,dtype=dtype)
    gt = torch.randn(n,p,generator=rng,dtype=dtype).sigmoid()
    v = torch.ones(n,p,dtype=torch.bool)
    for j in range(n-3):
        v[j,3+j%(p-4)] = False
    v[-1] = False
    z[~v] = float("nan")
    gt[~v] = float("nan")
    def scalar():
        return torch.rand(h,generator=rng,dtype=dtype)+.35
    return [x.requires_grad_() for x in (z,gt,scalar(),scalar()+.25,scalar())],v


def evaluate(params,valid,fast,*,need_a=True,nested=False,group_size=None,head_size=None):
    z,gt,gamma,alpha,beta = params
    layout = prepare_layout(valid)
    stats = {}
    def run(z,gt,gamma,alpha,beta):
        out = decompose(z,gt,valid,gamma,alpha,beta,fragmented=fast,need_coefficients=need_a,
                        group_batch_size=group_size,head_batch_size=head_size,
                        checkpoint_groups=nested,checkpoint_min_elements=0,
                        layout=layout,diagnostics=stats)
        value = out.innovation.square().sum()
        if need_a:
            value = value + out.coefficients.square().sum()
        return out,value
    if nested:
        result,objective = checkpoint(run,z,gt,gamma,alpha,beta,use_reentrant=False)
    else:
        result,objective = run(z,gt,gamma,alpha,beta)
    return result,torch.autograd.grad(objective,params),stats


@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
@pytest.mark.parametrize("need_a",[True,False])
def test_precision_gradients_masks_and_multirhs(dtype,need_a):
    params,v = case(dtype)
    fast,fg,stats = evaluate(params,v,True,need_a=need_a,group_size=1,head_size=1,nested=True)
    slow,sg,_ = evaluate(params,v,False,need_a=need_a)
    assert stats["fragmented_factorizations"]>0
    assert stats["fp64_refactors"]==0
    for t,u in zip((*fast,*fg),(*slow,*sg)):
        if t is None:
            assert u is None
        else:
            tol = 1e-4 if dtype==torch.float32 else 2e-10
            torch.testing.assert_close(t,u,rtol=tol,atol=tol)
    assert not fast.innovation[:,:3].any()
    assert not fast.innovation[-1].any()
    assert not fast.equation_mask[-1].any()


def test_auto_routing_factor_counts_and_permutation():
    params,v = case(torch.float64,wide=True)
    z,g,gamma,alpha,beta=params
    stats = {}
    out = decompose(z,g,v,gamma,alpha,beta,diagnostics=stats)
    rowsets = set(tuple(row.tolist()) for row in out.equation_mask if row.any())
    assert stats["fragmented_factorizations"]==stats["factorizations"]==len(rowsets)*z.shape[2]
    perm = torch.randperm(len(v),generator=torch.Generator().manual_seed(113))
    b = decompose(z[perm],g[perm],v[perm],gamma,alpha,beta,fragmented=False)
    torch.testing.assert_close(out.innovation[perm],b.innovation,rtol=1e-9,atol=1e-9)
    torch.testing.assert_close(out.coefficients[:,perm][:,:,:,perm],b.coefficients,rtol=1e-9,atol=1e-9)
    assert torch.equal(out.support[perm][:,:,perm],b.support)
    assert torch.equal(out.equation_mask[perm],b.equation_mask)


def test_dual_or_no_observation_keeps_original_path():
    params,v = case(torch.float64)
    z,g,gm,al,be=params
    for valid in (v[:,:4],torch.zeros_like(v[:,:4])):
        stats={}
        out=decompose(z[:,:4],g[:,:4],valid,gm,al,be,fragmented=True,diagnostics=stats)
        direct=decompose(z[:,:4],g[:,:4],valid,gm,al,be,fragmented=False)
        assert stats.get("fragmented_factorizations",0)==0
        torch.testing.assert_close(out.innovation,direct.innovation)
        torch.testing.assert_close(out.coefficients,direct.coefficients)


def test_shared_gram_fp64_retry_matches_reference():
    params,v=case(torch.float32)
    z,g,gm,al,be=params
    stats={}
    with torch.no_grad():
        out=decompose(z*1e20,g,v,gm,al,be,fragmented=True,diagnostics=stats)
        ref=decompose((z*1e20).double(),g.double(),v,gm.double(),al.double(),be.double(),fragmented=False)
    assert stats["fp64_refactors"]==stats["factorizations"]
    torch.testing.assert_close(out.innovation,ref.innovation.float(),rtol=2e-5,atol=1e-5)
    torch.testing.assert_close(out.coefficients,ref.coefficients.float(),rtol=2e-5,atol=1e-5)


def test_fragmented_against_independent_fp64_primal_and_dual_oracles():
    previous = torch.get_default_dtype()
    try:
        # The standalone oracle constructs identity matrices in the default dtype.
        from reference_oracle import oracle
        torch.set_default_dtype(torch.float64)
        params,v = case(torch.float64)
        z,g,gm,al,be = params
        with torch.no_grad():
            out = decompose(z,g,v,gm,al,be,fragmented=True)
            for head in range(z.shape[2]):
                for side in ("primal","dual"):
                    want_u,want_a = oracle(z[:,:,head],g,v,float(al[head]),float(gm[head]),
                                           float(be[head]),system=side)
                    torch.testing.assert_close(out.innovation[:,:,head],want_u,rtol=1e-9,atol=1e-9)
                    torch.testing.assert_close(out.coefficients[head],want_a,rtol=1e-9,atol=1e-9)
    finally:
        torch.set_default_dtype(previous)
