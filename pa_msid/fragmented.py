"""Shared patch Grams for a large number of fragmented, primal target systems.

The same source matrix serves every target. A target's entire group of feature
rows is either present or absent at each patch, so X_i.T X_i is the sum of Gram
matrices of the included patches. All products with residuals use a *masked*
right-hand side. Each target still has its own actual row set and ridge.
"""
import logging
import math

import torch
from torch.utils.checkpoint import checkpoint


LOG = logging.getLogger(__name__)
AUTO_PATCH_GRAM_BYTES_PER_HEAD = 256 * 1024 * 1024


def use_fragmented(layout, q, e, requested=None):
    """Only use this algorithm for primal systems. None selects profitable layouts."""
    if requested is False or not layout.buckets:
        return False
    if any(q > e*rows.shape[1] for rows, _ in layout.buckets):
        return False
    # All source patches are materialized for a head, including missing target
    # rows. Check the full retained timeline using FP32 bytes before allocation.
    source_patches = layout.equation_mask.shape[1] - layout.lag
    if requested is None and 4*source_patches*q*q > AUTO_PATCH_GRAM_BYTES_PER_HEAD:
        return False
    groups = sum(targets.shape[0] for _, targets in layout.buckets)
    return requested is True or (layout.equation_mask.shape[0] >= 16 and groups >= 8)


def _columns_to_groups(x, groups, targets_per_group):
    h,q,_ = x.shape
    return x.reshape(h,q,groups,targets_per_group).permute(0,2,1,3).contiguous()


def _groups_to_columns(x):
    h,g,q,j = x.shape
    return x.permute(0,2,1,3).reshape(h,q,g*j)


def _targets(x, phi, energy, weighted_xt, weighted_energy, patch_grams, yy, gg,
             mask, alpha, gamma, beta, targets, steps, need_a, floor, err_limit):
    """One RHS-width bucket. x[h,r,e,q], targets[g,j] share source features."""
    h,r,e,q = x.shape
    g,j = targets.shape
    ids = targets.flatten()
    # mask[c,r] includes valid target and availability of at least one lagged donor.
    group_rows = mask.index_select(0, targets[:,0]).to(x.dtype)  # [g,r]
    mt = mask.index_select(0,ids).T.contiguous()                 # [r,g*j]
    y = yy.index_select(-1,ids) * mt[None,:,None,:]
    gt = gg.index_select(-1,ids) * mt
    num = weighted_xt @ (y * gt[None,:,None,:]).flatten(1,2)
    den = weighted_energy @ gt + gamma[:,None,None]
    raw = num/den
    pred = (phi @ raw).reshape(h,r,e,g*j)
    pred_w = pred*gt[None,:,None,:]
    rho = (pred_w*y*gt[None,:,None,:]).sum(dim=(1,2), keepdim=False) / (
        pred_w.square().sum(dim=(1,2)) + floor)
    anchor = raw*rho[:,None,:]
    mask3 = mt[None,:,None,:]
    # Off-support b and innovations are always exactly zero; exclude from prox and refits.
    b = ((y-(phi@anchor).reshape_as(y))*mask3).flatten(1,2)

    gram = (group_rows @ patch_grams).reshape(h,g,q,q)
    m = group_rows.sum(dim=1)*e
    ridge = alpha[:,None]*(energy.sum(dim=-1)@group_rows.T)/m[None,:]+floor
    eye = torch.eye(q, dtype=x.dtype, device=x.device)
    gram = gram+ridge[:,:,None,None]*eye
    chol, info = torch.linalg.cholesky_ex(gram,check_errors=False)
    ok = info==0
    chol = torch.where(ok[:,:,None,None],chol,eye)
    with torch.no_grad():
        gram_norm = torch.linalg.vector_norm(gram,dim=(-2,-1))

    def solve(res):
        nonlocal ok
        rhs = _columns_to_groups(phi.transpose(-1,-2)@res,g,j)
        delta = torch.cholesky_solve(rhs,chol)
        with torch.no_grad():
            def norm(t):
                return torch.linalg.vector_norm(t,dim=(-2,-1))
            err = norm(gram@delta-rhs)/(gram_norm*norm(delta)+norm(rhs)+1e-30)
            ok = ok & (err<=err_limit)
        return _groups_to_columns(delta)

    u = torch.zeros_like(b)
    extrap = u
    t = 1.
    for _ in range(steps):
        values = (b-phi@solve(b-extrap)).reshape_as(y)*mask3
        n = torch.linalg.vector_norm(values,dim=2,keepdim=True)
        active = n>beta[:,None,None,None]
        safe_n = torch.where(active,n,1.)
        prox = torch.where(active, values*(1-beta[:,None,None,None]/safe_n),0.).flatten(1,2)
        tt = (1+math.sqrt(1+4*t*t))/2
        extrap = prox+(t-1)/tt*(prox-u)
        u,t = prox,tt
    a = anchor+solve(b-u) if need_a else None
    ok = ok.all() & torch.isfinite(u.detach()).all()
    if need_a:
        ok = ok & torch.isfinite(a.detach()).all()
    return u.reshape_as(y).permute(3,1,0,2), a, ok


def _one_precision(all_x, all_y, all_sg, all_tg, equation, gamma, alpha, beta,
                   buckets, steps, need_a, dtype, group_limit, floor, err_limit):
    x = all_x.permute(1,0,2,3).to(dtype)
    yy = all_y.permute(2,1,3,0).to(dtype)
    sg,gg = all_sg.to(dtype),all_tg.T.to(dtype)
    h,r,e,q = x.shape
    phi = x.flatten(1,2)
    alpha,gamma,beta = (p.to(dtype) for p in (alpha,gamma,beta))
    weighted_xt = (x*sg[None,:,None,:]).flatten(1,2).transpose(-1,-2)
    energy = x.square().sum(dim=2)
    weighted_energy = (energy*sg).transpose(-1,-2)
    # [h,r,q,q], shared over all target masks, flattened only for row selection.
    patch_grams = (x.transpose(-1,-2)@x).reshape(h,r,q*q)
    u_parts, a_parts, id_parts, checks = [], [], [], []
    # Cap factor storage per head slice at ~128 MiB in FP32. A group is atomic.
    limit = group_limit or max(1,(1<<25)//(q*q*h))
    for bucket in buckets:
        for targets in bucket.split(limit):
            u,a,ok = _targets(x,phi,energy,weighted_xt,weighted_energy,patch_grams,yy,gg,
                              equation,alpha,gamma,beta,targets,steps,need_a,floor,err_limit)
            u_parts.append(u)
            if need_a:
                a_parts.append(a)
            id_parts.append(targets.flatten())
            checks.append(ok)
    ids = torch.cat(id_parts)
    c = equation.shape[0]
    innovation = x.new_zeros(c,r,h,e).index_copy(0,ids,torch.cat(u_parts))
    a = x.new_zeros(h,q,c).index_copy(2,ids,torch.cat(a_parts,dim=-1)) if need_a else None
    return innovation,a,torch.stack(checks).all()


def _checked_slice(all_x, all_y, all_sg, all_tg, equation, gamma, alpha, beta,
                   buckets, steps, need_a, dtype, group_limit, floor, err_limit):
    data = (all_x,all_y,all_sg,all_tg,equation,gamma,alpha,beta,buckets,steps,need_a)
    options = (group_limit,floor,err_limit)
    u,a,ok = _one_precision(*data,dtype,*options)
    retried = not bool(ok)
    if retried:
        if dtype==torch.float64:
            raise FloatingPointError("invalid FP64 fragmented primal system")
        LOG.warning("PA-MSID: rebuilding fragmented primal head slice in FP64")
        u,a,ok = _one_precision(*data,torch.float64,*options)
        u = u.to(dtype)
        ok = ok & torch.isfinite(u.detach()).all()
        if need_a:
            a = a.to(dtype)
            ok = ok & torch.isfinite(a.detach()).all()
        if not bool(ok):
            raise FloatingPointError("failed fragmented primal system after FP64 retry")
    return u,a,retried


def fragmented_primal(x_all, zz, g_all, gg, layout, gamma, alpha, beta, steps,
                      need_a, dtype, group_limit, head_limit, checkpoint_groups,
                      checkpoint_min_elements, diagnostics, floor, err_limit):
    """Called under disabled autocast using the same masked lag design as the general solver."""
    lag = layout.lag
    c,p,h,e = zz.shape
    r,q = p-lag,c*lag
    target_buckets = layout.fragment_buckets
    group_count = sum(t.shape[0] for t in target_buckets)
    # Patch Grams are larger than the design on wide inputs. Split heads before
    # forming them; gradients can recompute one head slice at a time.
    heads = head_limit or max(1,(1<<24)//(r*q*q))
    all_u,all_a = [],[]
    for first in range(0,h,heads):
        end = min(first+heads,h)
        args = (x_all[:,first:end],zz[:,lag:,first:end],g_all,gg[:,lag:],
                layout.equation_mask[:,lag:],gamma[first:end],alpha[first:end],beta[first:end],
                target_buckets,steps,need_a,dtype,group_limit,floor,err_limit)
        if (checkpoint_groups and torch.is_grad_enabled()
                and (end-first)*r*q*q>=checkpoint_min_elements):
            u,a,retried = checkpoint(_checked_slice,*args,use_reentrant=False,preserve_rng_state=False)
        else:
            u,a,retried = _checked_slice(*args)
        if diagnostics is not None:
            n = (end-first)*group_count
            diagnostics["factorizations"] = diagnostics.get("factorizations",0)+n
            diagnostics["fragmented_factorizations"] = diagnostics.get("fragmented_factorizations",0)+n
            diagnostics["fp64_refactors"] = diagnostics.get("fp64_refactors",0)+(n if retried else 0)
        all_u.append(u)
        if need_a:
            all_a.append(a)
    innovation = torch.cat(all_u,dim=2) if len(all_u)>1 else all_u[0]
    innovation = torch.cat((innovation.new_zeros(c,lag,h,e),innovation),dim=1)
    coefficients = None
    if need_a:
        a = torch.cat(all_a,dim=0) if len(all_a)>1 else all_a[0]
        coefficients = a.reshape(h,c,lag,c)
    return innovation,coefficients
